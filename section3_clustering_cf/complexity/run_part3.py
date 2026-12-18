# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Section 3, Part 3: computational complexity. Run from anywhere:

    python section3_clustering_cf/complexity/run_part3.py                    # full run (about 10 minutes, 1 CPU)
    python section3_clustering_cf/complexity/run_part3.py --reuse-timings    # recompute counts/memory/imbalance/tables/report
                                                                             # from the saved timing CSVs (no benchmark)
    python section3_clustering_cf/complexity/run_part3.py --steps=online     # or ksweep, memory, finish (run a step at a time)

Reuses the approved Part 1/2 outputs (assignments, sizes, predictions, saved timings); refits nothing.
"""
import json
import platform
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import settings as s
import cluster_imbalance as ci
import comparison_counts as cc
import k_sensitivity as ks
import memory_estimation as me
import runtime_benchmark as rb
import system_runs as runs
from utils.data_preprocessing import save_json
from utils.data_split import load_data_split

ALL = {"online", "ksweep", "memory", "finish"}
_arg = [a for a in sys.argv if a.startswith("--steps=")]
STEPS = set(_arg[0].split("=")[1].split(",")) if _arg else (ALL - {"online", "ksweep", "memory"} if "--reuse-timings" in sys.argv else ALL)


def save(frame, name):
    frame.to_csv(s.OUT / name, index=False, float_format="%.10g")


def med(x):
    return float(np.median(x))


def main():
    s.FIGURES.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train, validation, test = load_data_split()                        # saved split; never regenerated
    means = train.groupby("user_id").rating.mean()
    targets = pd.read_csv(s.SECTION2 / "outputs" / "target_users.csv").user_id.tolist()
    assignments = pd.read_csv(s.PART1 / "cluster_assignments.csv")
    sizes = pd.read_csv(s.PART1 / "cluster_sizes.csv")
    assert set(assignments.user_id) == set(train.user_id) and len(targets) == 60
    m = len(assignments)
    labels = pd.Series(assignments[f"cluster_K{s.K_CLUSTERS}"].to_numpy(), index=assignments.user_id)

    # ---------------- Tasks 1-4: counts ----------------
    allp = cc.all_pairs_table(assignments, sizes)
    tgt = cc.target_cohort_table(assignments, targets)
    save(allp, "comparison_counts_all_pairs.csv")
    save(tgt, "comparison_counts_target_cohort.csv")
    save(cc.by_cluster_table(sizes, s.K_CLUSTERS), "comparison_counts_K5_by_cluster.csv")
    save(cc.edge_cases(), "comparison_count_edge_cases.csv")
    save(cc.rows_scanned_table(train, assignments, targets), "training_rows_read_by_similarity_step.csv")
    # consistency with the approved Part 2 cost table (executed target-cohort counts)
    part2_cost = pd.read_csv(s.PART2 / "computational_cost.csv")
    t2 = part2_cost[part2_cost.split == "test"].set_index("system")
    k5 = tgt[tgt.K == s.K_CLUSTERS].iloc[0]
    assert int(t2.loc["global", "theoretical_pair_comparisons"]) == int(k5.C_global_target)
    assert int(t2.loc[f"strict K={s.K_CLUSTERS}", "theoretical_pair_comparisons"]) == int(k5.C_cluster_target)
    print("Tasks 1-4 done; target-cohort counts match the approved Part 2 cost table", flush=True)

    # ---------------- Task 8: imbalance ----------------
    imb = ci.imbalance_table(sizes, m)
    k5t = ci.k5_table(sizes, m)
    save(imb, "cluster_imbalance_all_K.csv")
    tcl = labels.reindex(targets).value_counts().rename_axis("cluster").reset_index(name="target_users").sort_values("cluster")
    tcl["users_in_cluster"] = tcl.cluster.map(labels.value_counts())
    tcl["candidates_per_target_if_strict"] = tcl.users_in_cluster - 1
    save(tcl, "cluster_imbalance_K5_target_users.csv")
    save(k5t, "cluster_imbalance_K5.csv")
    ci.plot(k5t, imb)

    # ---------------- Task 7: memory estimates ----------------
    sizes_by_k = {k: sizes[sizes.K == k].users.to_numpy() for k in s.K_VALUES}
    mem = me.estimates(m, int(train.book_id.nunique()), sizes_by_k, len(targets), int(k5.C_cluster_target))
    save(mem, "memory_estimates.csv")

    # ---------------- Tasks 5, 6, 10: timing (steps can be run separately: --steps=online,ksweep,memory,finish) ----------------
    saved_test = pd.read_csv(s.PART2 / "final_predictions_test.csv")
    saved_val = pd.read_csv(s.PART1 / "validation_predictions.csv")
    saved_val["K"] = saved_val.K.astype(str)
    env = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "system": platform.platform(), "logical_cpus": __import__("os").cpu_count()}

    if "online" in STEPS:
        loading = rb.measure_loading(3)
        stages, labels_match = rb.measure_offline(train, targets, labels, 3)
        own, external = runs.partition(train, labels, targets)
        print("online passes (test split, 60 targets)", flush=True)
        reps, preds_ok = rb.measure_online(train, means, test, targets, labels, own, external, saved_test, s.TIMING_REPEATS)
        rows = []
        for r, rep in enumerate(reps, 1):
            for name, st_ in rep["stages"].items():
                rows += [{"repetition": r, "system": name, "stage": k, "seconds": v} for k, v in st_.items()]
        reps_df = pd.DataFrame(rows)
        save(reps_df, "runtime_repetitions.csv")
        summ_rows = []
        for name in rb.SYSTEMS:
            row = {"system": name, "split": "test", "target_users": len(targets), "repetitions": s.TIMING_REPEATS, "statistic": "median"}
            for stage in ["similarity", "cross_cluster_search", "preparation", "prediction", "online_total"]:
                v = reps_df[(reps_df.system == name) & (reps_df.stage == stage)].seconds
                row[f"{stage}_seconds"], row[f"{stage}_min"], row[f"{stage}_max"] = med(v), float(v.min()), float(v.max())
            row["online_total_seconds_per_user"] = row["online_total_seconds"] / len(targets)
            summ_rows.append(row)
        save(pd.DataFrame(summ_rows), "runtime_summary.csv")
        off_rows = [{"stage": "data loading (split files + user means)", "phase": "data loading", "seconds": med(loading), "min": min(loading), "max": max(loading), "repetitions": 3}]
        label_of = {"feature_extraction_and_standardization": "feature extraction and Z-score standardization",
                    "kmeans_training_K5": "K-means training K=5 (10 restarts)", "cluster_assignment_table": "cluster assignment of every user",
                    "cluster_row_tables_strict": "similarity preprocessing: split training rows into cluster tables (strict)",
                    "cluster_and_external_row_tables_relaxed": "similarity preprocessing: cluster + outside-cluster row tables (relaxed)"}
        for k, v in stages.items():
            off_rows.append({"stage": label_of[k], "phase": "offline preprocessing", "seconds": med(v), "min": min(v), "max": max(v), "repetitions": 3})
        save(pd.DataFrame(off_rows), "offline_online_costs.csv")
        save_json({"online_predictions_reproduce_saved_part2_test": bool(preds_ok), "kmeans_K5_labels_reproduce_saved_assignment": bool(labels_match),
                   "timing_repeats_online": s.TIMING_REPEATS, "timing_repeats_offline": 3, "environment": env}, s.OUT / "run_info_online.json")
        assert preds_ok, "a timed pass did not reproduce the approved Part 2 test predictions"

    if "ksweep" in STEPS:
        print("K sweep timing (validation, strict, per K)", flush=True)
        timing_, checks = ks.time_sweep(train, means, validation, targets, assignments, saved_val, s.K_SWEEP_REPEATS)
        save(timing_, "k_sweep_timing.csv")
        save_json({"k_sweep_predictions_reproduce_saved_validation": checks, "timing_repeats_k_sweep": s.K_SWEEP_REPEATS, "environment": env}, s.OUT / "run_info_ksweep.json")
        assert all(checks.values()), "a K-sweep pass did not reproduce the saved validation predictions"

    if "memory" in STEPS:
        peak = []
        for system in ["baseline", "global", "strict", "relaxed"]:
            out = subprocess.run([sys.executable, str(s.HERE / "bench_worker.py"), system], capture_output=True, text=True, cwd=s.HERE)
            assert out.returncode == 0, out.stderr[-2000:]
            peak.append(json.loads(out.stdout.strip().splitlines()[-1]))
            print("  memory worker", peak[-1], flush=True)
        peak = pd.DataFrame(peak)
        save(peak, "measured_process_memory.csv")

    if "finish" not in STEPS:
        print("steps done:", sorted(STEPS))
        return
    timing = pd.read_csv(s.OUT / "k_sweep_timing.csv", dtype={"K": str})
    # finding the target user's cluster: 60 lookups, 500 repetitions, median
    lookups = []
    for _ in range(500):
        start = time.perf_counter()
        for u in targets:
            labels[u]
        lookups.append(time.perf_counter() - start)
    mem_kb = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1])
    save_json({"cluster_lookup_seconds_for_60_targets_median": med(lookups), "repetitions": 500,
               "machine_ram_gb_decimal": mem_kb * 1024 / 1e9}, s.OUT / "run_info_lookup.json")
    save_json({**json.loads((s.OUT / "run_info_online.json").read_text(encoding="utf-8")),
               **json.loads((s.OUT / "run_info_ksweep.json").read_text(encoding="utf-8")),
               **json.loads((s.OUT / "run_info_lookup.json").read_text(encoding="utf-8"))}, s.OUT / "part3_run_info.json")

    summ = pd.read_csv(s.OUT / "runtime_summary.csv").set_index("system")
    off = pd.read_csv(s.OUT / "offline_online_costs.csv")
    g, st, rl = (summ.loc[n] for n in rb.SYSTEMS)

    # ---------------- Task 6: theory versus measured reduction ----------------
    k5a = allp[allp.K == s.K_CLUSTERS].iloc[0]
    scan = pd.read_csv(s.OUT / "training_rows_read_by_similarity_step.csv").set_index("system")
    cand = {n: float(t2.loc[n, "measured_candidates"]) for n in rb.SYSTEMS}
    is_off = off.phase == "offline preprocessing"
    offline_strict = float(off[is_off & off.stage.str.contains("feature|K-means|assignment|strict")].seconds.sum())
    offline_relaxed = float(off[is_off & off.stage.str.contains("feature|K-means|assignment|relaxed")].seconds.sum())
    red = lambda a, b: (1 - b / a) * 100                                       # noqa: E731
    sim_g = g.similarity_seconds + g.cross_cluster_search_seconds
    sim_r = rl.similarity_seconds + rl.cross_cluster_search_seconds
    load_s = float(off[off.phase == "data loading"].seconds.iloc[0])
    tvr = pd.DataFrame([
        {"measure": "pair-comparison reduction, ALL-PAIRS population (formula, m=53,424)", "kind": "theoretical", "strict_K5": k5a.reduction_percent, "relaxed_L10": np.nan,
         "note": "relaxed: not defined for all pairs (cross-cluster search is run only for the 60 targets)"},
        {"measure": "pair-comparison reduction, TARGET-COHORT executed comparisons", "kind": "theoretical", "strict_K5": red(t2.loc['global', 'theoretical_pair_comparisons'], t2.loc[rb.SYSTEMS[1], 'theoretical_pair_comparisons']),
         "relaxed_L10": red(t2.loc['global', 'theoretical_pair_comparisons'], t2.loc[rb.SYSTEMS[2], 'theoretical_pair_comparisons']), "note": "relaxed searches all outside users too"},
        {"measure": "candidates with usable co-rating evidence (measured count)", "kind": "measured count", "strict_K5": red(cand[rb.SYSTEMS[0]], cand[rb.SYSTEMS[1]]),
         "relaxed_L10": red(cand[rb.SYSTEMS[0]], cand[rb.SYSTEMS[2]]), "note": "counts of similarities actually obtained"},
        {"measure": "training rows read by the similarity step", "kind": "measured count", "strict_K5": red(scan.loc['global', 'training_rows_read_by_similarity_step'], scan.loc[rb.SYSTEMS[1], 'training_rows_read_by_similarity_step']),
         "relaxed_L10": red(scan.loc['global', 'training_rows_read_by_similarity_step'], scan.loc[rb.SYSTEMS[2], 'training_rows_read_by_similarity_step']), "note": "data-access proxy"},
        {"measure": "similarity-computation time (similarity + cross-cluster search)", "kind": "measured time", "strict_K5": red(sim_g, st.similarity_seconds), "relaxed_L10": red(sim_g, sim_r), "note": "median of 5, test"},
        {"measure": "total online execution time (all four online stages)", "kind": "measured time", "strict_K5": red(g.online_total_seconds, st.online_total_seconds), "relaxed_L10": red(g.online_total_seconds, rl.online_total_seconds), "note": "median of 5, test"},
        {"measure": "total online + offline preprocessing, one batch of 60 users", "kind": "measured time", "strict_K5": red(g.online_total_seconds, st.online_total_seconds + offline_strict),
         "relaxed_L10": red(g.online_total_seconds, rl.online_total_seconds + offline_relaxed), "note": "offline cost charged once to this batch"},
        {"measure": "total including data loading (same load for every system)", "kind": "measured time", "strict_K5": red(g.online_total_seconds + load_s, st.online_total_seconds + offline_strict + load_s),
         "relaxed_L10": red(g.online_total_seconds + load_s, rl.online_total_seconds + offline_relaxed + load_s), "note": "reduction shrinks as shared cost is added"}])
    save(tvr, "theory_vs_runtime_reduction.csv")

    # break-even
    save_row = (g.online_total_seconds - st.online_total_seconds) / len(targets)
    extra_rel = (rl.online_total_seconds - g.online_total_seconds) / len(targets)
    be = {"offline_seconds_strict": offline_strict, "offline_seconds_relaxed": offline_relaxed,
          "online_seconds_per_user_global": g.online_total_seconds_per_user, "online_seconds_per_user_strict": st.online_total_seconds_per_user,
          "online_seconds_per_user_relaxed": rl.online_total_seconds_per_user, "strict_saving_seconds_per_user": save_row,
          "strict_break_even_users": offline_strict / save_row if save_row > 0 else None,
          "relaxed_extra_seconds_per_user_vs_global": extra_rel, "relaxed_break_even_users": None if extra_rel >= 0 else offline_relaxed / -extra_rel,
          "note": "break-even = offline cost / per-user online saving; None = never repaid (no saving)"}
    save_json(be, s.OUT / "break_even.json")

    # ---------------- Task 9 ----------------
    saved_val = pd.read_csv(s.PART1 / "validation_predictions.csv")
    saved_val["K"] = saved_val.K.astype(str)
    feature_s = float(off[off.stage.str.startswith('feature')].seconds.iloc[0])
    ktab = ks.build_table(sizes, assignments, targets, timing, feature_s)
    ci_tab = ks.error_increase_vs_global(saved_val)
    save(ktab, "k_sensitivity.csv")
    save(ci_tab, "k_error_increase_vs_global_bootstrap.csv")
    ks.plot(ktab, ci_tab)
    save_json(ks.overhead_model(timing), s.OUT / "similarity_time_overhead_model.json")

    # ---------------- other figures ----------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bottom = np.zeros(3)
    for stage, color in [("similarity", "tab:blue"), ("cross_cluster_search", "tab:red"), ("preparation", "tab:orange"), ("prediction", "tab:green")]:
        vals = np.array([summ.loc[n, f"{stage}_seconds"] for n in rb.SYSTEMS])
        ax.bar(rb.SYSTEMS, vals, bottom=bottom, label=stage.replace("_", " "), color=color)
        bottom += vals
    for i, n in enumerate(rb.SYSTEMS):
        ax.text(i, bottom[i] + 0.2, f"{bottom[i]:.1f} s", ha="center")
    ax.set(ylabel="Online time for 60 target users (s)", title="Measured online time by stage (test requests, median of 5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "fig_stage_runtime.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    show = tvr.iloc[[1, 2, 3, 4, 5, 6]]
    labels_short = ["target-cohort\ncomparisons", "usable\ncandidates", "training rows\nread", "similarity\ntime", "total online\ntime", "online +\noffline"]
    x = np.arange(len(show))
    ax.bar(x - 0.2, show.strict_K5, 0.4, label="strict K=5")
    ax.bar(x + 0.2, show.relaxed_L10, 0.4, label="boundary-relaxed L=10")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(xticks=x, xticklabels=labels_short, ylabel="Reduction versus global CF (%)", title="Theoretical counts versus measured time (negative = more than global)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "fig_theory_vs_measured.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.3))
    rows = mem[(mem.K.isna() | (mem.K == s.K_CLUSTERS)) & (~mem.scenario.str.contains("item-item"))]
    ax.barh([f"{a}\n{b}" for a, b in zip(rows.scenario, rows.structure)], rows.GB_decimal, color="tab:purple")
    ax.set(xscale="log", xlabel="Estimated storage (GB, decimal, log scale)", title="Estimated similarity storage at 8 bytes per value")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "fig_memory_estimates.png", dpi=200)
    plt.close(fig)

    import report_part3
    report_part3.main()
    print(f"Part 3 done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
