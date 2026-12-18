# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Section 3, Part 2. Run from the project root (does not rerun Sections 1-2 or Part 1):

    python section3_clustering_cf/neighbor_preservation/run_part2.py
"""
import platform
import time

import numpy as np
import pandas as pd

import settings as s                                   # also sets up the import paths
import cost_evaluation as ce
import global_neighbors as gn
import neighbor_preservation as npres
import prediction_analysis as pa
import system_runs as runs
from evaluation import PAIR
from utils.data_preprocessing import save_json
from utils.data_split import load_data_split

LS = s.L_VALUES


def save(frame, name):
    frame.to_csv(s.OUT / name, index=False, float_format="%.10g")


def cost_rows(t, counts, n_targets, n_users, split, selected=None):
    """One row per system: offline cost is reported separately in the offline table."""
    rows = []
    theory_global = counts["cluster_users_theoretical"] + counts["external_users_theoretical"]
    rows.append({"split": split, "system": "global", "similarity_seconds": t["global_similarity"],
                 "cross_cluster_seconds": 0.0, "preparation_seconds": t["global_preparation"],
                 "prediction_seconds": t["global_prediction"], "measured_candidates": counts["global_candidates"],
                 "theoretical_pair_comparisons": theory_global})
    rows.append({"split": split, "system": "strict K=5", "similarity_seconds": t["strict_similarity"],
                 "cross_cluster_seconds": 0.0, "preparation_seconds": t["strict_preparation"],
                 "prediction_seconds": t["strict_prediction"], "measured_candidates": counts["cluster_candidates"],
                 "theoretical_pair_comparisons": counts["cluster_users_theoretical"]})
    for limit in ([selected] if selected is not None else LS):
        if f"relaxed_prediction_L{limit}" not in t:
            continue
        rows.append({"split": split, "system": f"relaxed L={limit}", "similarity_seconds": t["strict_similarity"],
                     "cross_cluster_seconds": t["cross_cluster_similarity"] + t["cross_cluster_assembly"],
                     "preparation_seconds": t["strict_preparation"], "prediction_seconds": t[f"relaxed_prediction_L{limit}"],
                     "measured_candidates": counts["cluster_candidates"] + counts["cross_candidates"],
                     "theoretical_pair_comparisons": counts["cluster_users_theoretical"] + counts["external_users_theoretical"]})
    out = pd.DataFrame(rows)
    out["online_total_seconds"] = out[["similarity_seconds", "cross_cluster_seconds", "preparation_seconds", "prediction_seconds"]].sum(axis=1)
    return out


def main():
    s.FIGURES.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train, validation, test = load_data_split()                         # saved split, never regenerated
    means = train.groupby("user_id").rating.mean()
    targets = pd.read_csv(s.SECTION2 / "outputs" / "target_users.csv").user_id.tolist()
    assignments = pd.read_csv(s.PART1 / "cluster_assignments.csv")
    assert set(assignments.user_id) == set(train.user_id)               # clustering covers every training user
    cluster_of = pd.Series(assignments[f"cluster_K{s.K_CLUSTERS}"].to_numpy(), index=assignments.user_id)
    n_users = len(cluster_of)

    start = time.perf_counter()
    own, external = runs.partition(train, cluster_of, targets)
    offline = {"build_cluster_and_external_row_tables": time.perf_counter() - start}

    print("validation pass (global, strict and relaxed for every L)", flush=True)
    frames, details, t_val, c_val, _, ranked_global = runs.run_pass(train, means, validation, targets, cluster_of, own, external, LS, keep=True)
    # consistency with the approved Part 1 run: same global and strict validation predictions
    saved = pd.read_csv(s.PART1 / "validation_predictions.csv")
    saved["K"] = saved.K.astype(str)
    for name, key in [("global", "global"), ("strict", "5")]:
        a = frames[name].sort_values(PAIR).reset_index(drop=True)
        b = saved[saved.K == key].sort_values(PAIR).reset_index(drop=True)
        assert len(a) == len(b) and np.allclose(a.prediction, b.prediction, equal_nan=True), name
    print("global and strict predictions reproduce the saved Part 1 validation predictions", flush=True)

    # ---- Tasks 1-4: neighbors and preservation ----
    tops, comparison = [], []
    for user in sorted(ranked_global):
        ranked = ranked_global[user]
        top = ranked.head(s.TOP_N).copy()
        top["rank"] = range(1, len(top) + 1)
        tops.append(pd.DataFrame({
            "target_user_id": user, "neighbor_user_id": top.neighbor_id.to_numpy(), "global_rank": top["rank"].to_numpy(),
            "common_items": top.n.to_numpy(), "similarity_before_discount": top.similarity.to_numpy(),
            "weighted_similarity_beta40": top.weight.to_numpy(), "target_cluster": int(cluster_of[user]),
            "neighbor_cluster": cluster_of.reindex(top.neighbor_id).to_numpy()}))
        comparison.append(gn.comparison_evidence(user, ranked, cluster_of))
    top10 = pd.concat(tops, ignore_index=True)
    top10["in_target_cluster"] = top10.neighbor_cluster == top10.target_cluster
    assert (top10.target_user_id != top10.neighbor_user_id).all()
    eligible = pd.DataFrame(comparison).set_index("target_user_id").eligible_global_neighbors
    save(top10, "global_top10_neighbors.csv")
    save(pd.DataFrame(comparison), "similarity_evidence_in_vs_out_of_cluster.csv")
    np_table = npres.per_user(top10, cluster_of, eligible)
    np_summary = npres.summary(np_table)
    save(np_table, "neighbor_preservation_per_user.csv")
    save_json(np_summary, s.OUT / "neighbor_preservation_summary.json")
    npres.plot_distribution(np_table)
    npres.plot_preserved_excluded(np_table)
    save(npres.np_for_every_k(top10, assignments), "neighbor_preservation_by_K.csv")

    # ---- Tasks 5-7 ----
    five = pa.lowest_five(np_table)
    users5, pairs5, summary5 = pa.five_users_tables(five, top10, frames)
    save(users5, "lowest_five_users.csv")
    save(pairs5, "lowest_five_predictions.csv")
    save(summary5, "lowest_five_prediction_comparison.csv")
    relation, correlations = pa.relationship(np_table, frames)
    pa.plot_np_vs_error(relation)
    save(relation, "np_vs_prediction_error_per_user.csv")
    save(correlations, "np_vs_prediction_error_correlations.csv")

    # ---- Task 6: global versus strict (validation) ----
    base = {"global": frames["global"], "strict K=5": frames["strict"]}
    save(ce.accuracy_table(base, "validation"), "global_vs_strict_validation.csv")
    save(pd.concat([frames["global"].assign(system="global"), frames["strict"].assign(system="strict K=5")]), "global_vs_strict_predictions_validation.csv")

    # ---- Task 8: boundary relaxation, parameter grid on VALIDATION only ----
    systems = {"global": frames["global"], "strict K=5": frames["strict"], **{f"relaxed L={L}": frames[f"relaxed_L{L}"] for L in LS}}
    grid = ce.accuracy_table(systems, "validation")
    external_added = details.groupby("limit_L").agg(mean_external_used=("external_used", "mean"), pairs_with_external=("external_used", lambda v: int((v > 0).sum())),
                                                     max_external_used=("external_used", "max")).reset_index()
    grid["limit_L"] = grid.system.str.extract(r"L=(\d+)").astype(float)
    grid = grid.merge(external_added, on="limit_L", how="left")
    costs_val = cost_rows(t_val, c_val, len(targets), n_users, "validation")
    grid = grid.merge(costs_val[["system", "online_total_seconds", "cross_cluster_seconds", "measured_candidates", "theoretical_pair_comparisons"]], on="system", how="left")
    save(grid, "boundary_relaxation_parameter_comparison.csv")
    relaxed = grid[grid.system.str.startswith("relaxed")]
    ok = relaxed[relaxed.coverage_percent >= 0.95 * relaxed.coverage_percent.max()]
    best = ok.sort_values(["common_rmse", "limit_L"]).iloc[0]
    strict_row = grid[grid.system == "strict K=5"].iloc[0]
    chosen_limit = int(best.limit_L)
    improves = bool(best.common_rmse < strict_row.common_rmse)
    rule = ("lowest validation RMSE on the pairs predicted by global, strict and every relaxed configuration, among relaxed "
            "configurations whose coverage is within 95% of the best relaxed coverage; ties go to the smaller L. Cost is "
            "independent of L (the cross-cluster search runs for every L>0), so it does not separate the candidates.")
    ce.plot_tradeoff(grid)
    save(pd.concat([frames[f"relaxed_L{L}"].assign(limit_L=L, split="validation") for L in LS]), "boundary_relaxed_predictions.csv")
    save(details.assign(split="validation"), "boundary_relaxed_neighbor_details.csv")

    # ---- final evaluation on the untouched test split (after selection; nothing is tuned on it) ----
    print(f"selected L={chosen_limit}; test pass", flush=True)
    test_runs = []
    for repeat in range(s.TIMING_REPEATS):
        f_t, d_t, t_t, c_t, _, _ = runs.run_pass(train, means, test, targets, cluster_of, own, external, [chosen_limit])
        test_runs.append((f_t, d_t, t_t, c_t))
        print(f"  test repeat {repeat + 1} done", flush=True)
    f_test = test_runs[0][0]
    t_test = {k: float(np.median([r[2][k] for r in test_runs])) for k in test_runs[0][2]}
    final = {"global": f_test["global"], "strict K=5": f_test["strict"], f"relaxed L={chosen_limit}": f_test[f"relaxed_L{chosen_limit}"]}
    final_table = ce.accuracy_table(final, "test")
    pairwise = []
    for name in list(final)[1:]:
        both = ce.paired_two(final["global"], final[name])
        pairwise.append({"comparison": f"global vs {name}", **{f"global_{k}": v for k, v in both["a"].items()},
                         **{f"other_{k}": v for k, v in both["b"].items()}})
    save(final_table, "final_comparison_test.csv")
    save(pd.DataFrame(pairwise), "final_pairwise_comparison_test.csv")
    save(pd.concat([v.assign(system=k) for k, v in final.items()]), "final_predictions_test.csv")
    costs_test = cost_rows(t_test, test_runs[0][3], len(targets), n_users, "test", selected=chosen_limit)
    save(pd.concat([costs_val, costs_test]), "computational_cost.csv")
    offline_row = {"stage": "offline: split training rows into cluster and external-cluster tables (K=5)", "seconds": offline["build_cluster_and_external_row_tables"]}
    part1_cost = pd.read_csv(s.PART1 / "runtime_measurements.csv")
    save(pd.concat([pd.DataFrame([offline_row]), part1_cost[part1_cost.stage.str.contains("feature|k-means|split rows") & (part1_cost.K.astype(str).isin(["", "nan", "5", "5.0"]))].assign(stage=lambda f: "Part 1 offline: " + f.stage)[["stage", "seconds"]]]),
         "offline_cost.csv")

    save_json({"selected_limit_L": chosen_limit, "selection_data": "validation only", "selection_rule": rule,
               "improves_common_pair_rmse_over_strict": improves, "validation_common_rmse": float(best.common_rmse),
               "strict_validation_common_rmse": float(strict_row.common_rmse),
               "global_validation_common_rmse": float(grid[grid.system == "global"].common_rmse.iloc[0]),
               "validation_coverage_percent": float(best.coverage_percent), "grid": LS, "K": s.K_CLUSTERS,
               "beta": s.BETA, "k": s.NEIGHBOURS, "seed": s.SEED, "timing_repeats_test": s.TIMING_REPEATS,
               "target_users": len(targets), "training_users": n_users,
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                               "system": platform.platform(), "logical_cpus": __import__("os").cpu_count()}},
              s.OUT / "boundary_relaxation_selected_configuration.json")
    import report_part2
    report_part2.main()
    print(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
