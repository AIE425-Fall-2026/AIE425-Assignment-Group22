# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Part 3, Task 9: effect of K on efficiency, accuracy and coverage.

Reused saved outputs (nothing refitted): cluster_assignments.csv, cluster_sizes.csv, recommendation_comparison.csv,
validation_common_pairs_all_k.csv, validation_predictions.csv, neighbor_preservation_by_K.csv, runtime_measurements.csv.
New: per-K online timing of strict clustering CF on the VALIDATION requests (same Part 1 `cf.run`, 3 passes, median),
which also must reproduce the saved validation predictions of every K.
Test results exist only for the selected K = 5 by design (test is final evaluation only); other K are marked unavailable.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import settings as s
import cluster_based_cf as cf
from comparison_counts import c_cluster, c_global, reduction_and_factor
from evaluation import PAIR, common_metrics, metrics
from paired_stats import paired_bootstrap


def time_sweep(train, means, validation, targets, assignments, saved_val, repeats):
    """Median online and partition times for global and strict CF at every K (validation requests)."""
    rows, checks = [], {}
    users = assignments.user_id.to_numpy()

    def check(frame, key):
        a = frame.sort_values(PAIR).reset_index(drop=True)
        b = saved_val[saved_val.K == key].sort_values(PAIR).reset_index(drop=True)
        return bool(len(a) == len(b) and np.allclose(a.prediction, b.prediction, equal_nan=True))

    g = []
    for r in range(repeats):
        pred, t, _ = cf.run(train, means, validation, targets, s.BETA, s.NEIGHBOURS)
        g.append(t)
        if r == 0:
            checks["global"] = check(pred, "global")
    rows.append({"K": "global", "partition_seconds": 0.0, "similarity_seconds": float(np.median([x["similarity_seconds"] for x in g])),
                 "prediction_seconds": float(np.median([x["prediction_seconds"] for x in g])),
                 "mean_candidates_per_user": g[0]["mean_candidates_per_user"],
                 "similarity_min": min(x["similarity_seconds"] for x in g), "similarity_max": max(x["similarity_seconds"] for x in g)})
    print("  K-sweep global done", flush=True)
    for k in s.K_VALUES:
        parts, ts = [], []
        for r in range(repeats):
            start = time.perf_counter()
            cluster_of, tables = cf.partition(train, users, assignments[f"cluster_K{k}"].to_numpy(), targets)
            parts.append(time.perf_counter() - start)
            pred, t, _ = cf.run(train, means, validation, targets, s.BETA, s.NEIGHBOURS, cluster_of, tables)
            ts.append(t)
            if r == 0:
                checks[str(k)] = check(pred, str(k))
        rows.append({"K": str(k), "partition_seconds": float(np.median(parts)),
                     "similarity_seconds": float(np.median([x["similarity_seconds"] for x in ts])),
                     "prediction_seconds": float(np.median([x["prediction_seconds"] for x in ts])),
                     "mean_candidates_per_user": ts[0]["mean_candidates_per_user"],
                     "similarity_min": min(x["similarity_seconds"] for x in ts), "similarity_max": max(x["similarity_seconds"] for x in ts)})
        print(f"  K-sweep K={k} done", flush=True)
    out = pd.DataFrame(rows)
    out["online_total_seconds"] = out.similarity_seconds + out.prediction_seconds
    return out, checks


def build_table(sizes, assignments, targets, timing, feature_seconds, n_targets=60):
    m = len(assignments)
    cg = c_global(m)
    rec = pd.read_csv(s.PART1 / "recommendation_comparison.csv")
    allk = pd.read_csv(s.PART1 / "validation_common_pairs_all_k.csv").set_index("configuration")
    npk = pd.read_csv(s.PART2 / "neighbor_preservation_by_K.csv").set_index("K")
    fit = pd.read_csv(s.PART1 / "runtime_measurements.csv")
    fit = fit[fit.stage == "k-means fitting (all restarts)"].set_index("K").seconds
    tg = timing.set_index("K")
    rows = []
    for k in s.K_VALUES:
        sz = sizes[sizes.K == k].users.to_numpy()
        cc = c_cluster(sz)
        red, fac, _ = reduction_and_factor(cg, cc)
        col = assignments.set_index("user_id")[f"cluster_K{k}"]
        cc_t = int((col.map(col.value_counts()).reindex(targets) - 1).sum())
        red_t, fac_t, _ = reduction_and_factor(n_targets * (m - 1), cc_t)
        v = rec[(rec.split == "validation") & (rec.K == k) & (rec.method == "clustered")].iloc[0]
        vg = rec[(rec.split == "validation") & (rec.K == k) & (rec.method == "global")].iloc[0]
        t = tg.loc[str(k)]
        base = tg.loc["global"]
        test = rec[(rec.split == "test") & (rec.K == k) & (rec.method == "clustered")]
        rows.append({
            "K": k, "min_cluster": int(sz.min()), "median_cluster": float(np.median(sz)), "max_cluster": int(sz.max()),
            "C_cluster_all_pairs": cc, "reduction_all_pairs_percent": red, "factor_all_pairs": fac,
            "C_cluster_target_cohort": cc_t, "reduction_target_cohort_percent": red_t, "factor_target_cohort": fac_t,
            "val_requested": int(v.requested), "val_successful_own": int(v.successful), "val_coverage_percent_own": v.coverage_percent,
            "val_mae_own_subset": v.mae, "val_rmse_own_subset": v.rmse,
            "val_common_pairs_vs_global": int(v.common_pairs), "val_common_mae_clustered": v.common_mae, "val_common_rmse_clustered": v.common_rmse,
            "val_common_mae_global_same_pairs": vg.common_mae, "val_common_rmse_global_same_pairs": vg.common_rmse,
            "val_all_K_common_pairs": int(allk.loc[f"K={k}", "common_pairs"]), "val_all_K_common_mae": allk.loc[f"K={k}", "common_mae"],
            "val_all_K_common_rmse": allk.loc[f"K={k}", "common_rmse"],
            "mean_np_at_10": npk.loc[k, "mean_np_at_10"],
            "measured_similarity_seconds_val": t.similarity_seconds, "measured_prediction_seconds_val": t.prediction_seconds,
            "measured_online_total_seconds_val": t.online_total_seconds, "measured_partition_seconds_offline": t.partition_seconds,
            "kmeans_fit_seconds_offline": float(fit.loc[k]),
            "similarity_time_reduction_percent": (1 - t.similarity_seconds / base.similarity_seconds) * 100,
            "online_total_time_reduction_percent": (1 - t.online_total_seconds / base.online_total_seconds) * 100,
            "measured_candidates_per_user": t.mean_candidates_per_user,
            "test_metrics": "available (selected K only)" if len(test) else "not computed (test is final evaluation for the selected K only)",
            "test_coverage_percent": float(test.coverage_percent.iloc[0]) if len(test) else np.nan,
            "test_mae_own_subset": float(test.mae.iloc[0]) if len(test) else np.nan,
            "test_rmse_own_subset": float(test.rmse.iloc[0]) if len(test) else np.nan})
    out = pd.DataFrame(rows)
    # one-off offline cost of K-means clustering = feature extraction + K-means fit + cluster-table preparation
    out["offline_seconds_total"] = feature_seconds + out.kmeans_fit_seconds_offline + out.measured_partition_seconds_offline
    saving = (tg.loc["global"].online_total_seconds - out.measured_online_total_seconds_val) / n_targets
    out["online_saving_seconds_per_user"] = saving
    out["break_even_users"] = np.where(saving > 0, out.offline_seconds_total / saving, np.nan)
    out["global_online_total_seconds_val"] = tg.loc["global"].online_total_seconds
    out["global_similarity_seconds_val"] = tg.loc["global"].similarity_seconds
    return out


def error_increase_vs_global(saved_val):
    """User-bootstrap CI of the error increase of each K over global CF on the same all-K common pairs."""
    keys = None
    for key, f in saved_val.groupby("K"):
        k_ = pd.MultiIndex.from_frame(f.dropna(subset=["prediction"])[PAIR])
        keys = k_ if keys is None else keys.intersection(k_)
    g = saved_val[saved_val.K == "global"]
    g = g[pd.MultiIndex.from_frame(g[PAIR]).isin(keys)]
    rows = []
    for k in s.K_VALUES:
        c = saved_val[saved_val.K == str(k)]
        c = c[pd.MultiIndex.from_frame(c[PAIR]).isin(keys)]
        r = paired_bootstrap(g, c)
        rows.append({"K": k, "pairs": r["pairs"], "users": r["users"], "mae_increase_vs_global": r["mae_diff"],
                     "mae_ci95_low": r["mae_diff_ci95"][0], "mae_ci95_high": r["mae_diff_ci95"][1],
                     "rmse_increase_vs_global": r["rmse_diff"], "rmse_ci95_low": r["rmse_diff_ci95"][0],
                     "rmse_ci95_high": r["rmse_diff_ci95"][1], "interval_excludes_zero_mae": r["interval_excludes_zero_mae"],
                     "interval_excludes_zero_rmse": r["interval_excludes_zero_rmse"], "resamples": r["resamples"], "seed": r["seed"]})
    return pd.DataFrame(rows)


def plot(table, ci):
    allk = pd.read_csv(s.PART1 / "validation_common_pairs_all_k.csv").set_index("configuration")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.plot(table.K, table.reduction_all_pairs_percent, marker="o", label="theoretical comparison reduction (all pairs)")
    ax.plot(table.K, table.similarity_time_reduction_percent, marker="s", label="measured similarity-time reduction")
    ax.plot(table.K, table.online_total_time_reduction_percent, marker="^", label="measured total online-time reduction")
    ax.set(xlabel="Number of clusters K", ylabel="Reduction versus global CF (%)", title="Efficiency", xticks=list(table.K))
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(table.K, table.val_all_K_common_mae, marker="o", label="MAE")
    ax.plot(table.K, table.val_all_K_common_rmse, marker="s", label="RMSE")
    ax.axhline(allk.loc["global", "common_mae"], color="tab:blue", ls=":", label="global MAE")
    ax.axhline(allk.loc["global", "common_rmse"], color="tab:orange", ls=":", label="global RMSE")
    ax.set(xlabel="Number of clusters K", ylabel="Error on 935 common validation pairs", title="Accuracy (validation, identical pairs)", xticks=list(table.K))
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.plot(table.K, table.val_coverage_percent_own, marker="o", color="tab:green", label="coverage")
    ax2 = ax.twinx()
    ax2.plot(table.K, table.mean_np_at_10 * 100, marker="s", color="tab:red", label="mean NP@10 (%)")
    ax.set(xlabel="Number of clusters K", ylabel="Validation coverage (%)", title="Coverage and neighbor preservation", xticks=list(table.K))
    ax2.set_ylabel("Mean NP@10 (%)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7)
    ax.grid(alpha=0.3)
    fig.suptitle("Effect of increasing K (60 target users, validation; global CF = reference)")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "fig_k_sensitivity.png", dpi=200)
    plt.close(fig)


def overhead_model(timing, n_targets=60):
    """Descriptive straight-line fit of per-target similarity time against candidates per target
    (global CF and the six strict-K runs, validation). Intercept = cost per target that does not shrink with
    the candidate count (table scans, grouping, ranking set-up); slope = cost per candidate."""
    x = timing.mean_candidates_per_user.to_numpy(float)
    y = timing.similarity_seconds.to_numpy(float) / n_targets
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    per_candidate_us = (timing.similarity_seconds / (n_targets * timing.mean_candidates_per_user) * 1e6).tolist()
    return {"points": int(len(x)), "intercept_seconds_per_target": float(intercept), "slope_seconds_per_candidate": float(slope),
            "r_squared": float(r2), "systems": timing.K.tolist(), "seconds_per_candidate_microseconds": per_candidate_us,
            "interpretation": "descriptive fit over 7 timed systems; not a causal profile"}
