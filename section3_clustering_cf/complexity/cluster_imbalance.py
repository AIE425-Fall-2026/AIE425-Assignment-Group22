# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Part 3, Task 8: effect of cluster imbalance on the comparison count."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import settings as s
from comparison_counts import c_cluster, c_global


def balanced_sizes(m, k):
    """m users in k clusters whose sizes differ by at most one (integer sizes)."""
    base, extra = divmod(m, k)
    return [base + 1] * extra + [base] * (k - extra)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def imbalance_table(sizes, m):
    cg = c_global(m)
    rows = []
    for k in s.K_VALUES:
        sz = sizes[sizes.K == k].users.to_numpy()
        actual, bal = c_cluster(sz), c_cluster(balanced_sizes(m, k))
        extreme = c_cluster([m - (k - 1)] + [1] * (k - 1))
        rows.append({"K": k, "min_size": int(sz.min()), "median_size": float(np.median(sz)), "max_size": int(sz.max()),
                     "size_cv": float(sz.std() / sz.mean()), "gini": gini(sz), "C_actual": actual, "C_balanced": bal,
                     "actual_over_balanced": actual / bal, "extra_comparisons_vs_balanced": actual - bal,
                     "reduction_actual_percent": (1 - actual / cg) * 100, "reduction_balanced_percent": (1 - bal / cg) * 100,
                     "C_extreme_one_giant_cluster": extreme, "reduction_extreme_percent": (1 - extreme / cg) * 100,
                     "expected_online_comparisons_per_user": 2 * actual / m, "balanced_online_comparisons_per_user": 2 * bal / m})
    return pd.DataFrame(rows)


def k5_table(sizes, m):
    sz = sizes[sizes.K == s.K_CLUSTERS].sort_values("cluster")
    bal = balanced_sizes(m, s.K_CLUSTERS)
    per_bal = [n * (n - 1) // 2 for n in bal]
    rows = []
    for (c, n), b_n, b_c in zip(zip(sz.cluster, sz.users), bal, per_bal):
        rows.append({"cluster": int(c), "users": int(n), "comparisons": int(n) * (int(n) - 1) // 2,
                     "balanced_cluster_users": b_n, "balanced_cluster_comparisons": b_c})
    out = pd.DataFrame(rows)
    out["share_of_actual_total_percent"] = 100 * out.comparisons / out.comparisons.sum()
    total = pd.DataFrame([{"cluster": "TOTAL", "users": int(out.users.sum()), "comparisons": int(out.comparisons.sum()),
                           "balanced_cluster_users": sum(bal), "balanced_cluster_comparisons": sum(per_bal),
                           "share_of_actual_total_percent": 100.0}])
    return pd.concat([out, total], ignore_index=True)


def plot(table_k5, imbalance):
    body = table_k5[table_k5.cluster != "TOTAL"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(body))
    axes[0].bar(x - 0.2, body.comparisons / 1e6, 0.4, label="actual clusters")
    axes[0].bar(x + 0.2, body.balanced_cluster_comparisons / 1e6, 0.4, label="balanced clusters (same m and K)")
    axes[0].set(xticks=x, xticklabels=[f"{c}\n{n / 1000:.1f}k users" for c, n in zip(body.cluster, body.users)],
                xlabel="Cluster ID (size)", ylabel="Within-cluster comparisons (millions)", title="K = 5: comparisons per cluster")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].plot(imbalance.K, imbalance.actual_over_balanced, marker="o")
    axes[1].axhline(1, color="grey", ls=":")
    axes[1].set(xlabel="Number of clusters K", ylabel="Actual / balanced comparison count",
                title="Imbalance penalty for every tested K", xticks=list(imbalance.K))
    axes[1].grid(alpha=0.3)
    fig.suptitle("Effect of cluster imbalance on pairwise comparisons (53,424 users)")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "fig_cluster_imbalance.png", dpi=200)
    plt.close(fig)
