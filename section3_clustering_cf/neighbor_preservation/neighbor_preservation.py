# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Tasks 2-4: cluster membership and NP@10 = |N10_global(u) ∩ C(u)| / 10."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import settings as s


def per_user(top10, cluster_of, eligible_counts):
    """One row per target user. C(u) excludes u by construction (u is never its own neighbor)."""
    rows = []
    sizes = cluster_of.value_counts()
    for user, g in top10.groupby("target_user_id"):
        kept = int(g.in_target_cluster.sum())
        rows.append({"user_id": user, "cluster": int(cluster_of[user]), "cluster_size_excluding_user": int(sizes[cluster_of[user]] - 1),
                     "eligible_global_neighbors": int(eligible_counts[user]), "listed_neighbors": len(g),
                     "preserved": kept, "excluded": s.TOP_N - kept, "np_at_10": kept / s.TOP_N,
                     "preservation_percent": 100 * kept / s.TOP_N})
    return pd.DataFrame(rows).sort_values("user_id").reset_index(drop=True)


def summary(table):
    v = table.np_at_10
    return {"target_users": len(table), "mean_np_at_10": v.mean(), "median_np_at_10": v.median(),
            "std_np_at_10": v.std(ddof=1), "min_np_at_10": v.min(), "max_np_at_10": v.max(),
            "total_preserved": int(table.preserved.sum()), "total_excluded": int(table.excluded.sum()),
            "pooled_preserved_percent": 100 * table.preserved.sum() / (s.TOP_N * len(table)),
            "users_with_fewer_than_10_eligible": int((table.eligible_global_neighbors < s.TOP_N).sum()),
            "distribution": {f"{x / 10:.1f}": int((table.preserved == x).sum()) for x in range(11)}}


def np_for_every_k(top10, assignments):
    """Supplementary (Q3.8): NP@10 of the same global lists under each saved Part 1 clustering."""
    rows = []
    for k in s.K_ALL:
        labels = assignments.set_index("user_id")[f"cluster_K{k}"]
        same = labels.reindex(top10.target_user_id).to_numpy() == labels.reindex(top10.neighbor_user_id).to_numpy()
        per = pd.Series(same).groupby(top10.target_user_id.to_numpy()).mean()
        size_share = labels.map(labels.value_counts()).reindex(per.index).mean() / len(labels)
        rows.append({"K": k, "mean_np_at_10": per.mean(), "mean_cluster_share_of_users_percent": 100 * size_share})
    return pd.DataFrame(rows)


def plot_distribution(table):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    counts = table.preserved.value_counts().reindex(range(11), fill_value=0)
    ax.bar([x / 10 for x in counts.index], counts.values, width=0.08, color="tab:blue")
    ax.axvline(table.np_at_10.mean(), color="tab:red", ls="--", label=f"mean NP@10 = {table.np_at_10.mean():.2f}")
    ax.set(title="Distribution of NP@10 over the 60 target users (K = 5)", xlabel="NP@10 (preserved global neighbors / 10)",
           ylabel="Number of target users", xticks=[x / 10 for x in range(11)])
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(s.FIGURES / "np_distribution.png", dpi=300)
    plt.close(fig)


def plot_preserved_excluded(table):
    ordered = table.sort_values(["preserved", "user_id"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(ordered))
    ax.bar(x, ordered.preserved, label="preserved (in target's cluster)", color="tab:green")
    ax.bar(x, ordered.excluded, bottom=ordered.preserved, label="excluded (other clusters)", color="tab:red")
    ax.set(title="Global top-10 neighbors: preserved versus excluded, per target user", xlabel="Target users (ordered by NP@10)",
           ylabel="Neighbors among the global top 10", ylim=(0, 10))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "np_preserved_vs_excluded.png", dpi=300)
    plt.close(fig)
