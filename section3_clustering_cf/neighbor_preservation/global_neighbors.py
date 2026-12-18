# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Task 1: global top-10 neighbors from the approved Section 2 functions (training data only)."""
import pandas as pd

import settings as s
from prediction import ranked_neighbors


def top_neighbors(user, sims, cluster_of):
    """Top-N eligible neighbors (positive discounted mean-centered cosine, at least 2 common items)."""
    ranked = ranked_neighbors(sims, s.METHOD, s.BETA)
    top = ranked.head(s.TOP_N).copy()
    top["rank"] = range(1, len(top) + 1)
    out = pd.DataFrame({
        "target_user_id": user, "neighbor_user_id": top.neighbor_id.to_numpy(), "global_rank": top["rank"].to_numpy(),
        "common_items": top.n.to_numpy(), "similarity_before_discount": top.similarity.to_numpy(),
        "weighted_similarity_beta40": top.weight.to_numpy(), "target_cluster": int(cluster_of[user]),
        "neighbor_cluster": cluster_of.reindex(top.neighbor_id).to_numpy()})
    out["in_target_cluster"] = out.neighbor_cluster == out.target_cluster
    return out, ranked


def comparison_evidence(user, ranked, cluster_of):
    """Best in-cluster and best external neighbor of the global ranking (supports Q3.5)."""
    flag = cluster_of.reindex(ranked.neighbor_id).to_numpy() == cluster_of[user]
    inside, outside = ranked[flag], ranked[~flag]
    return {"target_user_id": user, "eligible_global_neighbors": len(ranked),
            "eligible_in_cluster": int(flag.sum()), "eligible_external": int((~flag).sum()),
            "best_in_cluster_weight": inside.weight.max(), "best_external_weight": outside.weight.max(),
            "mean_top10_in_cluster_weight": inside.weight.head(s.TOP_N).mean(),
            "mean_top10_external_weight": outside.weight.head(s.TOP_N).mean(),
            "best_overall_is_external": bool(len(ranked) and not flag[0])}
