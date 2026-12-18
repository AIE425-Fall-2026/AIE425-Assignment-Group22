# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Part 3, Tasks 1-4: theoretical similarity-comparison counts, reductions and factors.

Two populations are kept apart everywhere:
  ALL-PAIRS    every pair of the m = 53,424 training users (the assignment formulas)
  TARGET-COHORT the 60 target users compared with candidate users (what the experiments execute)
All counts use Python integers (exact).
"""
import numpy as np
import pandas as pd

import settings as s


def c_global(m):
    return m * (m - 1) // 2


def c_cluster(sizes):
    return sum(int(n) * (int(n) - 1) // 2 for n in sizes)


def reduction_and_factor(cg, cc):
    """(reduction %, factor, note). Undefined values are returned as NaN/inf with an explicit note."""
    if cg == 0:
        return float("nan"), float("nan"), "undefined: C_global = 0 (fewer than two users)"
    reduction = (1 - cc / cg) * 100
    if cc == 0:
        return reduction, float("inf"), "C_cluster = 0 (every cluster has at most one user): factor is infinite"
    return reduction, cg / cc, "defined"


def edge_cases():
    rows = []
    for name, cg, cc in [("normal", 10, 4), ("one user", 0, 0), ("all singleton clusters", 10, 0), ("no clustering effect (K=1)", 10, 10)]:
        red, fac, note = reduction_and_factor(cg, cc)
        rows.append({"case": name, "C_global": cg, "C_cluster": cc, "reduction_percent": red, "factor": fac, "handling": note})
    return pd.DataFrame(rows)


def all_pairs_table(assignments, sizes):
    m = len(assignments)
    cg = c_global(m)
    rows = []
    for k in s.K_VALUES:
        sz = sizes[sizes.K == k].users.to_numpy()
        assert sz.sum() == m and len(sz) == k, f"cluster sizes of K={k} do not sum to m"
        cc = c_cluster(sz)
        red, fac, note = reduction_and_factor(cg, cc)
        rows.append({"population": "all-pairs (all training users)", "K": k, "m": m, "sum_of_cluster_sizes": int(sz.sum()),
                     "C_global": cg, "C_cluster": cc, "reduction_percent": red, "factor": fac, "note": note})
    return pd.DataFrame(rows)


def target_cohort_table(assignments, targets):
    """Executed comparison counts: each target user against every other user (global) or its cluster mates (strict)."""
    m = len(assignments)
    n_t = len(targets)
    cg = n_t * (m - 1)
    rows = []
    for k in s.K_VALUES:
        col = assignments.set_index("user_id")[f"cluster_K{k}"]
        size_of = col.map(col.value_counts())
        cc = int((size_of.reindex(targets) - 1).sum())
        red, fac, note = reduction_and_factor(cg, cc)
        rows.append({"population": "target cohort (60 targets x candidates)", "K": k, "target_users": n_t, "m": m,
                     "C_global_target": cg, "C_cluster_target": cc, "reduction_percent": red, "factor": fac, "note": note})
    return pd.DataFrame(rows)


def by_cluster_table(sizes, k):
    sz = sizes[sizes.K == k].sort_values("cluster")
    cc = [int(n) * (int(n) - 1) // 2 for n in sz.users]
    total = sum(cc)
    return pd.DataFrame({"K": k, "cluster": sz.cluster.to_numpy(), "users": sz.users.to_numpy(), "comparisons": cc,
                         "share_of_total_percent": [100 * c / total for c in cc]})


def rows_scanned_table(train, assignments, targets):
    """Training rows that each system's similarity step has to read for the 60 targets (data-access proxy)."""
    col = assignments.set_index("user_id")[f"cluster_K{s.K_CLUSTERS}"]
    rows_in = train.groupby(col.reindex(train.user_id).to_numpy()).size()
    t_clusters = col.reindex(targets).to_numpy()
    global_rows = len(train) * len(targets)
    strict_rows = int(sum(rows_in[c] for c in t_clusters))
    relaxed_rows = int(strict_rows + sum(len(train) - rows_in[c] for c in t_clusters))
    return pd.DataFrame([
        {"system": "global", "training_rows_read_by_similarity_step": global_rows},
        {"system": f"strict K={s.K_CLUSTERS}", "training_rows_read_by_similarity_step": strict_rows},
        {"system": f"relaxed L={s.LIMIT_L}", "training_rows_read_by_similarity_step": relaxed_rows}]).assign(
        training_rows_in_train=len(train), target_users=len(targets))
