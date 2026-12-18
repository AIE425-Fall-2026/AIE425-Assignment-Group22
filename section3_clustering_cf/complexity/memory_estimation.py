# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Part 3, Task 7: storage estimates for similarity matrices (64-bit floats, 8 bytes per value).

These are ESTIMATES of what a stored matrix would need. The implemented system never allocates a
dense matrix: it computes each target user's similarities on demand from the sparse rating table
(approved Section 2 `similarities()`), so measured process memory is reported separately
(runtime_benchmark.py / bench_worker.py).
Units: decimal (1 MB = 10^6 B, 1 GB = 10^9 B) and binary (1 MiB = 2^20 B, 1 GiB = 2^30 B) are both given.
"""
import pandas as pd

import settings as s

B = s.BYTES_PER_VALUE


def fmt(n_bytes):
    return {"bytes": int(n_bytes), "MB_decimal": n_bytes / 1e6, "GB_decimal": n_bytes / 1e9,
            "MiB_binary": n_bytes / 2 ** 20, "GiB_binary": n_bytes / 2 ** 30}


def estimates(m, n_items, sizes_by_k, n_targets, candidates_per_target):
    rows = []

    def add(scenario, structure, formula, values, includes_diagonal, K=None):
        rows.append({"scenario": scenario, "K": K, "structure": structure, "formula": formula,
                     "stored_values": int(values), "diagonal_included": includes_diagonal, **fmt(values * B)})

    add("global user-user", "dense square matrix", "m^2 x 8 B", m * m, True)
    add("global user-user", "symmetric, unique off-diagonal pairs", "m(m-1)/2 x 8 B", m * (m - 1) // 2, False)
    for k, sz in sizes_by_k.items():
        add("cluster-restricted user-user", "cluster-wise dense squares", "sum_c m_c^2 x 8 B", sum(int(n) ** 2 for n in sz), True, k)
        add("cluster-restricted user-user", "cluster-wise symmetric, unique off-diagonal pairs", "sum_c m_c(m_c-1)/2 x 8 B",
            sum(int(n) * (int(n) - 1) // 2 for n in sz), False, k)
    add("global item-item (reference)", "dense square matrix", "n^2 x 8 B", n_items ** 2, True)
    add("global item-item (reference)", "symmetric, unique off-diagonal pairs", "n(n-1)/2 x 8 B", n_items * (n_items - 1) // 2, False)
    add("as implemented: target rows only, global", "60 target rows x up to (m-1) candidates", "60 x (m-1) x 8 B",
        n_targets * (m - 1), False)
    add("as implemented: target rows only, strict K=5", "60 target rows x cluster-mates",
        "sum_targets (m_c-1) x 8 B", candidates_per_target, False, s.K_CLUSTERS)
    return pd.DataFrame(rows)
