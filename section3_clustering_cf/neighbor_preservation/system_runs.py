# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Online runs of the three systems with per-stage timing and candidate counts.

global:  similarities against every training user (Section 2 functions, unchanged)
strict:  similarities against the target's cluster only
relaxed: strict, plus a cross-cluster similarity search over all other clusters, then
         up to L external raters per item (boundary_relaxation.py)
"""
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import settings as s
from boundary_relaxation import external_choices, relaxed_predict
from evaluation import PAIR
from prediction import predict, ranked_neighbors
from similarity import similarities


def evidence_for(table, user, books, means):
    rows = table[table.book_id.isin(books) & (table.user_id != user)]
    return rows.assign(deviation=rows.rating - means.reindex(rows.user_id).to_numpy())


def partition(train, cluster_of, targets):
    """Offline: per target cluster, its own rows and the other clusters' rows (plus the cluster's target users)."""
    row_cluster = cluster_of.reindex(train.user_id).to_numpy()
    own, external = {}, {}
    for c in sorted(set(cluster_of.reindex(targets))):
        own[c] = train[row_cluster == c]
        in_c_targets = [u for u in targets if cluster_of[u] == c]
        external[c] = pd.concat([train[row_cluster != c], train[train.user_id.isin(in_c_targets)]])
    return own, external


def run_pass(train, means, requests, targets, cluster_of, own, external, limits, keep=False):
    """Predictions for every system, summed stage timings and candidate counts."""
    t, frames, details, count = defaultdict(float), defaultdict(list), [], defaultdict(list)
    kept = {}
    ordered = requests[requests.user_id.isin(targets)].sort_values(PAIR).reset_index(drop=True)
    users = train.user_id.nunique()
    for user, req in ordered.groupby("user_id", sort=False):
        c, books, tm = cluster_of[user], req.book_id.to_numpy(), means[user]

        start = time.perf_counter()
        sims_g = similarities(user, train, means)
        t["global_similarity"] += time.perf_counter() - start
        start = time.perf_counter()
        ranked_g = ranked_neighbors(sims_g, s.METHOD, s.BETA)
        evidence_g = evidence_for(train, user, books, means)
        t["global_preparation"] += time.perf_counter() - start
        start = time.perf_counter()
        pred, used = predict(ranked_g, evidence_g, books, s.METHOD, s.NEIGHBOURS, s.MODE, tm)
        t["global_prediction"] += time.perf_counter() - start
        frames["global"].append(req.assign(prediction=pred, contributors=used))

        start = time.perf_counter()
        sims_c = similarities(user, own[c], means)
        t["strict_similarity"] += time.perf_counter() - start
        start = time.perf_counter()
        ranked_c = ranked_neighbors(sims_c, s.METHOD, s.BETA)
        evidence_c = evidence_for(own[c], user, books, means)
        t["strict_preparation"] += time.perf_counter() - start
        start = time.perf_counter()
        pred, used = predict(ranked_c, evidence_c, books, s.METHOD, s.NEIGHBOURS, s.MODE, tm)
        t["strict_prediction"] += time.perf_counter() - start
        frames["strict"].append(req.assign(prediction=pred, contributors=used))

        if limits:
            start = time.perf_counter()
            sims_e = similarities(user, external[c], means)
            sims_e = sims_e[cluster_of.reindex(sims_e.neighbor_id).to_numpy() != c]
            t["cross_cluster_similarity"] += time.perf_counter() - start
            start = time.perf_counter()
            ranked_e = ranked_neighbors(sims_e, s.METHOD, s.BETA)
            evidence_e = evidence_for(external[c], user, books, means)
            evidence_e = evidence_e[cluster_of.reindex(evidence_e.user_id).to_numpy() != c]
            choices = external_choices(evidence_e, ranked_e)
            available = choices.groupby("book_id").size().reindex(books).fillna(0).astype(int).to_numpy()
            t["cross_cluster_assembly"] += time.perf_counter() - start
            for limit in limits:
                start = time.perf_counter()
                pred, used, ext_used = relaxed_predict(user, books, ranked_c, evidence_c, ranked_e, choices, limit, tm)
                t[f"relaxed_prediction_L{limit}"] += time.perf_counter() - start
                frames[f"relaxed_L{limit}"].append(req.assign(prediction=pred, contributors=used, external_used=ext_used))
                details.append(pd.DataFrame({"limit_L": limit, "user_id": user, "book_id": books, "neighbors_used": used,
                                             "external_used": ext_used, "external_raters_available": available}))
            count["cross_candidates"].append(len(sims_e))
        count["global_candidates"].append(len(sims_g))
        count["cluster_candidates"].append(len(sims_c))
        count["cluster_users_theoretical"].append(int((cluster_of == c).sum()) - 1)
        count["external_users_theoretical"].append(int((cluster_of != c).sum()))
        if keep:
            kept[user] = ranked_g
    out = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    return out, (pd.concat(details, ignore_index=True) if details else None), dict(t), {
        k: float(np.sum(v)) for k, v in count.items()}, users, kept
