# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""Mean-centered cosine user CF, global or restricted to the target's cluster.

Both use the Section 2 functions unchanged: similarities(), ranked_neighbors(), predict().
The only difference is which users' training rows are searched.
"""
import time

import numpy as np
import pandas as pd

import settings as s
from evaluation import PAIR
from prediction import predict, ranked_neighbors
from similarity import similarities


def partition(train, user_ids, labels, targets):
    """Offline step: the training rows of each cluster that contains a target user."""
    cluster_of = pd.Series(labels, index=user_ids)
    row_cluster = cluster_of.reindex(train.user_id).to_numpy()
    tables = {c: train[row_cluster == c] for c in sorted(set(cluster_of.reindex(targets)))}
    return cluster_of, tables


def run(train, means, requests, targets, beta, k, cluster_of=None, tables=None, keep_sims=False):
    """Predictions for `requests`, with similarity and prediction time per stage."""
    parts, sim_seconds, pred_seconds, kept, candidates = [], 0.0, 0.0, {}, []
    ordered = requests[requests.user_id.isin(targets)].sort_values(PAIR).reset_index(drop=True)
    for user, req in ordered.groupby("user_id", sort=False):
        start = time.perf_counter()
        fit = train if cluster_of is None else tables[cluster_of[user]]
        sims = similarities(user, fit, means)
        sim_seconds += time.perf_counter() - start

        start = time.perf_counter()
        books = req.book_id.to_numpy()
        evidence = fit[fit.book_id.isin(books) & (fit.user_id != user)]
        evidence = evidence.assign(deviation=evidence.rating - means.reindex(evidence.user_id).to_numpy())
        ranked = ranked_neighbors(sims, s.METHOD, beta)
        pred, used = predict(ranked, evidence, books, s.METHOD, k, s.MODE, means[user])
        pred_seconds += time.perf_counter() - start
        parts.append(req.assign(prediction=pred, contributors=used))
        candidates.append(len(sims))
        if keep_sims:
            kept[user] = sims
    out = pd.concat(parts, ignore_index=True)
    timing = {"similarity_seconds": sim_seconds, "prediction_seconds": pred_seconds,
              "mean_candidates_per_user": float(np.mean(candidates)), "target_users": len(parts)}
    return out, timing, kept
