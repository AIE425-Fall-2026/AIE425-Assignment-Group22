# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Group 22 (Shared Work)
# Contributor: Hazem Mohamed Aboelrous - 223105573
# Contributor: Ahmed Nabil Hasan - 223103503
# Contributor: Hussien Naser Mahdy - 223103491
"""Item-based prediction: mean_u + sum(w * (r_uj - mean_u)) / sum(|w|).

mode "fixed_list": only the target item's global top-k similar items may contribute.
mode "rated_topk": the k most similar items among those the user rated in training.
"""
import numpy as np

MODES = ["fixed_list", "rated_topk"]


def lookup(ranked, n_books):
    """Dense rank and weight vectors for one target item."""
    rank = np.full(n_books, np.iinfo(np.int32).max, dtype=np.int64)
    weight = np.zeros(n_books)
    ids = ranked.candidate_id.to_numpy()
    rank[ids] = ranked["rank"].to_numpy()
    weight[ids] = ranked.weight.to_numpy()
    return rank, weight


def neighbours(data, user, rank, k, mode):
    """Row positions (in data.by_user) of the training ratings used for this prediction."""
    where = data.rows(user)
    r = rank[data.books[where]]
    chosen = np.flatnonzero(r <= k) if mode == "fixed_list" else np.flatnonzero(r < np.iinfo(np.int32).max)
    chosen = chosen[np.argsort(r[chosen], kind="stable")][:k]
    return chosen + where.start


def predict_item(data, users, ranked, k, mode):
    """Predictions and contributor counts for `users`; NaN means unavailable."""
    rank, weight = lookup(ranked, data.n_books)
    pred = np.full(len(users), np.nan)
    used = np.zeros(len(users), dtype=int)
    for position, user in enumerate(users):
        rows = neighbours(data, user, rank, k, mode)
        if len(rows):
            w = weight[data.books[rows]]
            value = data.means[user] + (w * data.dev[rows]).sum() / np.abs(w).sum()
            pred[position] = min(5.0, max(1.0, value))
            used[position] = len(rows)
    return pred, used
