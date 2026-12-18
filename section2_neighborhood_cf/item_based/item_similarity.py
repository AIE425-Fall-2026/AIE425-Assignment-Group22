# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Group 22 (Shared Work)
# Contributor: Hazem Mohamed Aboelrous - 223105573
# Contributor: Ahmed Nabil Hasan - 223103503
# Contributor: Hussien Naser Mahdy - 223103491
"""Item-item adjusted cosine similarity, computed from its definition (training data only).

sim(i,j) = sum_u d_ui d_uj / sqrt(sum_u d_ui^2 * sum_u d_uj^2),  d_ui = r_ui - mean_u,
all sums over the users who rated BOTH items; mean_u is the user's training mean.
"""
import numpy as np
import pandas as pd

MIN_COMMON = 2      # one common rater always gives +1 or -1


class Ratings:
    """Indexed view of one ratings table (no dense matrix)."""

    def __init__(self, frame):
        self.means = np.zeros(frame.user_id.max() + 1)
        user_means = frame.groupby("user_id").rating.mean()
        self.means[user_means.index] = user_means.to_numpy()
        data = frame.assign(deviation=frame.rating - self.means[frame.user_id.to_numpy()])
        self.by_user = data.sort_values(["user_id", "book_id"]).reset_index(drop=True)
        ids = self.by_user.user_id.to_numpy()
        self.start = np.searchsorted(ids, np.arange(len(self.means) + 1))
        self.books = self.by_user.book_id.to_numpy()
        self.ratings = self.by_user.rating.to_numpy()
        self.dev = self.by_user.deviation.to_numpy()
        self.n_books = int(frame.book_id.max()) + 1
        self.counts = np.bincount(self.books, minlength=self.n_books)

    def rows(self, user):
        return slice(self.start[user], self.start[user + 1])


def item_similarities(data, item):
    """All candidates sharing at least one rater with `item` (the item itself is excluded)."""
    own = data.by_user[data.by_user.book_id == item]
    raters = own.user_id.to_numpy()
    lengths = data.start[raters + 1] - data.start[raters]
    # positions of every rating made by the raters of `item`
    positions = np.repeat(data.start[raters] - np.r_[0, np.cumsum(lengths)[:-1]], lengths)
    positions += np.arange(lengths.sum())
    j = data.books[positions]
    di = np.repeat(own.deviation.to_numpy(), lengths)
    dj = data.dev[positions]
    size = data.n_books
    n = np.bincount(j, minlength=size)
    num = np.bincount(j, weights=di * dj, minlength=size)
    a = np.bincount(j, weights=di * di, minlength=size)
    b = np.bincount(j, weights=dj * dj, minlength=size)
    keep = np.flatnonzero(n)
    keep = keep[keep != item]
    ok = (n[keep] >= MIN_COMMON) & (a[keep] > 1e-12) & (b[keep] > 1e-12)
    sim = np.full(len(keep), np.nan)
    k = keep[ok]
    sim[ok] = np.clip(num[k] / np.sqrt(a[k] * b[k]), -1.0, 1.0)
    return pd.DataFrame({"target_id": item, "candidate_id": keep, "common_raters": n[keep],
                         "similarity": sim, "candidate_train_ratings": data.counts[keep]})
