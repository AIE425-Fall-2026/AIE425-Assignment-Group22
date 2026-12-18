# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""Neighbor ranking and neighborhood rating prediction."""
import numpy as np

import config as c
from discounting import discount


def ranked_neighbors(sims, method, beta=None):
    """Positive neighbors only, ordered by weight, then overlap, then user id."""
    weight = discount(sims[method].to_numpy(), sims.n.to_numpy(), beta)
    out = sims.assign(similarity=sims[method], weight=np.round(weight, 12))
    out = out[out.weight > 0]          # drops negative, zero and undefined (NaN)
    return out.sort_values(["weight", "n", "neighbor_id"], ascending=[False, False, True])


def predict(ranked, evidence, requests, method, k, mode, target_mean):
    """Predictions aligned with `requests` (array of book ids); NaN = unavailable.

    raw cosine:      sum(w * r_vi) / sum(|w|)
    mean-centered:   mean_u + sum(w * (r_vi - mean_v)) / sum(|w|)
    Pearson:         same mean-centered form
    Only neighbors who rated item i contribute.
    """
    pool = ranked.head(k) if mode == "user_list" else ranked
    order = np.arange(len(pool))
    used = evidence.merge(pool[["neighbor_id", "weight"]].assign(order=order),
                          left_on="user_id", right_on="neighbor_id")
    if mode == "item_specific":
        used = used.sort_values(["book_id", "order"]).groupby("book_id", sort=False).head(k)
    value = used.rating if method == "raw_cosine" else used.deviation
    g = used.assign(num=used.weight * value, den=used.weight.abs()).groupby("book_id").agg(
        num=("num", "sum"), den=("den", "sum"), contributors=("num", "size"))
    g = g.reindex(requests)
    pred = (g.num / g.den.where(g.den > 0)).to_numpy()
    if method != "raw_cosine":
        pred = target_mean + pred
    return np.clip(pred, *c.CLIP), g.contributors.fillna(0).to_numpy(int)
