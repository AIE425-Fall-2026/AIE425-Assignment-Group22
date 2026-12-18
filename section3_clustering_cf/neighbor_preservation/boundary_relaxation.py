# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Task 8: strict cluster CF plus a limited number of the best external neighbors.

For each prediction (item i) the neighbor pool is
    (cluster raters of i)  union  (the L external raters of i with the highest weighted similarity),
all with positive weight (approved eligibility rule), ordered by weight, and capped at k.
The approved Section 2 `predict()` produces the rating; only the candidate pool differs.
"""
import numpy as np
import pandas as pd

import settings as s
from prediction import predict, ranked_neighbors


def external_choices(evidence_ext, ranked_ext):
    """Evidence rows of external raters, ordered by the external similarity ranking."""
    order = ranked_ext[["neighbor_id", "weight"]].assign(order=np.arange(len(ranked_ext)))
    merged = evidence_ext.merge(order, left_on="user_id", right_on="neighbor_id")
    return merged.sort_values(["book_id", "order"])


def relaxed_predict(user, books, ranked_c, evidence_c, ranked_e, choices, limit, target_mean):
    """Prediction with at most `limit` external neighbors per item, plus neighbor-count details."""
    allowed = choices.groupby("book_id").head(limit)[["user_id", "book_id", "rating", "deviation"]]
    ext_ids = set(allowed.user_id)
    ranked = pd.concat([ranked_c, ranked_e[ranked_e.neighbor_id.isin(ext_ids)]])
    ranked = ranked.sort_values(["weight", "n", "neighbor_id"], ascending=[False, False, True])
    evidence = pd.concat([evidence_c, allowed])
    pred, used = predict(ranked, evidence, books, s.METHOD, s.NEIGHBOURS, s.MODE, target_mean)

    # which neighbors ended up in each item's final top-k, to count the external ones actually used
    order = ranked[["neighbor_id"]].assign(order=np.arange(len(ranked)))
    joined = evidence.merge(order, left_on="user_id", right_on="neighbor_id").sort_values(["book_id", "order"])
    final = joined.groupby("book_id").head(s.NEIGHBOURS)
    external = final.user_id.isin(ext_ids) & ~final.user_id.isin(set(ranked_c.neighbor_id))
    counts = final.assign(external=external).groupby("book_id").agg(neighbors=("user_id", "size"), external=("external", "sum"))
    counts = counts.reindex(books).fillna(0).astype(int)
    assert (counts.neighbors.to_numpy() == used).all()
    return pred, used, counts.external.to_numpy()
