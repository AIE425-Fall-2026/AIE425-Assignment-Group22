# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""User-user similarities computed from their definitions over co-rated items only."""
import numpy as np
import pandas as pd

import config as c


def _ratio(numerator, a, b, eps=1e-12):
    """numerator / sqrt(a*b); NaN (undefined) when either sum of squares is zero."""
    ok = (a > eps) & (b > eps)
    out = np.full(len(numerator), np.nan)
    out[ok] = numerator[ok] / np.sqrt(a[ok] * b[ok])
    return np.clip(out, -1.0, 1.0)


def similarities(target, fit, means):
    """All candidates sharing >= 1 item with `target`; NaN where overlap < MIN_OVERLAP."""
    own = fit.loc[fit.user_id == target, ["book_id", "rating"]]
    other = fit[fit.book_id.isin(own.book_id) & (fit.user_id != target)]
    m = other.merge(own, on="book_id", suffixes=("_v", "_u"))
    x = m.rating_u.to_numpy(np.int64)
    y = m.rating_v.to_numpy(np.int64)
    dx = x - means[target]
    dy = y - means.reindex(m.user_id).to_numpy()
    g = pd.DataFrame({"neighbor_id": m.user_id.to_numpy(), "x": x, "y": y, "xy": x * y, "xx": x * x,
                      "yy": y * y, "cxy": dx * dy, "cxx": dx * dx, "cyy": dy * dy}
                     ).groupby("neighbor_id").sum()
    g["n"] = m.groupby("user_id").size()
    n = g.n.to_numpy(np.int64)
    raw = _ratio(g.xy.to_numpy(float), g.xx.to_numpy(float), g.yy.to_numpy(float))
    centered = _ratio(g.cxy.to_numpy(), g.cxx.to_numpy(), g.cyy.to_numpy())
    # Pearson with means over the common items; integer sums make zero variance exact.
    sx, sy = g.x.to_numpy(np.int64), g.y.to_numpy(np.int64)
    pearson = _ratio((n * g.xy.to_numpy() - sx * sy).astype(float),
                     (n * g.xx.to_numpy() - sx * sx).astype(float),
                     (n * g.yy.to_numpy() - sy * sy).astype(float))
    out = pd.DataFrame({"neighbor_id": g.index.to_numpy(), "n": n, "raw_cosine": raw,
                        "mean_centered_cosine": centered, "pearson": pearson})
    out.loc[out.n < c.MIN_OVERLAP, c.METHODS] = np.nan
    return out
