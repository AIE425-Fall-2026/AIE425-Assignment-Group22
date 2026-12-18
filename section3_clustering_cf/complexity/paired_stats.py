# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Paired user-level (cluster) bootstrap for error differences between two systems on identical pairs.

Resampling whole users (each user contributes ~20 correlated pairs) keeps the interval honest.
Used only to describe uncertainty; nothing is tuned on it. Seed 425.
"""
import numpy as np
import pandas as pd

import settings as s

PAIR = ["user_id", "book_id"]


def paired_bootstrap(a, b, resamples=None, seed=None):
    """Systems a and b: frames with user_id, book_id, rating, prediction. Pairs both predicted only.
    Returns mean (b - a) for absolute error, MSE and RMSE with 95% user-bootstrap intervals."""
    resamples = resamples or s.BOOTSTRAP_RESAMPLES
    seed = s.SEED if seed is None else seed
    a, b = a.dropna(subset=["prediction"]), b.dropna(subset=["prediction"])
    m = a[PAIR + ["rating", "prediction"]].merge(b[PAIR + ["prediction"]], on=PAIR, suffixes=("_a", "_b"))
    m["ae_a"], m["ae_b"] = (m.rating - m.prediction_a).abs(), (m.rating - m.prediction_b).abs()
    m["se_a"], m["se_b"] = (m.rating - m.prediction_a) ** 2, (m.rating - m.prediction_b) ** 2
    g = m.groupby("user_id").agg(n=("rating", "size"), ae_a=("ae_a", "sum"), ae_b=("ae_b", "sum"),
                                 se_a=("se_a", "sum"), se_b=("se_b", "sum"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (resamples, len(g)))
    n = g.n.to_numpy()[idx].sum(1)

    def boot(col):
        return g[col].to_numpy()[idx].sum(1) / n

    out = {"pairs": int(g.n.sum()), "users": len(g), "resamples": resamples, "seed": seed}
    d_mae = boot("ae_b") - boot("ae_a")
    d_mse = boot("se_b") - boot("se_a")
    d_rmse = np.sqrt(boot("se_b")) - np.sqrt(boot("se_a"))
    N = g.n.sum()
    out["mae_diff"] = float(g.ae_b.sum() / N - g.ae_a.sum() / N)
    out["mae_diff_ci95"] = [float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))]
    out["mse_diff"] = float(g.se_b.sum() / N - g.se_a.sum() / N)
    out["mse_diff_ci95"] = [float(np.percentile(d_mse, 2.5)), float(np.percentile(d_mse, 97.5))]
    out["rmse_diff"] = float(np.sqrt(g.se_b.sum() / N) - np.sqrt(g.se_a.sum() / N))
    out["rmse_diff_ci95"] = [float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))]
    out["interval_excludes_zero_mae"] = bool(out["mae_diff_ci95"][0] > 0 or out["mae_diff_ci95"][1] < 0)
    out["interval_excludes_zero_rmse"] = bool(out["rmse_diff_ci95"][0] > 0 or out["rmse_diff_ci95"][1] < 0)
    return out
