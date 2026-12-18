# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""X_u = [mean rating, log(1 + n_u), rating SD] from TRAINING ratings only, then Z-scores."""
import numpy as np
import pandas as pd

import settings as s


def user_features(train):
    """One row per user with a training rating. SD uses divisor n (0 for a single rating)."""
    g = train.groupby("user_id").rating
    out = pd.DataFrame({"n_ratings": g.size(), "mean_rating": g.mean(), "rating_std": g.std(ddof=0)})
    out["log_activity"] = np.log1p(out.n_ratings)
    return out.reset_index()[["user_id", "n_ratings"] + s.FEATURES]


def standardize(features):
    """z = (x - mu) / sigma with population mu and sigma; a constant feature becomes 0."""
    x = features[s.FEATURES].to_numpy(float)
    mu, sigma = x.mean(axis=0), x.std(axis=0)
    safe = np.where(sigma > 0, sigma, 1.0)
    z = np.where(sigma > 0, (x - mu) / safe, 0.0)
    scaled = pd.DataFrame(z, columns=["z_" + f for f in s.FEATURES])
    scaled.insert(0, "user_id", features.user_id.to_numpy())
    params = {f: {"mean": mu[i], "std": sigma[i]} for i, f in enumerate(s.FEATURES)}
    return scaled, params
