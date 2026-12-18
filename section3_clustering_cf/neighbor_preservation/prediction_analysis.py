# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Tasks 5-7: the five lowest-NP users and the NP@10 versus error relationship."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import settings as s

from cost_evaluation import user_errors
from evaluation import PAIR


def lowest_five(np_table):
    """Five lowest NP@10; ties are broken by the smaller user id (stated in the report)."""
    return np_table.sort_values(["np_at_10", "user_id"]).head(5).reset_index(drop=True)


def five_users_tables(five, top10, validation_predictions):
    neighbors = top10.groupby("target_user_id").agg(
        global_top10=("neighbor_user_id", lambda v: ";".join(map(str, v))),
        neighbor_clusters=("neighbor_cluster", lambda v: ";".join(map(str, v))))
    users = five.merge(neighbors, left_on="user_id", right_index=True)
    g, c = validation_predictions["global"], validation_predictions["strict"]
    pairs = g.rename(columns={"prediction": "global_prediction", "contributors": "global_neighbors"}).merge(
        c[PAIR + ["prediction", "contributors"]].rename(columns={"prediction": "strict_prediction", "contributors": "strict_neighbors"}), on=PAIR)
    pairs = pairs[pairs.user_id.isin(five.user_id)].copy()
    pairs["global_abs_error"] = (pairs.rating - pairs.global_prediction).abs()
    pairs["strict_abs_error"] = (pairs.rating - pairs.strict_prediction).abs()
    pairs["global_unavailable"] = pairs.global_prediction.isna()
    pairs["strict_unavailable"] = pairs.strict_prediction.isna()
    both = pairs.dropna(subset=["global_prediction", "strict_prediction"])
    summary = []
    for user in five.user_id:
        p, b = pairs[pairs.user_id == user], both[both.user_id == user]
        summary.append({"user_id": user, "validation_pairs": len(p),
                        "global_predicted": int(p.global_prediction.notna().sum()), "strict_predicted": int(p.strict_prediction.notna().sum()),
                        "pairs_both_predicted": len(b), "global_mae_both": b.global_abs_error.mean(), "strict_mae_both": b.strict_abs_error.mean(),
                        "global_mae_all_predicted": p.global_abs_error.mean(), "strict_mae_all_predicted": p.strict_abs_error.mean()})
    return users, pairs, pd.DataFrame(summary)


def relationship(np_table, validation_predictions):
    """Per-user table and correlations between NP@10 and validation error."""
    g, c = validation_predictions["global"], validation_predictions["strict"]
    eg, ec = user_errors(g), user_errors(c)
    both = g.merge(c[PAIR + ["prediction"]], on=PAIR, suffixes=("_g", "_c")).dropna(subset=["prediction_g", "prediction_c"])
    diff = both.assign(g=(both.rating - both.prediction_g).abs(), c=(both.rating - both.prediction_c).abs()).groupby("user_id").agg(
        common_pairs=("g", "size"), global_mae_common=("g", "mean"), strict_mae_common=("c", "mean")).reset_index()
    diff["strict_minus_global_mae"] = diff.strict_mae_common - diff.global_mae_common
    requested = g.groupby("user_id").size().rename("validation_pairs")
    table = np_table[["user_id", "cluster", "np_at_10"]].merge(requested, on="user_id", how="left")
    table = table.merge(eg.rename(columns={"predicted_pairs": "global_predicted", "mae": "global_mae", "rmse": "global_rmse"}), on="user_id", how="left")
    table = table.merge(ec.rename(columns={"predicted_pairs": "strict_predicted", "mae": "strict_mae", "rmse": "strict_rmse"}), on="user_id", how="left")
    table = table.merge(diff, on="user_id", how="left")
    table["strict_coverage_percent"] = 100 * table.strict_predicted.fillna(0) / table.validation_pairs

    rows = []
    for name, column in [("strict MAE", "strict_mae"), ("global MAE", "global_mae"), ("strict minus global MAE (common pairs)", "strict_minus_global_mae"),
                         ("strict coverage %", "strict_coverage_percent")]:
        ok = table.dropna(subset=["np_at_10", column])
        constant = ok.np_at_10.nunique() < 2 or ok[column].nunique() < 2
        pear = (np.nan, np.nan) if constant else stats.pearsonr(ok.np_at_10, ok[column])
        spear = (np.nan, np.nan) if constant else stats.spearmanr(ok.np_at_10, ok[column])
        rows.append({"outcome": name, "users": len(ok), "pearson_r": pear[0], "pearson_p": pear[1],
                     "spearman_rho": spear[0], "spearman_p": spear[1]})
    return table, pd.DataFrame(rows)


def plot_np_vs_error(table):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    jitter = np.random.default_rng(s.SEED).uniform(-0.012, 0.012, len(table))      # only to separate overlapping points
    ax.scatter(table.np_at_10 + jitter, table.strict_mae, label="strict cluster CF", alpha=0.8)
    ax.scatter(table.np_at_10 + jitter, table.global_mae, label="global CF", alpha=0.8, marker="s", facecolors="none", edgecolors="tab:orange")
    for column, colour in [("strict_mae", "tab:blue"), ("global_mae", "tab:orange")]:
        ok = table.dropna(subset=[column])
        slope, intercept = np.polyfit(ok.np_at_10, ok[column], 1)
        xs = np.array([0, ok.np_at_10.max()])
        ax.plot(xs, intercept + slope * xs, color=colour, lw=1)
    ax.set(title="NP@10 versus validation prediction error (60 target users)", xlabel="NP@10 (small horizontal jitter added)",
           ylabel="Mean absolute error per user (stars)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(s.FIGURES / "np_vs_error.png", dpi=300)
    plt.close(fig)
