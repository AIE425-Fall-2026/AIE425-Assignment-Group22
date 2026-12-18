# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""Accuracy, coverage and cost tables for the compared systems."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import settings as s

from evaluation import PAIR, common_metrics, metrics


def accuracy_table(frames, split):
    """Full-subset metrics and metrics on the pairs every system predicted."""
    common = common_metrics(frames)
    return pd.DataFrame([{"split": split, "system": name, **metrics(f), **common[name]} for name, f in frames.items()])


def paired_two(a, b):
    """Metrics of two systems on exactly the pairs both predicted."""
    return common_metrics({"a": a, "b": b})


def user_errors(frame):
    """Per-user error summary over the validation pairs a system predicted."""
    ok = frame.dropna(subset=["prediction"])
    err = (ok.rating - ok.prediction).abs()
    return ok.assign(abs_error=err).groupby("user_id").agg(
        predicted_pairs=("abs_error", "size"), mae=("abs_error", "mean"),
        rmse=("abs_error", lambda e: float(np.sqrt((e ** 2).mean())))).reset_index()


def plot_tradeoff(grid):
    """Validation common-pair RMSE and total online time against L, with global and strict references."""
    relaxed = grid[grid.system.str.startswith("relaxed")].sort_values("limit_L")
    ref = grid.set_index("system")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, column, ylabel, title in [(axes[0], "common_rmse", "RMSE on common validation pairs", "Accuracy"),
                                      (axes[1], "online_total_seconds", "Online time for 60 users (s)", "Measured online cost")]:
        ax.plot(relaxed.limit_L, relaxed[column], marker="o", label="boundary-relaxed (L external neighbors)")
        ax.axhline(ref.loc["global", column], color="tab:red", ls="--", label="global CF")
        ax.axhline(ref.loc["strict K=5", column], color="tab:green", ls=":", label="strict K=5")
        ax.set(title=title, xlabel="Maximum external neighbors L", ylabel=ylabel, xticks=list(relaxed.limit_L))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Boundary relaxation on validation data (beta = 40, k = 40)")
    fig.tight_layout()
    fig.savefig(s.FIGURES / "boundary_relaxation_tradeoff.png", dpi=300)
    plt.close(fig)
