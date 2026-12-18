# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""Silhouette (on a seeded sample), elbow rule and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import settings as s


def silhouette(x, labels, seed, size=None, chunk=1000):
    """Mean silhouette of a random sample; distances are taken within the sample."""
    size = min(size or s.SILHOUETTE_SAMPLE, len(x))
    idx = np.random.default_rng(seed).choice(len(x), size, replace=False)
    p, lab = x[idx], labels[idx]
    _, lab = np.unique(lab, return_inverse=True)
    counts = np.bincount(lab)
    onehot = np.eye(len(counts))[lab]
    scores = np.zeros(size)
    for start in range(0, size, chunk):
        q = p[start:start + chunk]
        d = np.sqrt(np.maximum((q * q).sum(1)[:, None] - 2 * q @ p.T + (p * p).sum(1)[None, :], 0))
        sums = d @ onehot                               # total distance to each cluster
        own = lab[start:start + chunk]
        rows = np.arange(len(q))
        a = sums[rows, own] / np.maximum(counts[own] - 1, 1)
        means = sums / counts
        means[rows, own] = np.inf
        b = means.min(1)
        value = (b - a) / np.maximum(a, b)
        scores[start:start + chunk] = np.where(counts[own] > 1, value, 0.0)
    return float(scores.mean())


def elbow_k(k_values, wcss):
    """K whose (K, WCSS) point is farthest from the straight line joining the end points."""
    x = (np.array(k_values, float) - k_values[0]) / (k_values[-1] - k_values[0])
    y = (np.array(wcss) - wcss[-1]) / (wcss[0] - wcss[-1])
    distance = (1 - x - y) / np.sqrt(2)
    return int(k_values[int(distance.argmax())]), distance


def curve(k_values, values, ylabel, title, name, marks):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(k_values, values, marker="o", label=ylabel)
    for k, text, colour in marks:
        ax.axvline(k, ls="--", color=colour, lw=1, label=f"{text}: K={k}")
    ax.set(title=title, xlabel="Number of clusters K", ylabel=ylabel, xticks=k_values)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(s.FIGURES / name, dpi=300)
    plt.close(fig)
