# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""K-means (k-means++ seeding, Lloyd iterations) written from its definition."""
import numpy as np

import settings as s


def squared_distances(x, centres):
    d = (x * x).sum(1)[:, None] - 2 * x @ centres.T + (centres * centres).sum(1)[None, :]
    return np.maximum(d, 0.0)


def seed_centres(x, k, rng):
    """k-means++: each new centre is drawn with probability proportional to squared distance."""
    centres = [x[rng.integers(len(x))]]
    nearest = squared_distances(x, np.array(centres))[:, 0]
    for _ in range(1, k):
        chosen = rng.choice(len(x), p=nearest / nearest.sum())
        centres.append(x[chosen])
        nearest = np.minimum(nearest, squared_distances(x, x[chosen][None, :])[:, 0])
    return np.array(centres)


def lloyd(x, centres):
    k = len(centres)
    for iteration in range(1, s.MAX_ITER + 1):
        d = squared_distances(x, centres)
        labels = d.argmin(1)
        counts = np.bincount(labels, minlength=k)
        new = np.column_stack([np.bincount(labels, weights=x[:, j], minlength=k) for j in range(x.shape[1])])
        new = new / np.maximum(counts, 1)[:, None]
        if (counts == 0).any():                       # re-seed empty clusters at the worst-fitted points
            worst = np.argsort(d[np.arange(len(x)), labels])[::-1]
            new[counts == 0] = x[worst[: (counts == 0).sum()]]
        shift = np.sqrt(((new - centres) ** 2).sum(1)).max()
        centres = new
        if shift <= s.TOLERANCE:
            break
    d = squared_distances(x, centres)
    labels = d.argmin(1)
    return labels, centres, float(d[np.arange(len(x)), labels].sum()), iteration, shift <= s.TOLERANCE


def kmeans(x, k):
    """Best of N_INIT runs by WCSS. Deterministic for a given seed and K."""
    rng = np.random.default_rng([s.SEED, k])
    runs = [lloyd(x, seed_centres(x, k, rng)) for _ in range(s.N_INIT)]
    labels, centres, wcss, iterations, converged = min(runs, key=lambda r: r[2])
    all_wcss = [r[2] for r in runs]
    return {"labels": labels, "centres": centres, "wcss": wcss, "iterations": iterations,
            "converged": bool(converged), "wcss_worst_init": max(all_wcss),
            "runs_converged": int(sum(r[4] for r in runs))}
