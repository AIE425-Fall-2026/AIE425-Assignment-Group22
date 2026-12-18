# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""AIE425 Section 2, Part 1: user-based collaborative filtering (run from the project root)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (subfolder imports)

import logging
import time

import numpy as np
import pandas as pd

import config as c
from discounting import discount
from evaluation import PAIR, common_metrics, metrics, select
from prediction import predict, ranked_neighbors
from similarity import similarities
from target_users import select_targets
from utils.data_preprocessing import save_json
from utils.data_split import load_data_split

LOG = logging.getLogger("section2")


def save(frame, name, folder=None):
    frame.to_csv((folder or c.OUT) / name, index=False, float_format="%.10g")


class Experiment:
    """Similarities and rating evidence for one fitting set and one set of requests."""

    def __init__(self, fit, requests, targets):
        self.means = fit.groupby("user_id").rating.mean()
        self.requests = requests[requests.user_id.isin(targets)].sort_values(PAIR).reset_index(drop=True)
        self.sims, self.evidence = {}, {}
        for u in targets:
            self.sims[u] = similarities(u, fit, self.means)
            books = self.requests.book_id[self.requests.user_id == u]
            ev = fit[fit.book_id.isin(books) & (fit.user_id != u)].copy()
            ev["deviation"] = ev.rating - self.means.reindex(ev.user_id).to_numpy()
            self.evidence[u] = ev
        self._ranked = {}

    def ranked(self, u, method, beta):
        key = (u, method, beta)
        if key not in self._ranked:
            self._ranked[key] = ranked_neighbors(self.sims[u], method, beta)
        return self._ranked[key]

    def run(self, method, beta, k, mode):
        parts = []
        for u, req in self.requests.groupby("user_id", sort=False):
            pred, n = predict(self.ranked(u, method, beta), self.evidence[u], req.book_id.to_numpy(),
                              method, k, mode, self.means[u])
            parts.append(req.assign(prediction=pred, contributors=n))
        return pd.concat(parts, ignore_index=True)


def compare(experiment, settings, labels):
    """Run several (method, beta, k, mode) settings; return metric table and predictions."""
    frames = {name: experiment.run(*s) for name, s in settings.items()}
    common = common_metrics(frames)
    rows = [{**dict(zip(labels, name if isinstance(name, tuple) else (name,))),
             **metrics(f), **common[name]} for name, f in frames.items()]
    return pd.DataFrame(rows, index=list(frames)), frames


def neighbor_analysis(ex, targets):
    """Top-10 lists, rank comparison, discounting replacements (training data)."""
    rankings, discounted, replaced, comparison, changes = [], [], [], [], []
    for u in targets:
        tops = {}
        for m in c.METHODS:
            ranked = ex.ranked(u, m, None)
            tops[m] = ranked.head(c.BASE_K)
            rankings.append(tops[m].assign(target_id=u, method=m, beta="none",
                                           rank=range(1, len(tops[m]) + 1)))
            for b in c.BETAS:
                new = ex.ranked(u, m, b).head(c.BASE_K)
                discounted.append(new.assign(target_id=u, method=m, beta=b, rank=range(1, len(new) + 1)))
                gone = len(set(tops[m].neighbor_id) - set(new.neighbor_id))
                replaced.append({"target_id": u, "method": m, "beta": b, "original_size": len(tops[m]),
                                 "replaced": gone, "percent_replaced": 100 * gone / max(len(tops[m]), 1)})
        union = sorted(set().union(*(set(t.neighbor_id) for t in tops.values())))
        row = ex.sims[u].set_index("neighbor_id").loc[union].reset_index().assign(target_id=u)
        for m in c.METHODS:
            position = {v: i for i, v in enumerate(ex.ranked(u, m, None).neighbor_id, 1)}
            row[f"rank_{m}"] = row.neighbor_id.map(position).astype("Int64")   # empty = not positive
        comparison.append(row)
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            x, y = list(tops[c.METHODS[a]].neighbor_id), list(tops[c.METHODS[b]].neighbor_id)
            shared = set(x) & set(y)
            changes.append({"target_id": u, "method_a": c.METHODS[a], "method_b": c.METHODS[b],
                            "shared_neighbors": len(shared), "replaced": c.BASE_K - len(shared),
                            "same_position": sum(p == q for p, q in zip(x, y)),
                            "first_neighbor_a": x[0] if x else None, "first_neighbor_b": y[0] if y else None})
    cols = ["target_id", "method", "beta", "rank", "neighbor_id", "n", "similarity", "weight"]
    original = pd.concat(rankings)[cols]
    new = pd.concat(discounted)[cols]
    save(original, "neighbor_rankings.csv")
    save(new, "discounted_neighbor_rankings.csv")
    save(pd.concat([original, new]).rename(columns={"similarity": "original_similarity",
                                                     "weight": "discounted_similarity"}),
         "discounting_results.csv")
    save(pd.DataFrame(replaced), "neighbor_replacement.csv")
    save(pd.concat(comparison), "similarity_comparison.csv")
    save(pd.DataFrame(changes), "ranking_reversal_cases.csv")
    return pd.DataFrame(replaced), pd.DataFrame(changes), pd.concat(comparison)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.time()
    for folder in (c.OUT, c.Q2, c.FIGURES, c.REPORT):
        folder.mkdir(parents=True, exist_ok=True)
    train, validation, test = load_data_split()            # hash-checked, never regenerated
    keys = [pd.MultiIndex.from_frame(f[PAIR]) for f in (train, validation, test)]
    assert not (keys[0].isin(keys[1]).any() or keys[0].isin(keys[2]).any() or keys[1].isin(keys[2]).any())
    del keys

    cohort, info = select_targets(train, test)
    save(cohort, "target_users.csv")
    targets = cohort.user_id.tolist()

    LOG.info("Similarities on TRAINING data")
    val = Experiment(train, validation, targets)
    replaced, changes, comparison = neighbor_analysis(val, targets)

    LOG.info("Validation: discounting")
    settings = {(mode, m, str(b)): (m, b, c.BASE_K, mode)
                for mode in c.MODES for m in c.METHODS for b in [None] + c.BETAS}
    beta_table, beta_frames = compare(val, settings, ["mode", "method", "beta"])
    save(beta_table, "beta_validation_results.csv")
    best_beta = {}
    for mode in c.MODES:
        for m in c.METHODS:
            frames = {str(b): beta_frames[(mode, m, str(b))] for b in c.BETAS}
            table = pd.DataFrame({b: {**metrics(f), **common_metrics(frames)[b]} for b, f in frames.items()}).T
            best_beta[mode, m] = int(select(table.astype(float)))

    LOG.info("Validation: neighborhood size")
    settings = {(mode, m, k): (m, best_beta[mode, m], k, mode)
                for mode in c.MODES for m in c.METHODS for k in c.KS}
    k_table, k_frames = compare(val, settings, ["mode", "method", "k"])
    k_table["beta"] = [best_beta[r.mode, r.method] for r in k_table.itertuples()]
    save(k_table, "neighborhood_size_validation.csv")
    best_k = {}
    for mode in c.MODES:
        for m in c.METHODS:
            frames = {k: k_frames[(mode, m, k)] for k in c.KS}
            common = common_metrics(frames)
            table = pd.DataFrame({k: {**metrics(f), **common[k]} for k, f in frames.items()}).T
            best_k[mode, m] = int(select(table.astype(float)))
    best_method = {}
    for mode in c.MODES:
        frames = {m: k_frames[(mode, m, best_k[mode, m])] for m in c.METHODS}
        common = common_metrics(frames)
        table = pd.DataFrame({m: {**metrics(f), **common[m]} for m, f in frames.items()}).T
        best_method[mode] = select(table.apply(pd.to_numeric))

    # User-level errors on the pairs every k could predict.
    rows = []
    for mode in c.MODES:
        for m in c.METHODS:
            frames = {k: k_frames[(mode, m, k)] for k in c.KS}
            mask = np.logical_and.reduce([f.prediction.notna().to_numpy() for f in frames.values()])
            for k, f in frames.items():
                part = f[mask].assign(abs_error=lambda d: (d.rating - d.prediction).abs())
                g = part.groupby("user_id").agg(pairs=("abs_error", "size"), mae=("abs_error", "mean"),
                                                mean_contributors=("contributors", "mean"))
                rows.append(g.reset_index().assign(mode=mode, method=m, k=k))
    user_errors = pd.concat(rows).merge(cohort[["user_id", "activity_group"]], on="user_id")
    save(user_errors, "user_level_errors.csv")

    evidence = []
    for (mode, m, k), f in k_frames.items():
        previous = k_frames.get((mode, m, k // 2))
        evidence.append({"mode": mode, "method": m, "k": k, "mean_contributors": f.contributors.mean(),
                         "percent_requests_with_evidence": 100 * (f.contributors > 0).mean(),
                         "percent_no_gain_from_half_k": np.nan if previous is None
                         else 100 * (f.contributors == previous.contributors).mean()})
    save(pd.DataFrame(evidence), "evidence_by_k.csv")

    # Selections are frozen here, before any test prediction is made.
    selection = [{"mode": mode, "method": m, "best_beta": best_beta[mode, m], "best_k": best_k[mode, m],
                  "best_method_in_mode": best_method[mode] == m} for mode in c.MODES for m in c.METHODS]
    save(pd.DataFrame(selection), "validation_selection.csv")

    LOG.info("Refit on train+validation, final TEST evaluation")
    fit = pd.concat([train, validation], ignore_index=True)
    final = Experiment(fit, test, targets)
    settings = {}
    for mode in c.MODES:
        for m in c.METHODS:
            b, k = best_beta[mode, m], best_k[mode, m]
            settings[mode, m, "baseline"] = (m, None, c.BASE_K, mode)
            settings[mode, m, "selected_beta_k10"] = (m, b, c.BASE_K, mode)
            settings[mode, m, "selected_beta_and_k"] = (m, b, k, mode)
    test_table, test_frames = compare(final, settings, ["mode", "method", "configuration"])
    test_table["beta"] = [None if s[1] is None else s[1] for s in settings.values()]
    test_table["k"] = [s[2] for s in settings.values()]
    # Common pairs across the three methods, separately per mode and configuration.
    for mode in c.MODES:
        for conf in ["baseline", "selected_beta_k10", "selected_beta_and_k"]:
            common = common_metrics({m: test_frames[mode, m, conf] for m in c.METHODS})
            for m in c.METHODS:
                for key, value in common[m].items():
                    test_table.loc[[(mode, m, conf)], key] = value
    save(test_table[test_table.configuration == "baseline"], "baseline_metrics.csv")
    save(test_table[test_table.configuration != "selected_beta_and_k"], "beta_test_results.csv")
    save(test_table[test_table.configuration != "selected_beta_k10"], "neighborhood_size_test.csv")
    save(pd.concat([f.assign(mode=key[0], method=key[1], configuration=key[2])
                    for key, f in test_frames.items()]), "prediction_results.csv")
    reference = final.requests.assign(prediction=final.requests.user_id.map(final.means))
    save(pd.DataFrame([{"predictor": "target user's mean rating", **metrics(reference)}]),
         "reference_user_mean_test.csv")

    overlap = pd.concat([val.sims[u].n for u in targets])
    save_json({**info, "targets": len(targets), "train": len(train), "validation": len(validation),
               "test": len(test), "validation_requests": len(val.requests), "test_requests": len(final.requests),
               "candidate_pairs": len(overlap),
               "overlap_percent_at_least": {str(t): 100 * float((overlap >= t).mean()) for t in [2] + c.BETAS},
               "overlap_median": float(overlap.median()), "overlap_max": int(overlap.max())},
              c.OUT / "experiment_info.json")

    from report_writer import build_outputs
    build_outputs(val, beta_frames, k_frames, targets, best_beta, best_k)
    LOG.info("Finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
