# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Peak process memory of one system (run in a fresh subprocess by run_part3.py).

    python bench_worker.py {baseline|global|strict|relaxed}

Prints one JSON line. `rss_before_run_mb` is the resident set after the rating tables are loaded;
`peak_rss_during_run_mb` is the maximum of the current RSS sampled every 10 ms while the 60-user CF run executes, and
`run_increase_mb` their difference (memory added by the run). `process_high_water_mb` (getrusage) also contains the
loading phase and is reported only for completeness. This is MEASURED process memory,
not the matrix-storage ESTIMATE of memory_estimation.py. Predictions are checked against the saved test run.
"""
import gc
import json
import resource
import sys
import threading
import time

import numpy as np
import pandas as pd

import settings as s
import cluster_based_cf as cf
import system_runs as runs
from boundary_relaxation import external_choices, relaxed_predict
from evaluation import PAIR
from prediction import ranked_neighbors
from similarity import similarities
from utils.data_split import load_data_split


def rss_mb():
    """High-water mark of the whole process (includes the loading phase)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def current_rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize() / 2 ** 20


class Sampler(threading.Thread):
    """Samples the current resident set size every 10 ms while a run is in progress."""
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0.0, False

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, current_rss_mb())
            time.sleep(0.01)


def main(system):
    train, _, test = load_data_split()
    means = train.groupby("user_id").rating.mean()
    targets = pd.read_csv(s.SECTION2 / "outputs" / "target_users.csv").user_id.tolist()
    assignments = pd.read_csv(s.PART1 / "cluster_assignments.csv")
    cluster_of = pd.Series(assignments[f"cluster_K{s.K_CLUSTERS}"].to_numpy(), index=assignments.user_id)
    saved = pd.read_csv(s.PART2 / "final_predictions_test.csv")
    gc.collect()
    after_load = rss_mb()
    before = current_rss_mb()
    sampler = Sampler()
    sampler.start()
    ok = None
    if system == "global":
        pred, _, _ = cf.run(train, means, test, targets, s.BETA, s.NEIGHBOURS)
        ref = saved[saved.system == "global"]
    elif system == "strict":
        _, tables = cf.partition(train, assignments.user_id.to_numpy(), cluster_of.to_numpy(), targets)
        pred, _, _ = cf.run(train, means, test, targets, s.BETA, s.NEIGHBOURS, cluster_of, tables)
        ref = saved[saved.system == f"strict K={s.K_CLUSTERS}"]
    elif system == "relaxed":
        own, external = runs.partition(train, cluster_of, targets)
        parts = []
        ordered = test[test.user_id.isin(targets)].sort_values(PAIR).reset_index(drop=True)
        for user, req in ordered.groupby("user_id", sort=False):
            c, books, tm = cluster_of[user], req.book_id.to_numpy(), means[user]
            ranked_c = ranked_neighbors(similarities(user, own[c], means), s.METHOD, s.BETA)
            evidence_c = runs.evidence_for(own[c], user, books, means)
            sims_e = similarities(user, external[c], means)
            sims_e = sims_e[cluster_of.reindex(sims_e.neighbor_id).to_numpy() != c]
            ranked_e = ranked_neighbors(sims_e, s.METHOD, s.BETA)
            evidence_e = runs.evidence_for(external[c], user, books, means)
            evidence_e = evidence_e[cluster_of.reindex(evidence_e.user_id).to_numpy() != c]
            choices = external_choices(evidence_e, ranked_e)
            p, used, _ = relaxed_predict(user, books, ranked_c, evidence_c, ranked_e, choices, s.LIMIT_L, tm)
            parts.append(req.assign(prediction=p))
        pred = pd.concat(parts, ignore_index=True)
        ref = saved[saved.system == f"relaxed L={s.LIMIT_L}"]
    else:
        pred, ref = None, None
    if pred is not None:
        a, b = pred.sort_values(PAIR).reset_index(drop=True), ref.sort_values(PAIR).reset_index(drop=True)
        ok = bool(len(a) == len(b) and np.allclose(a.prediction, b.prediction, equal_nan=True))
    sampler.stop = True
    sampler.join()
    print(json.dumps({"system": system, "rss_before_run_mb": before, "peak_rss_during_run_mb": max(sampler.peak, before),
                      "run_increase_mb": max(sampler.peak, before) - before, "process_high_water_mb": rss_mb(),
                      "predictions_match_saved": ok}))


if __name__ == "__main__":
    main(sys.argv[1])
