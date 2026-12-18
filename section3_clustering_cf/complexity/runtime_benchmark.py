# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""Part 3, Tasks 5, 6 and 10: measured execution time of global, strict and boundary-relaxed CF.

Measurement procedure (identical for every system):
  * same machine, same process, same data objects, `time.perf_counter()` wall-clock;
  * the approved Part 2 `run_pass()` is reused unchanged: for each of the 60 target users it times
    (a) similarity computation, (b) preparation = neighbor ranking + evidence rows,
    (c) cross-cluster search (relaxed only), (d) prediction generation; the stage sums are per pass;
  * TEST split requests of the 60 targets (1,380 pairs), 5 repetitions, median (min and max reported);
  * data loading and offline preprocessing are measured separately and are NOT added to any online stage.
Every pass must reproduce the saved Part 2 test predictions (checked).
"""
import time

import numpy as np
import pandas as pd

import settings as s
import cluster_based_cf as cf
import system_runs as runs
from clustering import kmeans
from evaluation import PAIR
from feature_engineering import standardize, user_features
from utils.data_split import load_data_split

SYSTEMS = ["global", f"strict K={s.K_CLUSTERS}", f"relaxed L={s.LIMIT_L}"]


def stage_seconds(t):
    """Per-pass stage totals for the three systems (same stage definitions as Part 2 cost_rows)."""
    L = s.LIMIT_L
    cross = t["cross_cluster_similarity"] + t["cross_cluster_assembly"]
    rows = {
        SYSTEMS[0]: {"similarity": t["global_similarity"], "cross_cluster_search": 0.0,
                     "preparation": t["global_preparation"], "prediction": t["global_prediction"]},
        SYSTEMS[1]: {"similarity": t["strict_similarity"], "cross_cluster_search": 0.0,
                     "preparation": t["strict_preparation"], "prediction": t["strict_prediction"]},
        SYSTEMS[2]: {"similarity": t["strict_similarity"], "cross_cluster_search": cross,
                     "preparation": t["strict_preparation"], "prediction": t[f"relaxed_prediction_L{L}"]},
    }
    for r in rows.values():
        r["online_total"] = sum(r.values())
    return rows


def measure_loading(repeats=3):
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        train, _, _ = load_data_split()
        means = train.groupby("user_id").rating.mean()
        out.append(time.perf_counter() - start)
    return out


def measure_offline(train, targets, saved_labels, repeats=3):
    """Offline preprocessing stages, each repeated; K-means labels must reproduce the saved assignment."""
    stages = {"feature_extraction_and_standardization": [], "kmeans_training_K5": [],
              "cluster_assignment_table": [], "cluster_row_tables_strict": [], "cluster_and_external_row_tables_relaxed": []}
    labels_match = None
    users = None
    for _ in range(repeats):
        start = time.perf_counter()
        features = user_features(train)
        scaled, _ = standardize(features)
        stages["feature_extraction_and_standardization"].append(time.perf_counter() - start)
        x = scaled[[c for c in scaled.columns if c.startswith("z_")]].to_numpy()
        users = features.user_id.to_numpy()
        start = time.perf_counter()
        fit = kmeans(x, s.K_CLUSTERS)
        stages["kmeans_training_K5"].append(time.perf_counter() - start)
        start = time.perf_counter()
        cluster_of = pd.Series(fit["labels"], index=users)           # assignment of every user to a cluster
        stages["cluster_assignment_table"].append(time.perf_counter() - start)
        labels_match = bool((fit["labels"] == saved_labels.reindex(users).to_numpy()).all())
        start = time.perf_counter()
        cf.partition(train, users, fit["labels"], targets)
        stages["cluster_row_tables_strict"].append(time.perf_counter() - start)
        start = time.perf_counter()
        runs.partition(train, cluster_of, targets)
        stages["cluster_and_external_row_tables_relaxed"].append(time.perf_counter() - start)
    return stages, labels_match


def measure_online(train, means, requests, targets, cluster_of, own, external, saved_test, repeats):
    reps, preds_ok = [], True
    for r in range(repeats):
        frames, _, t, counts, _, _ = runs.run_pass(train, means, requests, targets, cluster_of, own, external, [s.LIMIT_L])
        reps.append({"stages": stage_seconds(t), "counts": counts})
        if r == 0:
            for name, key in zip(SYSTEMS, ["global", "strict", f"relaxed_L{s.LIMIT_L}"]):
                a = frames[key].sort_values(PAIR).reset_index(drop=True)
                b = saved_test[saved_test.system == name].sort_values(PAIR).reset_index(drop=True)
                preds_ok &= len(a) == len(b) and bool(np.allclose(a.prediction, b.prediction, equal_nan=True))
        print(f"  online pass {r + 1}/{repeats}: " + ", ".join(f"{n} {reps[-1]['stages'][n]['online_total']:.2f}s" for n in SYSTEMS), flush=True)
    return reps, preds_ok
