# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""Section 3, Part 1. Run from the project root:

    python section3_clustering_cf/kmeans/run_part1.py
"""
import platform
import time

import numpy as np
import pandas as pd

import settings as s                                  # sets up import paths
import cluster_based_cf as cf
import clustering_evaluation as ev
from clustering import kmeans
from evaluation import PAIR, common_metrics, metrics
from feature_engineering import standardize, user_features
from utils.data_preprocessing import save_json
from utils.data_split import load_data_split


def save(frame, name):
    frame.to_csv(s.OUT / name, index=False, float_format="%.10g")


def compare(clustered, baseline, split, k):
    """Full-subset metrics of each method and metrics on pairs both predicted."""
    frames = {"global": baseline, "clustered": clustered}
    common = common_metrics(frames)
    return [{"split": split, "K": k, "method": name, **metrics(f), **common[name]} for name, f in frames.items()]


def main():
    s.FIGURES.mkdir(parents=True, exist_ok=True)
    timings = []
    start = time.perf_counter()
    train, validation, test = load_data_split()                     # saved split, never regenerated
    load_seconds = time.perf_counter() - start

    # ---- features (training only) ----
    start = time.perf_counter()
    features = user_features(train)
    scaled, params = standardize(features)
    timings.append({"stage": "feature construction and scaling", "K": "", "seconds": time.perf_counter() - start})
    save(features, "user_features.csv")
    save(scaled, "user_features_standardized.csv")
    save_json(params, s.OUT / "scaler_parameters.json")
    x = scaled[[c for c in scaled.columns if c.startswith("z_")]].to_numpy()
    users = features.user_id.to_numpy()

    # ---- K-means and clustering metrics ----
    assignments = pd.DataFrame({"user_id": users})
    rows, sizes, profiles, fits = [], [], [], {}
    for k in s.K_VALUES:
        start = time.perf_counter()
        fit = kmeans(x, k)
        seconds = time.perf_counter() - start
        timings.append({"stage": "k-means fitting (all restarts)", "K": k, "seconds": seconds})
        fits[k] = fit
        labels = fit["labels"]
        assignments[f"cluster_K{k}"] = labels
        scores = [ev.silhouette(x, labels, [s.SEED, i]) for i in range(s.SILHOUETTE_REPEATS)]
        counts = np.bincount(labels, minlength=k)
        rows.append({"K": k, "wcss": fit["wcss"], "silhouette_sampled": scores[0],
                     "silhouette_min_over_samples": min(scores), "silhouette_max_over_samples": max(scores),
                     "sample_size": s.SILHOUETTE_SAMPLE, "empty_clusters": int((counts == 0).sum()),
                     "smallest_cluster": int(counts.min()), "largest_cluster": int(counts.max()),
                     "iterations_best_run": fit["iterations"], "converged": fit["converged"],
                     "runs_converged": fit["runs_converged"], "wcss_worst_init": fit["wcss_worst_init"]})
        sizes += [{"K": k, "cluster": c, "users": int(n)} for c, n in enumerate(counts)]
        g = features.assign(cluster=labels).groupby("cluster")
        profile = g.agg(users=("user_id", "size"), mean_rating=("mean_rating", "mean"),
                        mean_training_ratings=("n_ratings", "mean"), mean_log_activity=("log_activity", "mean"),
                        mean_rating_std=("rating_std", "mean")).reset_index()
        profiles.append(profile.assign(K=k))
        print(f"K={k}: WCSS {fit['wcss']:.0f}, silhouette {scores[0]:.4f}, {seconds:.1f}s", flush=True)
    assert len(assignments) == train.user_id.nunique()
    save(assignments, "cluster_assignments.csv")
    table = pd.DataFrame(rows)
    elbow, distance = ev.elbow_k(s.K_VALUES, table.wcss.tolist())
    table["elbow_distance"] = distance
    save(table, "clustering_metrics.csv")
    save(pd.DataFrame(sizes), "cluster_sizes.csv")
    save(pd.concat(profiles)[["K", "cluster", "users", "mean_rating", "mean_training_ratings",
                              "mean_log_activity", "mean_rating_std"]], "cluster_characteristics.csv")
    best_silhouette = int(table.K[table.silhouette_sampled.idxmax()])
    marks = [(elbow, "Elbow", "tab:red"), (best_silhouette, "Highest silhouette", "tab:green")]
    ev.curve(s.K_VALUES, table.wcss, "WCSS", "Elbow curve: within-cluster sum of squares", "elbow_curve.png", marks[:1])
    ev.curve(s.K_VALUES, table.silhouette_sampled, "Silhouette (10,000-user sample)",
             "Silhouette score versus K", "silhouette_curve.png", marks[1:])

    # ---- CF: same parameters as the Section 2 global mean-centered cosine baseline ----
    sel = pd.read_csv(s.SECTION2 / "outputs" / "validation_selection.csv")
    row = sel[(sel["mode"] == s.MODE) & (sel.method == s.METHOD)].iloc[0]
    beta, neighbours = int(row.best_beta), int(row.best_k)
    targets = pd.read_csv(s.SECTION2 / "outputs" / "target_users.csv").user_id.tolist()
    means = train.groupby("user_id").rating.mean()

    def clustered_run(k, requests, keep=False):
        start = time.perf_counter()
        cluster_of, tables = cf.partition(train, users, fits[k]["labels"], targets)
        partition_seconds = time.perf_counter() - start
        out, timing, sims = cf.run(train, means, requests, targets, beta, neighbours, cluster_of, tables, keep)
        return out, {**timing, "partition_seconds": partition_seconds}, sims, cluster_of

    print("validation: global and every K")
    base_val, base_time, _ = cf.run(train, means, validation, targets, beta, neighbours)
    results, val_preds = [], [base_val.assign(K="global")]
    for k in s.K_VALUES:
        pred, timing, _, _ = clustered_run(k, validation)
        results += compare(pred, base_val, "validation", k)
        val_preds.append(pred.assign(K=k))
        print(f"  K={k} done ({timing['similarity_seconds']:.1f}s similarity)", flush=True)
    val_table = pd.DataFrame(results)
    val_cluster = val_table[val_table.method == "clustered"].set_index("K")
    save(pd.concat(val_preds), "validation_predictions.csv")

    # Selection rule fixed in advance (validation only, no test information).
    if elbow == best_silhouette:
        chosen = elbow
        rule = "elbow and silhouette agree"
    else:
        candidates = val_cluster.loc[[elbow, best_silhouette]]
        ok = candidates[candidates.coverage_percent >= 0.95 * candidates.coverage_percent.max()]
        chosen = int(ok.rmse.idxmin())
        rule = "criteria disagree: lower validation RMSE of the two candidates, coverage within 95%"
    print("elbow", elbow, "silhouette", best_silhouette, "selected", chosen)

    # ---- test: global versus the selected K only ----
    runs = {"global": [], "clustered": []}
    for repeat in range(s.TIMING_REPEATS):
        base_test, t, base_sims = cf.run(train, means, test, targets, beta, neighbours, keep_sims=repeat == 0)
        runs["global"].append(t)
        if repeat == 0:
            first_base, global_sims = base_test, base_sims
        pred, t, sims, cluster_of = clustered_run(chosen, test, keep=repeat == 0)
        runs["clustered"].append(t)
        if repeat == 0:
            first_pred = pred
    results += compare(first_pred, first_base, "test", chosen)
    save(pd.DataFrame(results), "recommendation_comparison.csv")
    save(pd.concat([first_base.assign(method="global"), first_pred.assign(method="clustered", K=chosen)]),
         "test_predictions.csv")

    for name, list_ in runs.items():
        for stage in ["similarity_seconds", "prediction_seconds"]:
            values = [t[stage] for t in list_]
            timings.append({"stage": f"{name} {stage[:-8]} (test, {len(targets)} users, median of {s.TIMING_REPEATS})",
                            "K": "" if name == "global" else chosen, "seconds": float(np.median(values)),
                            "min_seconds": min(values), "max_seconds": max(values)})
    timings.append({"stage": "split rows into cluster tables", "K": chosen,
                    "seconds": float(np.median([t["partition_seconds"] for t in runs["clustered"]]))})
    save(pd.DataFrame(timings), "runtime_measurements.csv")

    # ---- evidence for Q3.2 / Q3.3: Pearson inside and outside the target's cluster ----
    pairs = []
    for user, sims in global_sims.items():
        f = sims[(sims.n >= 5) & sims.pearson.notna()]
        same = cluster_of.reindex(f.neighbor_id).to_numpy() == cluster_of[user]
        pairs.append(f.assign(target_id=user, same_cluster=same)[["target_id", "neighbor_id", "n", "pearson",
                                                                   "mean_centered_cosine", "same_cluster"]])
    pairs = pd.concat(pairs)
    summary = pairs.groupby("same_cluster").pearson.agg(pairs="size", mean="mean", median="median",
                                                        percent_negative=lambda v: 100 * (v < 0).mean(),
                                                        percent_above_0_5=lambda v: 100 * (v > 0.5).mean())
    save(summary.reset_index(), "pearson_within_vs_outside_cluster.csv")
    worst = pairs[pairs.same_cluster & (pairs.n >= 10)].sort_values(["pearson", "neighbor_id"]).iloc[0]
    a = train[train.user_id == int(worst.target_id)].set_index("book_id").rating
    b = train[train.user_id == int(worst.neighbor_id)].set_index("book_id").rating
    example = pd.concat([a.rename("target_rating"), b.rename("neighbor_rating")], axis=1, join="inner").reset_index()
    save(example.assign(target_id=int(worst.target_id), neighbor_id=int(worst.neighbor_id),
                        pearson=worst.pearson), "negative_pearson_example.csv")

    save_json({"selected_K": chosen, "elbow_K": elbow, "best_silhouette_K": best_silhouette,
               "selection_rule": rule, "beta": beta, "k_neighbours": neighbours, "similarity": s.METHOD,
               "neighbourhood": s.MODE, "seed": s.SEED, "n_init": s.N_INIT, "max_iter": s.MAX_ITER,
               "tolerance": s.TOLERANCE, "init": "k-means++", "silhouette_sample": s.SILHOUETTE_SAMPLE,
               "eligible_users": len(users), "users_with_zero_std": int((features.rating_std == 0).sum()),
               "min_training_ratings": int(features.n_ratings.min()), "target_users": len(targets),
               "candidates_per_user_global": runs["global"][0]["mean_candidates_per_user"],
               "candidates_per_user_clustered": runs["clustered"][0]["mean_candidates_per_user"],
               "data_loading_seconds": load_seconds,
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "system": platform.platform(),
                               "processor": platform.processor(), "logical_cpus": __import__("os").cpu_count()}},
              s.OUT / "selected_configuration.json")
    import report_part1
    report_part1.main()
    print("done")


if __name__ == "__main__":
    main()
