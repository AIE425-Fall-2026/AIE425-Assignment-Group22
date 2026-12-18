# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Group 22 (Shared Work)
# Contributor: Hazem Mohamed Aboelrous - 223105573
# Contributor: Ahmed Nabil Hasan - 223103503
# Contributor: Hussien Naser Mahdy - 223103491
"""Section 2, Part 2: item-based CF with adjusted cosine and significance weighting.

Run from the project root:  python section2_neighborhood_cf/part2_item_based_cf.py
PRIMARY (assignment) method: "fixed_list" - only the target item's global top-10 similar items
may contribute; only beta is selected (validation). "rated_topk" is an exploratory alternative.
Similarities and means use TRAINING ratings only. Part 1 files are read, never written.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (subfolder imports)

import time

import numpy as np
import pandas as pd

import config as c                                   # Part 1 settings (adds project root to path)
from discounting import discount
from evaluation import common_metrics, metrics
from item_discounting import ranked_similar_items
from item_prediction import MODES, lookup, neighbours, predict_item
from item_similarity import MIN_COMMON, Ratings, item_similarities
from prediction import predict, ranked_neighbors
from similarity import similarities
from utils.data_preprocessing import save_json
from utils.data_split import load_data_split

OUT, FIG = c.OUT, c.FIGURES
ITEMS_PER_GROUP = 10
MIN_EVAL = 5                  # minimum validation and test ratings for a target item
PAIRED_PER_ITEM = 50          # pairs per item for the user-based comparison (user similarity is costly)
BETAS = [None] + c.BETAS
BASE_K = 10
PRIMARY = "fixed_list"        # required top-10 method; k is never tuned for it
GROUPS = ["frequent", "infrequent"]


def label(beta):
    return "none" if beta is None else str(beta)


def save(frame, name):
    frame.to_csv(OUT / name, index=False, float_format="%.10g")


def select_items(train, validation, test):
    """Seeded random items from the top 10% and bottom 25% of TRAINING popularity."""
    counts = train.groupby("book_id").size()
    n_val = validation.groupby("book_id").size().reindex(counts.index, fill_value=0)
    n_test = test.groupby("book_id").size().reindex(counts.index, fill_value=0)
    eligible = (n_val >= MIN_EVAL) & (n_test >= MIN_EVAL)       # counts only, no ratings or errors
    high, low = counts.quantile(0.90), counts.quantile(0.25)
    rng = np.random.default_rng(c.SEED)
    frames = []
    for group, pool in [("frequent", counts >= high), ("infrequent", counts <= low)]:
        ids = np.sort(counts.index[pool & eligible].to_numpy())
        chosen = np.sort(rng.choice(ids, ITEMS_PER_GROUP, replace=False))
        frames.append(pd.DataFrame({"book_id": chosen, "popularity_group": group,
                                    "train_ratings": counts[chosen].to_numpy(),
                                    "validation_ratings": n_val[chosen].to_numpy(),
                                    "test_ratings": n_test[chosen].to_numpy(),
                                    "eligible_pool_size": len(ids)}))
    thresholds = {"frequent_min_train_ratings": float(high), "infrequent_max_train_ratings": float(low)}
    return pd.concat(frames, ignore_index=True), thresholds


def requests_for(frame, items):
    out = frame[frame.book_id.isin(items.book_id)].merge(items[["book_id", "popularity_group"]], on="book_id")
    return out.sort_values(["book_id", "user_id"]).reset_index(drop=True)


def run_item(data, requests, ranked, beta, k, mode):
    out = requests.copy()
    out["prediction"] = np.nan
    out["contributors"] = 0
    for item, group in out.groupby("book_id"):
        pred, used = predict_item(data, group.user_id.to_numpy(), ranked[(item, beta)], k, mode)
        out.loc[group.index, "prediction"] = pred
        out.loc[group.index, "contributors"] = used
    return out


def evaluate(frames, **extra):
    """One row per candidate and group; common = pairs predicted by every candidate."""
    rows = []
    for group in GROUPS + ["all"]:
        parts = {key: f if group == "all" else f[f.popularity_group == group] for key, f in frames.items()}
        common = common_metrics(parts)
        rows += [{**extra, "candidate": key, "group": group, **metrics(f), **common[key]}
                 for key, f in parts.items()]
    return rows


def choose(rows):
    """Group-balanced rule: coverage >= 95% of the best, then lowest common-pair RMSE.

    Both numbers are averaged over the two popularity groups, so that the many ratings of
    frequent items do not decide alone.
    """
    t = pd.DataFrame(rows)
    t = t[t.group != "all"].groupby("candidate", sort=False)[["coverage_percent", "common_rmse", "rmse"]].mean()
    ok = t[t.coverage_percent >= c.COVERAGE_TOLERANCE * t.coverage_percent.max()]
    return ok.sort_values(["common_rmse", "rmse"]).index[0]


def user_based(data, fit, pairs, beta, k):
    """Frozen Part 1 method (Pearson), reusing Part 1 code on training data, for given pairs."""
    means = fit.groupby("user_id").rating.mean()
    evidence = fit[fit.book_id.isin(pairs.book_id.unique())].copy()
    evidence["deviation"] = evidence.rating - evidence.user_id.map(means)
    out = pairs.copy()
    for mode in ["item_specific", "user_list"]:
        out[f"user_{mode}"] = np.nan
        out[f"n_{mode}"] = 0
    details, started = {}, time.perf_counter()
    for number, (user, group) in enumerate(out.groupby("user_id"), 1):
        sims = similarities(user, fit, means)
        ranked = ranked_neighbors(sims, "pearson", beta)
        for mode in ["item_specific", "user_list"]:
            local = evidence[evidence.book_id.isin(group.book_id)]
            pred, used = predict(ranked, local, group.book_id.to_numpy(), "pearson", k, mode, means[user])
            out.loc[group.index, f"user_{mode}"] = pred
            out.loc[group.index, f"n_{mode}"] = used
        details[user] = ranked[["neighbor_id", "n", "pearson", "weight"]]
        if number % 200 == 0:
            print(f"  user-based: {number} users, {time.perf_counter() - started:.0f}s", flush=True)
    return out, details, (time.perf_counter() - started) / out.user_id.nunique()


def paired_rows(frame, split, item_column, item_name):
    """One item method against per-book user CF; 'common' keeps pairs BOTH of these two predicted."""
    rows = []
    methods = {"user-based (per book)": "user_item_specific", item_name: item_column}
    for group in GROUPS + ["all"]:
        f = frame if group == "all" else frame[frame.popularity_group == group]
        parts = {name: f.assign(prediction=f[col]) for name, col in methods.items()}
        common = common_metrics(parts)
        for name, part in parts.items():
            rows.append({"split": split, "group": group, "method": name, **metrics(part), **common[name]})
        part = f.assign(prediction=f.user_user_list)
        rows.append({"split": split, "group": group, "method": "user-based (fixed list, reference)", **metrics(part)})
    return rows


def main():
    c.OUT.mkdir(exist_ok=True)
    train, validation, test = load_data_split()                    # hash-checked, never re-split
    data = Ratings(train)
    books = pd.read_csv(c.ROOT / "dataset" / "books.csv", usecols=["book_id", "title"]).set_index("book_id").title

    items, thresholds = select_items(train, validation, test)
    items.insert(1, "title", items.book_id.map(books))
    save(items, "target_items.csv")
    targets = items.book_id.tolist()

    print("item similarities")
    started = time.perf_counter()
    sims = {i: item_similarities(data, i) for i in targets}
    similarity_seconds = (time.perf_counter() - started) / len(targets)
    every = pd.concat(sims.values(), ignore_index=True)
    for beta in c.BETAS:
        every[f"discounted_{beta}"] = discount(every.similarity.to_numpy(), every.common_raters.to_numpy(), beta)
    save(every, "item_similarity_all.csv")
    ranked = {(i, b): ranked_similar_items(sims[i], b) for i in targets for b in BETAS}

    tops = []
    for (item, beta), r in ranked.items():
        t = r.head(BASE_K)
        tops.append(t.assign(beta=label(beta), target_title=books[item], candidate_title=t.candidate_id.map(books)))
    tops = pd.concat(tops, ignore_index=True)
    cols = ["beta", "target_id", "target_title", "rank", "candidate_id", "candidate_title", "similarity",
            "weight", "common_raters", "candidate_train_ratings"]
    save(tops[tops.beta == "none"][cols], "item_similarity_top10.csv")
    save(tops[tops.beta != "none"][cols], "item_discounted_top10.csv")

    replaced = []
    for item, group in zip(items.book_id, items.popularity_group):
        before = ranked[(item, None)].head(BASE_K)
        for beta in c.BETAS:
            after = ranked[(item, beta)].head(BASE_K)
            lost = len(set(before.candidate_id) - set(after.candidate_id))
            replaced.append({"book_id": item, "popularity_group": group, "beta": beta,
                             "replaced": lost, "replaced_percent": 100 * lost / len(before),
                             "median_common_before": before.common_raters.median(),
                             "median_common_after": after.common_raters.median()})
    save(pd.DataFrame(replaced), "item_neighbor_replacement.csv")

    val_req, test_req = requests_for(validation, items), requests_for(test, items)
    print(f"validation requests {len(val_req)}, test requests {len(test_req)}")

    # ---- selection: VALIDATION ONLY ----
    selection, val_rows, k_rows, val_preds = {}, [], [], []
    for mode in MODES:
        frames = {label(b): run_item(data, val_req, ranked, b, BASE_K, mode) for b in BETAS}
        rows = evaluate(frames, mode=mode, k=BASE_K)
        val_rows += rows
        best = choose(rows)
        beta = None if best == "none" else int(best)
        best_positive = choose([r for r in rows if r["candidate"] != "none"])
        beta = int(best_positive)                                   # assignment: choose among 5/10/20/40
        by_k = {str(k): run_item(data, val_req, ranked, beta, k, mode) for k in c.KS}
        rows_k = evaluate(by_k, mode=mode, beta=beta)
        k_rows += rows_k
        selection[mode] = {"beta": beta, "k": BASE_K if mode == PRIMARY else int(choose(rows_k))}
        val_preds += [f.assign(mode=mode, beta=key, k=BASE_K) for key, f in frames.items()]
    best_mode = PRIMARY
    chosen = {"mode": PRIMARY, **selection[PRIMARY]}
    save(pd.DataFrame(val_rows).rename(columns={"candidate": "beta"}), "item_beta_validation_results.csv")
    save(pd.DataFrame(k_rows).rename(columns={"candidate": "k"}), "item_k_validation_results.csv")
    print("selected on validation:", selection, "-> primary:", chosen)

    # ---- final evaluation: TEST (nothing below changes a setting) ----
    test_rows, base_rows, test_preds = [], [], []
    for mode in MODES:
        s = selection[mode]
        runs = {"none_k10": (None, BASE_K), "selected_beta_k10": (s["beta"], BASE_K),
                "selected_beta_and_k": (s["beta"], s["k"])}
        if mode == PRIMARY:
            del runs["selected_beta_and_k"]                  # k is fixed at 10
        frames = {name: run_item(data, test_req, ranked, b, k, mode) for name, (b, k) in runs.items()}
        rows = evaluate(frames, mode=mode)
        test_rows += rows
        base_rows += [r for r in rows if r["candidate"] == "none_k10"]
        test_preds += [f.assign(mode=mode, configuration=name, beta=label(runs[name][0]), k=runs[name][1])
                       for name, f in frames.items()]
    save(pd.DataFrame(test_rows).rename(columns={"candidate": "configuration"}), "item_beta_test_results.csv")
    save(pd.DataFrame(base_rows), "item_baseline_metrics.csv")
    everything = pd.concat([f.assign(split="validation") for f in val_preds]
                           + [f.assign(split="test") for f in test_preds], ignore_index=True)
    save(everything, "item_discounting_results.csv")

    # prediction-level file with the similar items and similarity values used (selected configuration)
    final = pd.concat([f for f in test_preds if f["mode"].iat[0] == best_mode
                       and f.configuration.iat[0] == "selected_beta_k10"], ignore_index=True)
    used_text = []
    for item, group in final.groupby("book_id", sort=False):
        rank, weight = lookup(ranked[(item, chosen["beta"])], data.n_books)
        for user in group.user_id:
            rows = neighbours(data, user, rank, chosen["k"], best_mode)
            used_text.append(";".join(f"{j}:{weight[j]:.4f}" for j in data.books[rows]))
    final = final.assign(similar_items_used=used_text, title=final.book_id.map(books),
                         success=final.prediction.notna())
    save(final, "item_prediction_results.csv")

    # ---- comparison with the frozen Part 1 configuration ----
    sel = pd.read_csv(OUT / "validation_selection.csv")
    u = sel[(sel["mode"] == "item_specific") & (sel.method == "pearson")].iloc[0]
    user_beta, user_k = int(u.best_beta), int(u.best_k)
    paired, extra, info, user_seconds = [], [], {}, 0.0
    for split, requests in [("validation", val_req), ("test", test_req)]:
        sample = pd.concat([g.sample(min(len(g), PAIRED_PER_ITEM), random_state=c.SEED)
                            for _, g in requests.groupby("book_id")]).sort_values(["user_id", "book_id"])
        sample = sample.reset_index(drop=True)
        print(f"user-based on {len(sample)} {split} pairs")
        result, details, user_seconds = user_based(data, train, sample, user_beta, user_k)
        item = run_item(data, sample, ranked, chosen["beta"], chosen["k"], best_mode)
        result["item_prediction"], result["item_contributors"] = item.prediction, item.contributors
        other = run_item(data, sample, ranked, selection["rated_topk"]["beta"], selection["rated_topk"]["k"],
                         "rated_topk")
        result["item_rated_topk"] = other.prediction
        paired += paired_rows(result, split, "item_prediction", "item-based (primary: fixed top-10)")
        extra += paired_rows(result, split, "item_rated_topk", "item-based (exploratory: rated_topk)")
        info[split] = (result, details)
    pairs_test, neighbours_test = info["test"]
    save(pd.concat([info[s][0].assign(split=s) for s in info]), "user_vs_item_paired_comparison.csv")
    save(pd.DataFrame(paired), "user_vs_item_paired_metrics.csv")
    save(pd.DataFrame(extra), "supplementary_rated_topk/paired_metrics_rated_topk.csv")

    # literal intersection with Part 1's saved test predictions (those were refit on train+validation)
    p1 = pd.read_csv(OUT / "prediction_results.csv")
    p1 = p1[(p1["mode"] == "item_specific") & (p1.method == "pearson") & (p1.configuration == "selected_beta_and_k")]
    both = final[["user_id", "book_id", "rating", "prediction"]].merge(
        p1[["user_id", "book_id", "prediction"]], on=["user_id", "book_id"], suffixes=("_item", "_user_part1"))
    save(both, "user_vs_item_saved_part1_intersection.csv")

    diagnostics_and_examples(data, train, validation, items, books, ranked, sims, chosen, user_beta, user_k,
                             pairs_test, neighbours_test)
    pooled = pd.DataFrame(val_rows)
    pooled = pooled[(pooled.group == "all") & (pooled["mode"] == best_mode) & (pooled.candidate != "none")
                    & (pooled.k == BASE_K)]
    ok = pooled[pooled.coverage_percent >= c.COVERAGE_TOLERANCE * pooled.coverage_percent.max()]
    save_json({**thresholds, "min_common_raters": MIN_COMMON, "selection": selection, "chosen": chosen,
               "pooled_rule_beta": ok.sort_values(["common_rmse", "rmse"]).candidate.iloc[0],
               "user_config": {"method": "pearson", "beta": user_beta, "k": user_k},
               "validation_requests": len(val_req), "test_requests": len(test_req),
               "paired_per_item": PAIRED_PER_ITEM, "candidate_pairs": len(every),
               "undefined_pairs": int(every.similarity.isna().sum()),
               "negative_pairs": int((every.similarity < 0).sum()),
               "seconds_per_target_item_similarity": similarity_seconds,
               "seconds_per_user_similarity_and_prediction": user_seconds},
              OUT / "item_experiment_info.json")
    make_figures(every, tops)
    from item_report import write_report
    write_report()
    print("done")


def diagnostics_and_examples(data, train, validation, items, books, ranked, sims, chosen, user_beta, user_k,
                             pairs, neighbour_lists):
    """Large disagreements, popularity table and a neighbor-stability check."""
    f = pairs.dropna(subset=["user_item_specific", "item_prediction"]).copy()
    f["difference"] = (f.user_item_specific - f.item_prediction).abs()
    f["user_error"] = (f.rating - f.user_item_specific).abs()
    f["item_error"] = (f.rating - f.item_prediction).abs()
    history = train.groupby("user_id").rating.agg(["size", "std", "mean"])
    f["user_train_ratings"] = f.user_id.map(history["size"])
    f["user_rating_std"] = f.user_id.map(history["std"])
    f["item_train_ratings"] = f.book_id.map(items.set_index("book_id").train_ratings)
    common = []
    for r in f.itertuples():
        rank, _ = lookup(ranked[(r.book_id, chosen["beta"])], data.n_books)
        used = data.books[neighbours(data, r.user_id, rank, chosen["k"], chosen["mode"])]
        table = ranked[(r.book_id, chosen["beta"])].set_index("candidate_id").common_raters
        common.append(table.reindex(used).median())
    f["median_common_raters_items"] = common
    f["large"] = f.difference >= 1.0
    save(f, "user_vs_item_prediction_differences.csv")

    # examples: the largest disagreements won by each method
    rows = []
    large = f[f.large].assign(gain=lambda x: x.user_error - x.item_error)
    picks = pd.concat([large.sort_values(["gain", "user_id"], ascending=[False, True]).head(2),
                       large.sort_values(["gain", "user_id"]).head(2)]).drop_duplicates(["user_id", "book_id"])
    for number, r in enumerate(picks.itertuples(), 1):
        near = neighbour_lists[r.user_id]
        raters = train[train.book_id == r.book_id].set_index("user_id").rating
        near = near[near.neighbor_id.isin(raters.index)].head(user_k)
        for x in near.head(5).itertuples():
            rows.append({"example": number, "side": "user neighbor", "id": x.neighbor_id, "title": "",
                         "similarity": x.pearson, "overlap": x.n, "weight": x.weight,
                         "rating_used": raters[x.neighbor_id]})
        rank, weight = lookup(ranked[(r.book_id, chosen["beta"])], data.n_books)
        table = ranked[(r.book_id, chosen["beta"])].set_index("candidate_id")
        for pos in neighbours(data, r.user_id, rank, chosen["k"], chosen["mode"])[:5]:
            j = data.books[pos]
            rows.append({"example": number, "side": "similar item", "id": j, "title": books[j],
                         "similarity": table.similarity[j], "overlap": table.common_raters[j],
                         "weight": weight[j], "rating_used": data.ratings[pos]})
    save(picks, "difference_examples.csv")
    save(pd.DataFrame(rows), "difference_examples_evidence.csv")

    # neighbor stability: does adding the validation ratings change the top-10? (diagnostic only)
    bigger = pd.concat([train, validation], ignore_index=True)
    more = Ratings(bigger)
    stability = []
    for item, group in zip(items.book_id, items.popularity_group):
        new = item_similarities(more, item)
        for beta in [None, chosen["beta"]]:
            a = set(ranked[(item, beta)].head(BASE_K).candidate_id)
            b = set(ranked_similar_items(new, beta).head(BASE_K).candidate_id)
            stability.append({"side": "item", "id": item, "group": group, "beta": label(beta),
                              "kept_percent": 100 * len(a & b) / len(a)})
    old_means = train.groupby("user_id").rating.mean()
    new_means = bigger.groupby("user_id").rating.mean()
    for user in pd.read_csv(OUT / "target_users.csv").user_id.head(60):
        before, after = similarities(user, train, old_means), similarities(user, bigger, new_means)
        for beta in [None, user_beta]:
            a = set(ranked_neighbors(before, "pearson", beta).head(BASE_K).neighbor_id)
            b = set(ranked_neighbors(after, "pearson", beta).head(BASE_K).neighbor_id)
            stability.append({"side": "user", "id": user, "group": "Part 1 target users", "beta": label(beta),
                              "kept_percent": 100 * len(a & b) / len(a)})
    save(pd.DataFrame(stability), "neighbor_stability.csv")


def make_figures(every, tops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(FIG / name, dpi=300)
        plt.close(fig)

    valid = every.dropna(subset=["similarity"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(valid.similarity, bins=80, alpha=0.6, label="All defined pairs")
    ax.hist(valid.discounted_40, bins=80, alpha=0.6, label="After discounting (beta=40)")
    ax.set(title="Item similarity distribution (training data)", xlabel="Adjusted cosine",
           ylabel="Item pairs (log scale)", yscale="log")
    ax.legend()
    finish(fig, "item_similarity_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(valid.common_raters, valid.similarity, s=2, alpha=0.05, rasterized=True)
    ax.set(title="Adjusted cosine vs. common raters", xlabel="Common raters (log scale)",
           ylabel="Adjusted cosine", xscale="log")
    finish(fig, "item_overlap_vs_similarity.png")

    val = pd.read_csv(OUT / "item_beta_validation_results.csv", dtype={"beta": str})
    for column, ylabel, name in [("mae", "MAE (stars)", "item_discounting_beta_vs_mae.png"),
                                 ("coverage_percent", "Coverage (%)", "item_discounting_beta_vs_coverage.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        titles = ["PRIMARY: fixed top-10 list", "Exploratory: rated_topk"]
        for ax, mode, title in zip(axes, MODES, titles):
            for group in GROUPS:
                s = val[(val["mode"] == mode) & (val.group == group)]
                ax.plot(s.beta, s[column], marker="o", label=group)
            ax.set(title=title, xlabel="Discount threshold beta", ylabel=ylabel)
            ax.legend()
        fig.suptitle(f"Validation: {ylabel} by beta (k=10)")
        finish(fig, name)

    test = pd.read_csv(OUT / "item_beta_test_results.csv")
    t = test[(test["mode"] == PRIMARY) & (test.group != "all")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, column, ylabel in [(axes[0], "mae", "MAE (stars)"), (axes[1], "coverage_percent", "Coverage (%)")]:
        wide = t.pivot(index="group", columns="configuration", values=column)
        wide.columns = ["no discount", "selected beta"]
        wide.plot.bar(ax=ax, rot=0)
        ax.set(xlabel="Popularity group", ylabel=ylabel)
    fig.suptitle("Test, primary fixed top-10 method (different pairs are covered by each setting)")
    finish(fig, "popular_vs_infrequent_comparison.png")

    pairs = pd.read_csv(OUT / "user_vs_item_prediction_differences.csv")
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(pairs.user_item_specific, pairs.item_prediction, s=8, alpha=0.3)
    ax.plot([1, 5], [1, 5], color="black", lw=1, label="Equal predictions")
    ax.set(title="Test pairs: user-based vs. item-based (fixed top-10)", xlabel="User-based prediction",
           ylabel="Item-based prediction", xlim=(0.9, 5.1), ylim=(0.9, 5.1))
    ax.legend()
    finish(fig, "user_vs_item_prediction_comparison.png")


if __name__ == "__main__":
    main()
