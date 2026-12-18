# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hazem Mohamed Aboelrous
# Student ID: 223105573
"""AIE425 Section 1, Part 1: rating distribution and user behavior."""
import logging
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

SECTION = Path(__file__).resolve().parent
ROOT = SECTION.parent
sys.path.insert(0, str(ROOT))
from utils.data_preprocessing import load_clean_ratings, save_json  # noqa: E402

SEED = 425
BAND = 0.5              # half-width of the "moderate" band, in SDs of user means
MIN_RATINGS = 20        # users below this are classified but flagged
MIN_SELECT = 100        # minimum history for the three example users
MIN_CORATED = 10        # minimum shared books for user-pair similarity
N_PAIRS = 200_000       # random user pairs sampled for Q1.1
ORDER = ["strict", "moderate", "generous"]
COLORS = ["#c44e52", "#8c8c8c", "#4c72b0"]
STARS = [1, 2, 3, 4, 5]
RESULTS = SECTION / "results"
TABLES, FIGURES, STATS = RESULTS / "tables", RESULTS / "figures", RESULTS / "statistics"
LOG = logging.getLogger("part1")


def save_csv(frame, name, folder=TABLES):
    frame.to_csv(folder / name, index=False, float_format="%.6f")


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- calculations
def group_statistics(ratings, key):
    out = ratings.groupby(key).rating.agg(
        n_ratings="size", mean_rating="mean", std_rating="std",
        min_rating="min", max_rating="max", median_rating="median")
    return out.reset_index()


def global_statistics(ratings):
    r = ratings.rating
    return {"total_ratings": len(r), "unique_users": ratings.user_id.nunique(),
            "unique_items": ratings.book_id.nunique(), "mean": r.mean(), "median": r.median(),
            "std_sample": r.std(), "min": r.min(), "max": r.max()}


def density_sparsity(g):
    cells = g["unique_users"] * g["unique_items"]
    density = 100 * g["total_ratings"] / cells
    sparsity = 100 * (1 - g["total_ratings"] / cells)
    assert math.isclose(density + sparsity, 100)
    return {"m_users": g["unique_users"], "n_items": g["unique_items"],
            "observed_ratings": g["total_ratings"], "possible_ratings": cells,
            "density_percent": density, "sparsity_percent": sparsity,
            "sum_percent": density + sparsity}


def rating_distribution(ratings):
    freq = ratings.rating.value_counts().reindex(STARS, fill_value=0)
    return pd.DataFrame({"rating": STARS, "frequency": freq.values,
                         "percentage": 100 * freq.values / len(ratings)})


def top_items(items):
    """Top ceil(10%) of items by count; ties are broken by book_id."""
    ranked = items.sort_values(["n_ratings", "book_id"], ascending=[False, True])
    k = math.ceil(0.10 * len(ranked))
    top = ranked.head(k).copy()
    top.insert(0, "rank", range(1, k + 1))
    cutoff = top.n_ratings.iloc[-1]
    info = {"n_selected": k, "ratings_received": int(top.n_ratings.sum()),
            "share_percent": 100 * top.n_ratings.sum() / items.n_ratings.sum(),
            "cutoff_count": int(cutoff),
            "items_tied_at_cutoff": int((items.n_ratings == cutoff).sum())}
    return top, info


def classify_users(users):
    centre, spread = users.mean_rating.mean(), users.mean_rating.std()
    low, high = centre - BAND * spread, centre + BAND * spread
    out = users[["user_id", "n_ratings", "mean_rating"]].copy()
    out["category"] = np.select([out.mean_rating < low, out.mean_rating > high],
                                ["strict", "generous"], default="moderate")
    out["low_activity_flag"] = out.n_ratings < MIN_RATINGS
    return out, {"mean_of_user_means": centre, "sd_of_user_means": spread,
                 "strict_below": low, "generous_above": high,
                 "users_flagged_low_activity": int(out.low_activity_flag.sum())}


def compare_categories(behavior):
    g = behavior.groupby("category")
    out = g.agg(n_users=("user_id", "size"), mean_ratings_per_user=("n_ratings", "mean"),
                median_ratings_per_user=("n_ratings", "median"),
                std_ratings_per_user=("n_ratings", "std"),
                average_user_rating=("mean_rating", "mean")).reindex(ORDER)
    out.insert(1, "percent_users", 100 * out.n_users / len(behavior))
    assert math.isclose(out.percent_users.sum(), 100)
    h, p = stats.kruskal(*[g.get_group(c).n_ratings for c in ORDER])
    test = {"kruskal_H": h, "p_value": p,
            "epsilon_squared": h / (len(behavior) - 1)}
    return out.reset_index(), test


def activity_correlation(users):
    x, y = users.n_ratings, users.mean_rating
    pearson, spearman = stats.pearsonr(x, y), stats.spearmanr(x, y)
    slope, intercept = np.polyfit(np.log10(x), y, 1)
    return {"pearson_r": pearson.statistic, "pearson_p": pearson.pvalue,
            "spearman_rho": spearman.statistic, "spearman_p": spearman.pvalue,
            "r_squared_linear": pearson.statistic ** 2,
            "trend_slope_per_log10": slope, "trend_intercept": intercept}


def select_three_users(users, ratings):
    """Deterministic choice among users whose mean is within 0.005 of the median user mean.

    A = smallest rating SD, B = largest rating SD, C = the candidate whose rating
    distribution is farthest (min total variation distance) from both A and B.
    """
    target = users.mean_rating.median()
    pool = users[(users.n_ratings >= MIN_SELECT) & ((users.mean_rating - target).abs() <= 0.005)]
    if len(pool) < 3:
        raise ValueError("Fewer than three eligible users.")
    sub = ratings[ratings.user_id.isin(pool.user_id)]
    share = pd.crosstab(sub.user_id, sub.rating, normalize="index").reindex(columns=STARS, fill_value=0)
    a = pool.sort_values(["std_rating", "user_id"]).user_id.iloc[0]
    b = pool.sort_values(["std_rating", "user_id"], ascending=[False, True]).user_id.iloc[0]
    dist = pd.concat([(share - share.loc[u]).abs().sum(axis=1) / 2 for u in (a, b)], axis=1).min(axis=1)
    c = dist.drop([a, b]).idxmax()
    ids = [int(a), int(b), int(c)]

    rows, histories = [], {}
    for label, uid in zip("ABC", ids):
        r = ratings[ratings.user_id == uid].set_index("book_id").rating
        histories[label] = r
        row = {"user": label, "user_id": uid, "n_ratings": len(r), "mean_rating": r.mean(),
               "std_rating": r.std(), "median_rating": r.median()}
        for s in STARS:
            row[f"count_{s}"] = int((r == s).sum())
        for s in STARS:
            row[f"percent_{s}"] = 100 * (r == s).mean()
        rows.append(row)
    pairs = []
    for p, q in [("A", "B"), ("A", "C"), ("B", "C")]:
        both = pd.concat([histories[p], histories[q]], axis=1, join="inner")
        both.columns = ["x", "y"]
        varies = len(both) > 1 and both.x.nunique() > 1 and both.y.nunique() > 1
        pairs.append({
            "pair": f"{p}-{q}", "co_rated_books": len(both),
            "jaccard": len(both) / (len(histories[p]) + len(histories[q]) - len(both)),
            "mean_abs_difference": (both.x - both.y).abs().mean() if len(both) else np.nan,
            "pearson_co_rated": both.x.corr(both.y) if varies else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(pairs), {"target_mean": target, "pool_size": len(pool)}


def sample_pair_similarity(ratings):
    """Pearson correlation on co-rated books for randomly sampled user pairs."""
    ordered = ratings.sort_values(["user_id", "book_id"])
    ids, start = np.unique(ordered.user_id.to_numpy(), return_index=True)
    books = np.split(ordered.book_id.to_numpy(), start[1:])
    values = np.split(ordered.rating.to_numpy().astype(float), start[1:])
    rng = np.random.default_rng(SEED)
    result = []
    for i, j in rng.integers(0, len(ids), size=(N_PAIRS, 2)):
        if i == j:
            continue
        _, x, y = np.intersect1d(books[i], books[j], assume_unique=True, return_indices=True)
        if len(x) < MIN_CORATED:
            continue
        a, b = values[i][x], values[j][y]
        a, b = a - a.mean(), b - b.mean()
        denom = math.sqrt((a @ a) * (b @ b))
        if denom > 0:
            result.append(float(a @ b) / denom)
    r = np.array(result)
    return {"seed": SEED, "pairs_sampled": N_PAIRS, "min_co_rated": MIN_CORATED,
            "pairs_evaluated": len(r), "median_pearson": np.median(r), "mean_pearson": r.mean(),
            "percent_negative": 100 * (r < 0).mean(),
            "percent_above_0_5": 100 * (r > 0.5).mean()}


def reliability_example(global_mean, prior_weight):
    """95% Hoeffding intervals (ratings bounded in [1,5]) and shrunk means."""
    rows = []
    for name, mean, n in [("Product X", 5.0, 2), ("Product Y", 4.3, 500)]:
        half = 4 * math.sqrt(math.log(2 / 0.05) / (2 * n))
        rows.append({"product": name, "mean": mean, "n": n,
                     "ci_low": max(1, mean - half), "ci_high": min(5, mean + half),
                     "shrunk_mean": (n * mean + prior_weight * global_mean) / (n + prior_weight)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def make_figures(dist, top_info, total, cats, users, corr, three):
    sns.set_theme(style="whitegrid", font_scale=1.05)
    for column, label, name in [("frequency", "Number of ratings (millions)", "rating_distribution.png"),
                                ("percentage", "Share of observed ratings (%)", "rating_distribution_percent.png")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        y = dist[column] / 1e6 if column == "frequency" else dist[column]
        bars = ax.bar(dist.rating, y, color="#4c72b0")
        ax.bar_label(bars, labels=[f"{p:.1f}%" for p in dist.percentage])
        ax.set(title="Goodbooks-10k rating distribution", xlabel="Rating (stars)", ylabel=label)
        save_figure(fig, name)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    share = top_info["share_percent"]
    bars = ax.bar([f"Top 10%\n({top_info['n_selected']:,} books)", "Remaining 90%"],
                  [share, 100 - share], color=["#dd8452", "#8c8c8c"])
    ax.bar_label(bars, fmt="%.2f%%")
    ax.set(title="Contribution to all observed ratings", xlabel="Book group",
           ylabel="Share of ratings (%)", ylim=(0, 100))
    save_figure(fig, "top10_item_share.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(cats.category, cats.percent_users, color=COLORS)
    ax.bar_label(bars, fmt="%.2f%%")
    ax.set(title="User proportions by rating behavior", xlabel="Category",
           ylabel="Users (%)", ylim=(0, cats.percent_users.max() * 1.15))
    save_figure(fig, "user_category_proportions.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(3)
    for offset, column, label, color in [(-0.2, "mean_ratings_per_user", "Mean", "#4c72b0"),
                                         (0.2, "median_ratings_per_user", "Median", "#dd8452")]:
        ax.bar_label(ax.bar(x + offset, cats[column], 0.4, label=label, color=color), fmt="%.1f")
    ax.set_xticks(x, cats.category)
    ax.set(title="Rating activity by category", xlabel="Category",
           ylabel="Ratings per user", ylim=(0, cats.mean_ratings_per_user.max() * 1.25))
    ax.legend(ncol=2)
    save_figure(fig, "category_activity_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    # Low opacity reduces overplotting: darker areas contain more users.
    ax.scatter(users.n_ratings, users.mean_rating, s=5, alpha=0.06, color="#4c72b0",
               edgecolors="none", rasterized=True)
    ax.set_xscale("log")
    ticks = [20, 30, 50, 100, 200]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    xs = np.geomspace(users.n_ratings.min(), users.n_ratings.max(), 100)
    ax.plot(xs, corr["trend_intercept"] + corr["trend_slope_per_log10"] * np.log10(xs),
            color="red", lw=2, label="Linear fit on log10(activity)")
    ax.set(title=f"Activity vs. average rating (Pearson r={corr['pearson_r']:.3f}, "
                 f"Spearman rho={corr['spearman_rho']:.3f})",
           xlabel="Number of ratings per user (log scale)", ylabel="Average rating (stars)")
    ax.legend(loc="lower left")
    save_figure(fig, "activity_vs_average_rating.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k, row in enumerate(three.itertuples()):
        values = [getattr(row, f"percent_{s}") for s in STARS]
        ax.bar(np.array(STARS) + (k - 1) * 0.27, values, 0.27,
               label=f"User {row.user} (ID {row.user_id}, mean {row.mean_rating:.3f}, n={row.n_ratings})")
    ax.set(title="Similar means, different rating distributions", xlabel="Rating (stars)",
           ylabel="Share of the user's ratings (%)")
    ax.legend(fontsize=9)
    save_figure(fig, "three_users_distributions.png")


# ---------------------------------------------------------------- pipeline
def run():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    for folder in (TABLES, FIGURES, STATS):
        folder.mkdir(parents=True, exist_ok=True)
    ratings, validation, removed = load_clean_ratings(ROOT)
    save_json(validation, STATS / "data_validation.json")
    save_csv(pd.DataFrame([(k, str(v)) for k, v in validation.items()], columns=["check", "result"]),
             "data_validation_summary.csv", STATS)
    save_csv(removed, "removed_records.csv", STATS)

    LOG.info("User, item and global statistics")
    users, items = group_statistics(ratings, "user_id"), group_statistics(ratings, "book_id")
    g = global_statistics(ratings)
    save_csv(users, "user_statistics.csv")
    save_csv(items, "item_statistics.csv")
    save_json(g, STATS / "global_statistics.json")
    dens = density_sparsity(g)
    save_json(dens, STATS / "matrix_density_sparsity.json")
    dist = rating_distribution(ratings)
    save_csv(dist, "rating_distribution.csv")
    top, top_info = top_items(items.drop(columns="median_rating"))
    save_csv(top, "top10_percent_items.csv")
    save_json(top_info, STATS / "top10_summary.json")

    LOG.info("Rater categories and activity")
    behavior, thresholds = classify_users(users)
    save_csv(behavior, "user_rating_behavior.csv")
    cats, test = compare_categories(behavior)
    save_csv(cats[["category", "n_users", "percent_users"]], "user_category_distribution.csv")
    save_csv(cats, "category_activity_comparison.csv")
    save_json({**thresholds, **test}, STATS / "category_thresholds_and_test.json")
    corr = activity_correlation(users)
    save_json(corr, STATS / "activity_correlation.json")

    LOG.info("Three users and pair sampling")
    three, pairs, selection = select_three_users(users, ratings)
    save_csv(three, "three_users_comparison.csv")
    save_csv(pairs, "three_users_pairwise.csv")
    similarity = sample_pair_similarity(ratings)
    save_json(similarity, STATS / "q1_1_pair_similarity.json")
    reliability = reliability_example(g["mean"], float(items.n_ratings.median()))
    save_csv(reliability, "q1_3_reliability_example.csv")

    LOG.info("Figures and report")
    make_figures(dist, top_info, len(ratings), cats, users, corr, three)
    from report import write_report
    write_report(SECTION, dict(
        validation=validation, users=users, items=items, g=g, dens=dens, dist=dist,
        top_info=top_info, thresholds=thresholds, cats=cats, test=test, corr=corr, three=three,
        pairs=pairs, selection=selection, similarity=similarity, reliability=reliability,
        min_select=MIN_SELECT))
    LOG.info("Done. Results are in %s", SECTION.relative_to(ROOT))


if __name__ == "__main__":
    run()
