# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Ahmed Nabil Hasan
# Student ID: 223103503
"""AIE425 Section 1, Part 2: co-rating evidence and similarity reliability.

Descriptive analysis of all cleaned ratings; see part2_training_only.py for training data. Writes only new files.
"""
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SECTION = Path(__file__).resolve().parent
ROOT = SECTION.parent
sys.path.insert(0, str(ROOT))
from utils.data_preprocessing import load_clean_ratings, save_json  # noqa: E402

SEED = 425
TARGETS_PER_GROUP = 10        # 30 target users from the primary (Section 2) cohort
SHOWN_PER_GROUP = 2           # example rows printed in the report per activity group
LOW_MIN, LOW_MAX = 2, 5       # "small overlap" (1 item always gives cosine 1)
HIGH_MIN = 30                 # "large overlap"
HIGH_COS = 0.99               # "high cosine"
AGREE_COS, AGREE_MAD, AGREE_MIN, AGREE_REL = 0.98, 0.5, 6, 0.10
RESULTS = SECTION / "results"
TABLES, FIGURES, STATS = RESULTS / "tables", RESULTS / "figures", RESULTS / "statistics"
PAIR = ["target_user_id", "candidate_user_id"]
LOG = logging.getLogger("part2")


def save_csv(frame, name):
    if name in ("corating_overlap_statistics.csv", "cosine_vs_overlap_plot_data.csv"):
        name += ".gz"                      # large files are compressed
    frame.to_csv(TABLES / name, index=False, float_format="%.6f")


def select_targets():
    """30 users of the primary cohort (>= 20 training, >= 10 test ratings), 10 per activity group."""
    cohort = pd.read_csv(ROOT / "section2_neighborhood_cf" / "outputs" / "target_users.csv")
    assert (cohort.train_ratings >= 20).all() and (cohort.test_ratings >= 10).all()
    rng = np.random.default_rng(SEED)
    frames = []
    for group in ["low", "medium", "high"]:
        ids = np.sort(cohort.user_id[cohort.activity_group == group].to_numpy())
        chosen = rng.choice(ids, TARGETS_PER_GROUP, replace=False)
        frames.append(pd.DataFrame({"target_user_id": chosen.astype(int), "activity_group": group}))
    return pd.concat(frames, ignore_index=True)


def pair_statistics(ratings, target_ids):
    """Own implementation of overlap, raw cosine and Jaccard for every candidate with overlap >= 1."""
    counts = ratings.groupby("user_id").size()
    frames = []
    for uid in target_ids:
        own = ratings.loc[ratings.user_id == uid, ["book_id", "rating"]]
        both = ratings[(ratings.user_id != uid) & ratings.book_id.isin(own.book_id)]
        both = both.merge(own, on="book_id", suffixes=("_v", "_u"))   # inner join: co-rated only
        x, y = both.rating_u.astype("int64"), both.rating_v.astype("int64")
        sums = pd.DataFrame({"candidate_user_id": both.user_id, "xy": x * y, "xx": x * x,
                             "yy": y * y, "ad": (x - y).abs()})
        g = sums.groupby("candidate_user_id").agg(
            corated=("xy", "size"), xy=("xy", "sum"), xx=("xx", "sum"), yy=("yy", "sum"),
            mean_abs_diff=("ad", "mean")).reset_index()
        g.insert(0, "target_user_id", uid)
        frames.append(g)
    p = pd.concat(frames, ignore_index=True)
    p["target_total"] = p.target_user_id.map(counts)
    p["candidate_total"] = p.candidate_user_id.map(counts)
    # xx, yy > 0 whenever corated >= 1 because ratings are 1-5: no zero denominators.
    p["raw_cosine"] = (p.xy / np.sqrt(p.xx * p.yy)).clip(upper=1.0)
    p["cosine_is_exactly_1"] = p.xy * p.xy == p.xx * p.yy       # exact integer test
    p["jaccard"] = p.corated / (p.target_total + p.candidate_total - p.corated)
    p["relative_overlap_target"] = p.corated / p.target_total
    p["relative_overlap_candidate"] = p.corated / p.candidate_total
    p["overlap_group"] = np.select(
        [p.corated < LOW_MIN, p.corated <= LOW_MAX, p.corated < HIGH_MIN],
        ["single", "low", "medium"], default="high")
    assert p.raw_cosine.between(0, 1).all() and p.jaccard.between(0, 1).all()
    return p.drop(columns=["xy", "xx", "yy"])


def select_examples(p, targets):
    """Selection rules are fixed in advance; none of the large-overlap rules looks at cosine."""
    low_pool = p[p.corated.between(LOW_MIN, LOW_MAX) & (p.raw_cosine >= HIGH_COS)]
    low = pd.concat([low_pool[low_pool.target_user_id == t].sample(1, random_state=SEED)
                     for t in targets.target_user_id if (low_pool.target_user_id == t).any()])
    ranked = p.sort_values(["corated", "candidate_user_id"], ascending=[False, True])
    high = ranked[ranked.corated >= HIGH_MIN].groupby("target_user_id", sort=False).head(1)
    agree_pool = ranked[(ranked.corated >= AGREE_MIN) & (ranked.raw_cosine >= AGREE_COS)
                        & (ranked.mean_abs_diff <= AGREE_MAD)
                        & (ranked.relative_overlap_target <= AGREE_REL)
                        & (ranked.relative_overlap_candidate <= AGREE_REL)]
    agree = agree_pool.groupby("target_user_id", sort=False).head(1)
    return low, high, agree, {"low_high_cosine_pool": len(low_pool), "agreement_pool": len(agree_pool)}


def relationship(p):
    """Correlations and one real example of each cosine/Jaccard combination."""
    valid = p[p.corated >= LOW_MIN]
    j_high, j_low, c_low = valid.jaccard.quantile(0.99), valid.jaccard.median(), valid.raw_cosine.median()
    cases = {
        "high cosine, low Jaccard": valid[(valid.raw_cosine >= HIGH_COS) & (valid.jaccard <= j_low)],
        "high cosine, high Jaccard": valid[(valid.raw_cosine >= HIGH_COS) & (valid.jaccard >= j_high)],
        "high Jaccard, lower cosine": valid[(valid.raw_cosine < c_low) & (valid.jaccard >= j_high)],
    }
    rows = [f.sort_values(["jaccard", "corated", "candidate_user_id"],
                          ascending=[name.endswith("low Jaccard"), False, True]).head(3).assign(case=name)
            for name, f in cases.items() if len(f)]
    summary = {"pairs_overlap_ge_2": len(valid), "jaccard_high_p99": j_high,
               "jaccard_low_median": j_low, "cosine_median": c_low,
               "pearson_all_pairs": p.raw_cosine.corr(p.jaccard),
               "pearson_overlap_ge_2": valid.raw_cosine.corr(valid.jaccard),
               "spearman_overlap_ge_2": valid.raw_cosine.rank().corr(valid.jaccard.rank()),
               "case_counts": {name: len(f) for name, f in cases.items()}}
    return pd.concat(rows), summary


def overlap_bins(p):
    labels = ["1", "2-5", "6-9", "10-19", "20-29", "30+"]
    bins = pd.cut(p.corated, [0, 1, 5, 9, 19, 29, np.inf], labels=labels)
    q = p.groupby(bins, observed=False).raw_cosine
    return pd.DataFrame({"overlap": labels, "pairs": q.size().values, "median_cosine": q.median().values,
                         "p05": q.quantile(0.05).values, "p95": q.quantile(0.95).values,
                         "std": q.std().values,
                         "percent_ge_0_99": 100 * q.apply(lambda s: (s >= HIGH_COS).mean()).values})


def running_cosine(ratings, pair):
    """Cosine after adding each co-rated book in book_id order (an illustration, not a time series)."""
    a = ratings[ratings.user_id == pair.target_user_id].set_index("book_id").rating.astype(float)
    b = ratings[ratings.user_id == pair.candidate_user_id].set_index("book_id").rating.astype(float)
    both = pd.concat([a, b], axis=1, join="inner").sort_index()
    x, y = both.iloc[:, 0], both.iloc[:, 1]
    return ((x * y).cumsum() / np.sqrt((x * x).cumsum() * (y * y).cumsum())).to_numpy()


def make_figures(p, low, high, bins, path, chosen):
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for group, color, label in [("single", "#bbbbbb", "1 co-rated"), ("low", "#dd8452", "Low (2-5)"),
                                ("medium", "#8c8c8c", "Medium (6-29)"), ("high", "#4c72b0", "High (30+)")]:
        s = p[p.overlap_group == group]
        ax.scatter(s.corated, s.raw_cosine, s=8, alpha=0.15 if group != "high" else 0.6, color=color,
                   edgecolors="none", rasterized=True, label=f"{label}: {len(s):,} pairs")
    ax.scatter(low.corated, low.raw_cosine, s=130, marker="*", color="red", edgecolors="black",
               label="Documented low-overlap examples", zorder=5, clip_on=False)
    ax.set_xscale("log")
    ticks = [t for t in [1, 2, 5, 10, 20, 30, 50, 100] if t <= p.corated.max()]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set(title="Raw cosine similarity vs. number of co-rated books",
           xlabel="Co-rated books (log scale)", ylabel="Raw cosine similarity")
    legend = ax.legend(loc="lower right", fontsize=9)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.tight_layout()
    fig.savefig(FIGURES / "cosine_vs_overlap_scatter.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(p.jaccard, p.raw_cosine, s=5, alpha=0.08, color="#8c8c8c", edgecolors="none",
               rasterized=True, label="All eligible pairs")
    for frame, color, label in chosen:
        ax.scatter(frame.jaccard, frame.raw_cosine, s=60, color=color, edgecolors="black", label=label)
    ax.set(title="Raw cosine vs. Jaccard similarity", xlabel="Jaccard similarity (item sets)",
           ylabel="Raw cosine (co-rated values)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "cosine_vs_jaccard_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(bins))
    ax.fill_between(x, bins.p05, bins.p95, alpha=0.25, label="5th-95th percentile")
    ax.plot(x, bins.median_cosine, marker="o", label="Median")
    ax.set_xticks(x, bins.overlap)
    ax.set(title="Spread of raw cosine by overlap size", xlabel="Co-rated books",
           ylabel="Raw cosine similarity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "cosine_spread_by_overlap.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(path) + 1), path, marker=".")
    ax.set(title="Cosine of one real pair as co-rated books are added", xlabel="Co-rated books included",
           ylabel="Raw cosine similarity")
    fig.tight_layout()
    fig.savefig(FIGURES / "running_cosine_example.png", dpi=300)
    plt.close(fig)


def table(frame, digits=4):
    def fmt(name, v):
        if isinstance(v, (float, np.floating)):
            return "n/a" if pd.isna(v) else f"{v:.{digits}f}"
        return str(v)
    head = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(head + ["| " + " | ".join(fmt(c, v) for c, v in zip(frame.columns, row)) + " |"
                             for row in frame.astype(object).itertuples(index=False)])


def pair_table(frame):
    out = frame[PAIR + ["target_total", "candidate_total", "corated", "raw_cosine", "mean_abs_diff", "jaccard"]].copy()
    out["pct_of_A"] = 100 * frame.relative_overlap_target
    out["pct_of_B"] = 100 * frame.relative_overlap_candidate
    out.columns = ["User A (target)", "User B", "A total", "B total", "Co-rated", "Cosine",
                   "Mean abs. diff.", "Jaccard", "% of A", "% of B"]
    return table(out)


def write_report(ratings, d):
    """Numbers come from the results; wording was written for the supplied Goodbooks-10k data."""
    p, low, high, agree, cases, bins, s = (d[k] for k in ("p", "low", "high", "agree", "cases", "bins", "s"))
    targets, rel, run_ex, ex = d["targets"], d["s"]["relationship"], d["s"]["running_example"], d["s"]["exact_1_lowest_jaccard"]
    per_target = p.groupby("target_user_id").agg(
        candidates=("corated", "size"), median_overlap=("corated", "median"), max_overlap=("corated", "max"),
        pairs_30_plus=("corated", lambda c: int((c >= HIGH_MIN).sum()))).reset_index()
    per_target = targets.merge(per_target, on="target_user_id")
    per_target.insert(2, "ratings", per_target.target_user_id.map(ratings.groupby("user_id").size()))

    def shared(a, b):
        u = ratings[ratings.user_id == a].set_index("book_id").rating
        v = ratings[ratings.user_id == b].set_index("book_id").rating
        return pd.concat([u, v], axis=1, join="inner").sort_index()
    e = shared(ex["target_user_id"], ex["candidate_user_id"])
    ex_u, ex_v = tuple(int(i) for i in e.iloc[:, 0]), tuple(int(i) for i in e.iloc[:, 1])

    shown = targets.groupby("activity_group", sort=False).head(SHOWN_PER_GROUP).target_user_id
    n_low, n_high, n_agree = len(low), len(high), len(agree)
    all_low, all_high = low, high
    low = low[low.target_user_id.isin(shown)]
    high = high[high.target_user_id.isin(shown)]
    agree = agree[agree.target_user_id.isin(shown)]
    reasons = "\n".join(
        f"- **{r.target_user_id} and {r.candidate_user_id}:** only {r.corated} books enter the calculation "
        f"({', '.join(f'{a} vs {b}' for a, b in shared(r.target_user_id, r.candidate_user_id).itertuples(index=False))}). "
        f"Positive ratings pointing in nearly the same direction give cosine {r.raw_cosine:.4f}; "
        f"the {r.target_total + r.candidate_total - 2 * r.corated} books rated by only one of them are ignored."
        for r in low.itertuples())
    best = high.sort_values("corated", ascending=False).iloc[0]
    weak = low[low.target_user_id == best.target_user_id].iloc[0]
    single = s["groups"]["single"]

    text = f"""# AIE425 Section 1, Part 2: Co-Rating Evidence and Similarity Reliability

## 1. Objective
Investigate whether the number of common ratings is sufficient evidence for trusting a similarity score.

## 2. Dataset and methodology
All {s['ratings_used']:,} cleaned Goodbooks-10k ratings (same loader and cleaning rules as Part 1). This is a **descriptive full-data** analysis: it includes ratings that the shared split later assigns to validation and test, so it must not be used to fit or tune models. Training-only results are in `section1_combined_report.md` and `results/training_only/`.

For users u and v, with C the books both rated:

- Raw cosine = sum over C of r_u x r_v / (sqrt(sum over C of r_u^2) x sqrt(sum over C of r_v^2))
- Jaccard = |C| / (|I_u| + |I_v| - |C|)
- Relative overlap for u = |C| / |I_u|

Both measures are implemented in the script with pandas joins and sums. Missing ratings are never zero. With no co-rated book, cosine is undefined and the pair is excluded.

## 3. Target users and candidate neighbors
30 target users are used, as the protocol requires: {TARGETS_PER_GROUP} drawn at random (seed {SEED}) from each activity group of the Section 2 cohort (each has at least 20 training and 10 eligible test ratings). Every other user with at least one co-rated book is an eligible candidate: {s['pairs_overlap_ge_1']:,} target-candidate pairs.

{table(per_target, 1)}

## 4. Co-rating overlap statistics
Median overlap is {s['median_overlap']:.0f} books and the maximum is {s['max_overlap']}.

| Group | Co-rated books | Pairs | % of pairs |
|---|---|---|---|
""" + "\n".join(f"| {name} | {rng} | {s['groups'][name]:,} | {100 * s['groups'][name] / len(p):.2f} |"
                for name, rng in [("single", "1"), ("low", "2-5"), ("medium", "6-29"), ("high", "30+")]) + f"""

Full table: `results/tables/corating_overlap_statistics.csv.gz`.

## 5. Five or more low-overlap, high-cosine counterexamples
**Criteria.** Small overlap: {LOW_MIN} to {LOW_MAX} books (up to about the median overlap). A single book is excluded because its cosine is always 1 ({single:,} such pairs), which would make the example trivial. High cosine: at least {HIGH_COS}. These are analyst-chosen thresholds. {s['low_high_cosine_pool']:,} pairs qualify; one was drawn at random (seed {SEED}) per target ({n_low} documented pairs; {len(low)} shown).

{pair_table(low)}

**Why each looks similar:**

{reasons}

With ratings restricted to 1-5, all vector components are positive, so raw cosine is high by construction. It does not remove each user's mean. Source: `low_overlap_high_cosine_pairs.csv`.

## 6. Large-overlap pairs
**Criteria.** At least {HIGH_MIN} co-rated books (the top {100 * s['groups']['high'] / len(p):.2f}% of pairs). For each target having such a pair, the one with the **largest overlap** was taken, without looking at cosine ({n_high} pairs; {len(high)} shown).

{pair_table(high)}

1. **More convincing evidence?** Yes in the sense that each value rests on many more observations. It is not proof of shared taste.
2. **Does high overlap force high cosine?** No. Cosines here range from {high.raw_cosine.min():.4f} to {high.raw_cosine.max():.4f}, all below the shown low-overlap examples (minimum {low.raw_cosine.min():.4f}).
3. **Stability across overlap sizes:**

{table(bins)}

![Spread](results/figures/cosine_spread_by_overlap.png)

Median cosine falls as overlap grows. The standard deviation shrinks steadily from the 2-5 group to 30+. Cosine becomes less extreme with more evidence, but does not converge to one value. (This compares different pairs, not one pair over time.)

## 7. Jaccard similarity
Cosine measures agreement in the **direction of rating values** on common books. Jaccard measures overlap of the **sets of rated books** and ignores the values. In the shown low-overlap examples Jaccard is at most {low.jaccard.max():.4f}; in the large-overlap pairs it is at least {high.jaccard.min():.4f}. Selected pairs are listed in `cosine_vs_jaccard.csv`.

![Comparison](results/figures/cosine_vs_jaccard_comparison.png)

## 8. Cosine vs. overlap
![Scatter](results/figures/cosine_vs_overlap_scatter.png)

- **High cosine at low overlap?** Yes: {bins.percent_ge_0_99.iloc[1]:.2f}% of 2-5 book pairs reach {HIGH_COS}, against {bins.percent_ge_0_99.iloc[-1]:.2f}% of 30+ pairs.
- **More stable with overlap?** The range narrows markedly from 2-5 books to 30+. There are far fewer pairs at large overlap, which also affects the visible spread.
- **Suspicious values?** Yes: perfect or near-perfect scores resting on one or a few books.

The figure uses transparency and a log x-axis; data are in `cosine_vs_overlap_plot_data.csv.gz`.

## 9. High cosine vs. high Jaccard
They **do not necessarily occur together**. Definitions (pairs with overlap >= 2): high cosine >= {HIGH_COS}; low Jaccard <= median ({rel['jaccard_low_median']:.4f}); high Jaccard >= 99th percentile ({rel['jaccard_high_p99']:.4f}); lower cosine < median ({rel['cosine_median']:.4f}).

""" + "\n".join(f"- {k}: {v:,} pairs" for k, v in rel["case_counts"].items()) + f"""

{table(cases[['case'] + PAIR + ['corated', 'raw_cosine', 'jaccard']])}

Correlation between cosine and Jaccard over {rel['pairs_overlap_ge_2']:,} pairs with overlap >= 2: Pearson {rel['pearson_overlap_ge_2']:.4f}, Spearman {rel['spearman_overlap_ge_2']:.4f} (Pearson over all pairs: {rel['pearson_all_pairs']:.4f}). The association is weak and negative, so the metrics are not interchangeable. Part of this is mechanical: small overlaps give both low Jaccard and extreme cosines. Pairs sharing the same target are not independent, so no significance test is reported.

## 10. High agreement, low relative overlap
**Criteria.** Cosine >= {AGREE_COS}, mean absolute rating difference <= {AGREE_MAD} star, at least {AGREE_MIN} co-rated books, and overlap at most {AGREE_REL:.0%} of **each** history. The rating-difference condition is needed because cosine alone does not show that ratings are close. {s['agreement_pool']:,} pairs qualify; the largest-overlap one per target was documented ({n_agree} pairs; {len(agree)} shown).

{pair_table(agree)}

Agreement is computed only on the common books, while relative overlap divides by everything each user rated. The two can therefore differ widely: these users agree on a small shared part, and nothing is known about their agreement on books only one of them rated. Source: `high_agreement_low_relative_overlap.csv`.

## 11. Analytical questions

### Q1.4 Can cosine be 1.0 while Jaccard is very low?
**Yes.** Cosine is 1 when the two co-rated vectors are proportional; Jaccard depends only on set sizes.

Let u and v each have rated 100 books, sharing 2, with u = (4, 2) and v = (4, 2) on them.

- Cosine = (16 + 4) / (sqrt(20) x sqrt(20)) = **1.0**
- Jaccard = 2 / (100 + 100 - 2) = 2/198 = **0.0101**

Even v = (2, 1) gives cosine (8 + 2) / (sqrt(20) x sqrt(5)) = 1.0, although the ratings differ.

**Dataset example:** users {ex['target_user_id']} and {ex['candidate_user_id']} share {ex['corated']} books with ratings {ex_u} and {ex_v}. Cosine is exactly 1.0; Jaccard = {ex['corated']} / ({ex['target_total']} + {ex['candidate_total']} - {ex['corated']}) = {ex['jaccard']:.4f}. Among pairs with overlap >= 2, {s['exact_1_pairs_overlap_ge_2']:,} have cosine exactly 1. The two metrics answer different questions.

### Q1.5 Should a neighbor with 30 shared ratings always be preferred over one with 3?
**No.** Overlap tells how much evidence there is, not what the evidence says.

Suppose the target rated 3 books (4, 5, 3) in common with A, and A gave (4, 5, 3): cosine 1.0. With B, the 30 common books are 15 where the target gave 5 and B gave 1, and 15 where the target gave 1 and B gave 5:

cosine = (30 x 5) / (sqrt(15 x 25 + 15 x 1) x sqrt(15 x 1 + 15 x 25)) = 150 / 390 = **0.3846**

B has much more evidence, and it shows strong disagreement, so B should not be preferred as a positive neighbor. A's perfect score, however, rests on only 3 books and should not be fully trusted either. In the data, target {best.target_user_id} has a {best.corated}-book neighbor with cosine {best.raw_cosine:.4f} and a {weak.corated}-book neighbor with cosine {weak.raw_cosine:.4f}; the higher score has far less support. Neighborhood selection should weigh overlap and agreement together (and check agreement with mean-centered ratings).

### Q1.6 Does adding co-rated items necessarily increase cosine?
**No.** A new item adds r_u x r_v to the numerator and also adds to both norms. Cosine can rise or fall depending on whether the new pair of ratings agrees with the existing direction.

| Step | u | v | Cosine |
|---|---|---|---|
| 1 item | (5) | (5) | 25 / 25 = 1.0000 |
| add (1, 5) | (5, 1) | (5, 5) | 30 / (sqrt(26) x sqrt(50)) = 0.8321 |
| add (5, 5) | (5, 1, 5) | (5, 5, 5) | 55 / (sqrt(51) x sqrt(75)) = 0.8893 |

**Dataset evidence:** for users {run_ex['pair'][0]} and {run_ex['pair'][1]}, adding their {run_ex['books']} common books one at a time raises cosine {run_ex['increases']} times and lowers it {run_ex['decreases']} times. Books are added in `book_id` order, which is arbitrary and not a time order.

![Running cosine](results/figures/running_cosine_example.png)

## 12. Key findings
- {100 * (single + s['groups']['low']) / len(p):.2f}% of eligible pairs share 5 books or fewer; only {100 * s['groups']['high'] / len(p):.2f}% share 30 or more.
- Median raw cosine is {bins.median_cosine.iloc[1]:.4f} at 2-5 books and {bins.median_cosine.iloc[-1]:.4f} at 30+.
- Cosine and Jaccard are weakly, negatively associated (Spearman {rel['spearman_overlap_ge_2']:.4f}).
- Very high cosine is common and often rests on little evidence.

## 13. Limitations
- Results describe 30 target users, not all user pairs.
- Thresholds are analyst choices.
- Full-data descriptive analysis, so no claim about predictive accuracy.
- Only popular books are in the dataset, which likely raises overlap compared with a full catalogue.
- Raw cosine is not mean-centered.

## 14. Conclusion (diagnostic summary of Section ONE)
**Is raw cosine alone trustworthy evidence?** No. It is high for most pairs, equals 1 automatically with one common book, and ignores how little of each history is shared.

**Overlap size** determines how much support a score has. Small overlaps produce extreme values; large overlaps still need the agreement itself to be examined.

**Jaccard** adds information about how much of the two reading histories is shared, which cosine cannot see. It says nothing about whether the ratings agree.

**Characteristics likely to affect later neighborhood CF experiments:** a very sparse matrix, mostly small overlaps, positively skewed ratings, different personal rating scales, and popularity concentration (see Part 1).
"""
    (SECTION / "section1_part2_report.md").write_text(text, encoding="utf-8")


def run():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ratings, _, _ = load_clean_ratings(ROOT)
    targets = select_targets()
    LOG.info("Computing pairs for targets %s", targets.target_user_id.tolist())
    p = pair_statistics(ratings, targets.target_user_id)

    save_csv(p, "corating_overlap_statistics.csv")
    low, high, agree, pools = select_examples(p, targets)
    save_csv(low, "low_overlap_high_cosine_pairs.csv")
    save_csv(high, "high_overlap_user_pairs.csv")
    save_csv(agree, "high_agreement_low_relative_overlap.csv")
    cases, rel = relationship(p)
    save_csv(cases, "cosine_jaccard_relationship.csv")
    selected = pd.concat([low.assign(selection="low overlap, high cosine"),
                          high.assign(selection="large overlap"),
                          agree.assign(selection="high agreement, low relative overlap"),
                          cases.rename(columns={"case": "selection"})])
    save_csv(selected[PAIR + ["selection", "corated", "raw_cosine", "jaccard"]], "cosine_vs_jaccard.csv")
    save_csv(p[PAIR + ["corated", "raw_cosine", "jaccard", "overlap_group"]]
             .assign(documented_example=p.index.isin(low.index)), "cosine_vs_overlap_plot_data.csv")

    bins = overlap_bins(p)
    save_csv(bins, "cosine_by_overlap_bin.csv")
    path = running_cosine(ratings, high.iloc[0])
    steps = np.diff(path)
    exact = p[p.cosine_is_exactly_1 & (p.corated >= LOW_MIN)].sort_values(["jaccard", "candidate_user_id"])
    summary = {
        "seed": SEED, "targets": targets.to_dict("records"), "ratings_used": len(ratings),
        "pairs_overlap_ge_1": len(p),
        "candidates_with_zero_overlap_per_target": {
            int(t): int(ratings.user_id.nunique() - 1 - n) for t, n in p.groupby("target_user_id").size().items()},
        "groups": p.overlap_group.value_counts().to_dict(), "median_overlap": p.corated.median(),
        "max_overlap": p.corated.max(), **pools, "relationship": rel,
        "exact_1_pairs_overlap_ge_2": len(exact), "exact_1_lowest_jaccard": exact.iloc[0][
            PAIR + ["corated", "jaccard", "target_total", "candidate_total"]].to_dict(),
        "running_example": {"pair": [int(high.iloc[0][c]) for c in PAIR], "books": len(path),
                            "increases": int((steps > 1e-12).sum()), "decreases": int((steps < -1e-12).sum()),
                            "unchanged": int((np.abs(steps) <= 1e-12).sum())}}
    save_json(summary, STATS / "part2_summary.json")
    make_figures(p, low, high, bins, path,
                 [(low, "#dd8452", "Low overlap, high cosine"), (high, "#4c72b0", "Large overlap"),
                  (agree, "#55a868", "High agreement, low relative overlap")])
    write_report(ratings, dict(p=p, targets=targets, low=low, high=high, agree=agree, cases=cases,
                               bins=bins, s=summary))
    LOG.info("Part 2 complete")


if __name__ == "__main__":
    run()
