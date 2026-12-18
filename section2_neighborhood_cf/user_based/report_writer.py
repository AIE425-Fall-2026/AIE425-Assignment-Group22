# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Hussien Naser Mahdy
# Student ID: 223103491
"""Figures, worked examples and the report, all built from the experiment results.

Numbers come from the data; the interpretive wording was written for this split and these settings.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as c
from utils.data_split import load_data_split
from evaluation import PAIR
from prediction import predict
from utils.data_split import load_data_split

LABEL = {"raw_cosine": "Raw cosine", "mean_centered_cosine": "Mean-centered cosine", "pearson": "Pearson"}
MODE = {"user_list": "Fixed top-k list", "item_specific": "Item-specific top-k"}


def read(name):
    return pd.read_csv(c.OUT / name)


def table(frame, digits=2):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if pd.isna(v):
                return "n/a"
            return str(int(v)) if float(v).is_integer() and abs(v) >= 5 else f"{v:.{digits}f}"
        return LABEL.get(v, MODE.get(v, str(v)))
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.astype(object).itertuples(index=False)]
    return "\n".join(lines)


def save_example(frame, name):
    frame.to_csv(c.Q2 / name, index=False, float_format="%.10g")


def figures(sims):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(c.FIGURES / name, dpi=300)
        plt.close(fig)

    every = pd.concat(sims.values(), ignore_index=True)
    comp = every[every.n >= c.MIN_OVERLAP].sample(5000, random_state=c.SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, other in zip(axes, ["mean_centered_cosine", "pearson"]):
        ax.scatter(comp.raw_cosine, comp[other], s=8, alpha=0.3)
        ax.set(xlabel="Raw cosine", ylabel=LABEL[other], title=f"{LABEL[other]} vs. raw cosine")
    finish(fig, "similarity_comparison.png")

    ch = read("ranking_reversal_cases.csv")
    g = ch.groupby(["method_a", "method_b"])[["shared_neighbors", "same_position"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.shared_neighbors, 0.4, label="Shared neighbors (of 10)")
    ax.bar(x + 0.2, g.same_position, 0.4, label="Same rank position")
    ax.set_xticks(x, [f"{LABEL[a]}\nvs. {LABEL[b]}" for a, b in g.index])
    ax.set(ylabel="Mean count per target", title="Top-10 agreement between methods", ylim=(0, 10))
    ax.legend()
    finish(fig, "neighbor_ranking_changes.png")

    beta, ks = read("beta_validation_results.csv"), read("neighborhood_size_validation.csv")
    for data, xcol, column, ylabel, name in [
            (beta, "beta", "mae", "MAE (stars)", "beta_vs_mae.png"),
            (beta, "beta", "coverage_percent", "Coverage (%)", "beta_vs_coverage.png"),
            (ks, "k", "mae", "MAE (stars)", "k_vs_mae.png"),
            (ks, "k", "coverage_percent", "Coverage (%)", "k_vs_coverage.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, mode in zip(axes, c.MODES):
            for m in c.METHODS:
                d = data[(data["mode"] == mode) & (data.method == m)]
                xs = d[xcol].fillna(0).to_numpy()
                ax.plot(range(len(xs)), d[column], marker="o", label=LABEL[m])
                ax.set_xticks(range(len(xs)), ["none" if v == 0 else str(int(v)) for v in xs])
            ax.set(title=MODE[mode], xlabel="Discount threshold beta" if xcol == "beta" else "Neighborhood size k",
                   ylabel=ylabel)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Validation: {ylabel} by {xcol}")
        finish(fig, name)


def paired_beta_test(predictions):
    """Baseline vs selected beta (k=10) on the pairs BOTH could predict."""
    rows = []
    for (mode, m), g in predictions.groupby(["mode", "method"], sort=False):
        a = g[g.configuration == "baseline"].set_index(PAIR)
        b = g[g.configuration == "selected_beta_k10"].set_index(PAIR)
        both = a.prediction.notna() & b.prediction.reindex(a.index).notna()
        ea = (a.rating - a.prediction)[both]
        eb = (b.rating - b.prediction).reindex(a.index)[both]
        rows.append({"mode": mode, "method": m, "shared pairs": int(both.sum()),
                     "MAE before": ea.abs().mean(), "MAE after": eb.abs().mean(),
                     "RMSE before": np.sqrt((ea ** 2).mean()), "RMSE after": np.sqrt((eb ** 2).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(c.OUT / "beta_test_paired.csv", index=False)
    return out


def build_outputs(val, beta_frames, k_frames, targets, best_beta, best_k):
    train = load_data_split()[0]
    ratings = {}

    def of(user):
        if user not in ratings:
            r = train[train.user_id == user]
            ratings[user] = r.set_index("book_id").rating
        return ratings[user]

    means, sims = val.means, val.sims
    info = json.loads((c.OUT / "experiment_info.json").read_text())
    cohort = read("target_users.csv")
    figures(sims)

    # ---- ranking reversals: five targets and two worked cases
    changes = read("ranking_reversal_cases.csv")
    rp = changes[(changes.method_a == "raw_cosine") & (changes.method_b == "pearson")]
    five = rp.sort_values(["shared_neighbors", "target_id"]).head(5)
    save_example(five, "five_reversal_cases.csv")

    detail = []
    for u in five.target_id.head(2):
        firsts = []
        for m in c.METHODS:
            v = int(val.ranked(u, m, None).neighbor_id.iloc[0])
            if v not in firsts:
                firsts.append(v)
        blocks = [f"#### Target {u} (training mean {means[u]:.4f})"]
        summary = []
        for v in firsts:
            both = pd.concat([of(u), of(v)], axis=1, join="inner").sort_index()
            both.columns = ["r_u", "r_v"]
            d = both.reset_index()
            d["r_u - mean_u"] = d.r_u - means[u]
            d["r_v - mean_v"] = d.r_v - means[v]
            d["r_u - common mean"] = d.r_u - d.r_u.mean()
            d["r_v - common mean"] = d.r_v - d.r_v.mean()
            save_example(d.assign(target_id=u, neighbor_id=v), f"reversal_target{u}_neighbor{v}.csv")
            row = sims[u].set_index("neighbor_id").loc[v]
            line = {"neighbor": v, "neighbor mean": means[v], "common": int(row.n)}
            for m in c.METHODS:
                order = list(val.ranked(u, m, None).neighbor_id)
                line[LABEL[m]] = row[m]
                line[f"rank ({LABEL[m]})"] = str(order.index(v) + 1) if v in order else "not eligible"
            summary.append(line)
            blocks.append(f"Neighbor {v}: ratings on common books\n\n{table(d, 4)}")
        blocks.append(table(pd.DataFrame(summary), 4))
        detail.append("\n\n".join(blocks))

    comp_pearson_undefined = np.mean([val.ranked(u, "mean_centered_cosine", None).head(10).pearson.isna().mean()
                                      for u in targets])

    # ---- Q2.1
    allsims = pd.concat([s.assign(target_id=u) for u, s in sims.items()])
    q1 = allsims[(allsims.n >= 3) & (allsims.raw_cosine >= 0.95) & (allsims.pearson <= -0.7)]
    ex1 = q1.sort_values(["n", "pearson", "neighbor_id"], ascending=[False, True, True]).iloc[0]
    u1, v1 = int(ex1.target_id), int(ex1.neighbor_id)
    e1 = pd.concat([of(u1), of(v1)], axis=1, join="inner").sort_index()
    e1.columns = [f"user {u1}", f"user {v1}"]
    save_example(e1.reset_index(), "q2_1.csv")

    # ---- Q2.2 (validation, k=10, no discount, item-specific so both always predict)
    raw = beta_frames[("item_specific", "raw_cosine", "None")]
    cen = beta_frames[("item_specific", "mean_centered_cosine", "None")]
    cmpf = raw[PAIR + ["rating"]].assign(raw=raw.prediction, centered=cen.prediction).dropna()
    cmpf["err_raw"], cmpf["err_centered"] = (cmpf.rating - cmpf.raw).abs(), (cmpf.rating - cmpf.centered).abs()
    worse = cmpf.assign(gap=cmpf.err_centered - cmpf.err_raw).sort_values(["gap"] + PAIR, ascending=[False, True, True])
    save_example(worse[worse.gap > 0], "q2_2_centering_worse.csv")
    w = worse.iloc[0]
    per_user = cmpf.groupby("user_id")[["err_raw", "err_centered"]].mean()

    # ---- Q2.3: same prediction, different ordering (fixed lists, k=10)
    q3 = None
    for u, req in val.requests.groupby("user_id"):
        out = {}
        for m in ["mean_centered_cosine", "pearson", "raw_cosine"]:
            out[m] = predict(val.ranked(u, m, c.BETAS[1]), val.evidence[u], req.book_id.to_numpy(), m, 10,
                             "user_list", means[u])
        for a, b in [("mean_centered_cosine", "pearson")]:
            la = list(val.ranked(u, a, c.BETAS[1]).head(10).neighbor_id)
            lb = list(val.ranked(u, b, c.BETAS[1]).head(10).neighbor_id)
            for i, book in enumerate(req.book_id):
                pa, pb = out[a][0][i], out[b][0][i]
                if q3 is None and out[a][1][i] == 1 and out[b][1][i] == 1 and np.isclose(pa, pb) and la != lb:
                    ev = val.evidence[u]
                    ev = ev[ev.book_id == book]
                    va, vb = ev[ev.user_id.isin(la)], ev[ev.user_id.isin(lb)]
                    x, y = int(va.user_id.iloc[0]), int(vb.user_id.iloc[0])
                    if x == y and la.index(x) != lb.index(x):
                        s = sims[u].set_index("neighbor_id").loc[x]
                        q3 = dict(u=u, book=int(book), v=x, ra=la.index(x) + 1, rb=lb.index(x) + 1,
                                  sa=s[a], sb=s[b], n=int(s.n), pred=pa, r=int(va.rating.iloc[0]), mv=means[x])
    if q3:
        save_example(pd.DataFrame([q3]), "q2_3.csv")
        q3_text = (f"**Real example** (beta = {c.BETAS[1]}, fixed top-10 lists): target {q3['u']}, book {q3['book']}. "
                   f"Neighbor {q3['v']} ({q3['n']} common books) is ranked {q3['ra']} by mean-centered cosine "
                   f"(similarity {q3['sa']:.4f}) and {q3['rb']} by Pearson ({q3['sb']:.4f}), and is the only listed "
                   f"neighbor who rated the book in both lists. Both methods predict "
                   f"{means[q3['u']]:.4f} + ({q3['r']} - {q3['mv']:.4f}) = {q3['pred']:.4f} (before any clipping).")
    else:
        q3_text = "No example with a single shared contributor occurred in the validation requests."

    # ---- discounting examples (validation, fixed lists, k=10, Pearson)
    m = "pearson"
    b = best_beta["user_list", m]
    before, after = beta_frames[("user_list", m, "None")], beta_frames[("user_list", m, str(b))]
    d = before[PAIR + ["rating"]].assign(before=before.prediction, after=after.prediction).dropna()
    d["gain"] = (d.rating - d.before).abs() - (d.rating - d.after).abs()
    good = d[d.gain > 0].sort_values(["gain"] + PAIR, ascending=[False, True, True]).drop_duplicates("user_id").head(2)
    bad = d[d.gain < 0].sort_values(["gain"] + PAIR).drop_duplicates("user_id").head(2)
    examples, cards = pd.concat([good.assign(effect="improves"), bad.assign(effect="worsens")]), []
    for i, ex in enumerate(examples.itertuples(), 1):
        u, book = int(ex.user_id), int(ex.book_id)
        old, new = val.ranked(u, m, None).head(10), val.ranked(u, m, b).head(10)
        ev = val.evidence[u]
        ev = ev[ev.book_id == book]
        rows = []
        for label, lst in [("before", old), ("after", new)]:
            j = lst.merge(ev, left_on="neighbor_id", right_on="user_id")
            for r in j.itertuples():
                rows.append({"list": label, "neighbor": int(r.neighbor_id), "common": int(r.n),
                             "original sim.": r.similarity, "DS": r.similarity * min(r.n / b, 1),
                             "rating of book": int(r.rating), "neighbor mean": means[r.neighbor_id]})
        rows = pd.DataFrame(rows)
        save_example(rows.assign(target_id=u, book_id=book, beta=b), f"discount_example_{i}.csv")
        kept = len(set(old.neighbor_id) & set(new.neighbor_id))
        cards.append(f"**Example {i} (discounting {ex.effect}):** target {u}, book {book}, beta = {b}. "
                     f"{10 - kept} of 10 neighbors replaced. Actual {int(ex.rating)}, before {ex.before:.2f}, "
                     f"after {ex.after:.2f}. Contributing neighbors:\n\n{table(rows, 4)}")
    save_example(examples, "discount_examples_summary.csv")

    # ---- negative similarity (Q2.4)
    beta4 = 20
    neg = allsims[(allsims.pearson < -0.3) & (allsims.pearson > -0.95) & (allsims.n >= 3) & (allsims.n < beta4)]
    neg = neg.sort_values(["n", "pearson", "neighbor_id"]).groupby("target_id").head(1)
    a1 = neg.sort_values(["pearson", "neighbor_id"]).iloc[0]
    pool = allsims[(allsims.target_id == a1.target_id) & (allsims.pearson < 0) & (allsims.pearson > a1.pearson)
                   & (allsims.pearson * np.minimum(allsims.n / beta4, 1) < a1.pearson * a1.n / beta4)]
    a2 = pool.sort_values(["n", "neighbor_id"], ascending=[False, True]).iloc[0]
    negt = pd.DataFrame([{"neighbor": int(a.neighbor_id), "common": int(a.n), "Pearson": a.pearson,
                          f"DS (beta={beta4})": a.pearson * min(a.n / beta4, 1)} for a in (a1, a2)])
    save_example(negt.assign(target_id=int(a1.target_id)), "q2_4_negative.csv")

    # ---- coverage lost through discounting (Q2.5)
    lost = []
    for meth in c.METHODS:
        base = beta_frames[("user_list", meth, "None")]
        for beta in c.BETAS:
            new = beta_frames[("user_list", meth, str(beta))]
            lost.append({"method": meth, "beta": beta,
                         "predictions lost": int((base.prediction.notna() & new.prediction.isna()).sum()),
                         "predictions gained": int((base.prediction.isna() & new.prediction.notna()).sum())})
    lost = pd.DataFrame(lost)
    save_example(lost, "q2_5_coverage_changes.csv")

    # ---- Q2.7
    q7 = None
    for u in targets:
        new = val.ranked(u, "pearson", 20).head(10)
        for hi in new.itertuples():
            lower = sims[u][(sims[u].pearson > hi.similarity + 0.05) & (sims[u].n <= 3)]
            if len(lower) and 10 <= hi.n:
                lo = lower.sort_values(["pearson", "neighbor_id"], ascending=[False, True]).iloc[0]
                q7 = pd.DataFrame([
                    {"neighbor": int(lo.neighbor_id), "common": int(lo.n), "Pearson": lo.pearson,
                     "DS (beta=20)": lo.pearson * lo.n / 20},
                    {"neighbor": int(hi.neighbor_id), "common": int(hi.n), "Pearson": hi.similarity,
                     "DS (beta=20)": hi.weight}])
                q7_user = u
                break
        if q7 is not None:
            break
    save_example(q7.assign(target_id=q7_user), "q2_7.csv")
    s1, s2 = q7.Pearson
    d1, d2 = q7["DS (beta=20)"]

    # ---- neighborhood size
    ue = read("user_level_errors.csv")
    wide = ue.pivot_table(index=["mode", "method", "user_id"], columns="k", values="mae")
    counts = []
    for (mode, meth), g in wide.groupby(level=[0, 1], sort=False):
        counts.append({"mode": mode, "method": meth, "users compared": len(g),
                       **{f"worse {a} to {z}": int((g[z] > g[a] + 1e-12).sum()) for a, z in [(5, 10), (10, 20), (20, 40), (5, 40)]}})
    counts = pd.DataFrame(counts)
    mode_best = ("item_specific", "pearson")
    g = wide.loc[mode_best]
    examples_k = g.assign(change=g[40] - g[5]).sort_values("change", ascending=False).head(5).reset_index()
    pairs_n = ue[(ue["mode"] == mode_best[0]) & (ue.method == mode_best[1]) & (ue.k == 5)].set_index("user_id").pairs
    examples_k.insert(1, "pairs", examples_k.user_id.map(pairs_n))
    examples_k.columns = ["user", "pairs", "MAE k=5", "MAE k=10", "MAE k=20", "MAE k=40", "change 5 to 40"]
    save_example(examples_k, "k_worsening_users.csv")

    # ---- report tables
    def results(frame, extra):
        cols = ["mode", "method"] + extra + ["requested", "successful", "failed", "coverage_percent",
                                            "mae", "rmse", "common_pairs", "common_mae", "common_rmse"]
        if "beta" in cols:
            frame = frame.assign(beta=["none" if pd.isna(b) or b == 0 else str(int(b)) for b in frame.beta])
        return table(frame[cols].rename(columns={"coverage_percent": "coverage %"}))

    beta_v, k_v = read("beta_validation_results.csv"), read("neighborhood_size_validation.csv")
    test_b, test_k, base = read("beta_test_results.csv"), read("neighborhood_size_test.csv"), read("baseline_metrics.csv")
    preds = read("prediction_results.csv")
    paired = paired_beta_test(preds)
    ref = read("reference_user_mean_test.csv").iloc[0]
    selection = read("validation_selection.csv")
    repl = read("neighbor_replacement.csv").groupby(["method", "beta"], sort=False).percent_replaced.mean().reset_index()
    evidence = read("evidence_by_k.csv")
    shared = changes.groupby(["method_a", "method_b"], sort=False)[["shared_neighbors", "same_position", "replaced"]].mean().reset_index()

    def test_row(mode, meth, conf):
        return test_k[(test_k["mode"] == mode) & (test_k.method == meth) & (test_k.configuration == conf)].iloc[0]
    best = test_row(*mode_best, "selected_beta_and_k")
    ulist = test_row("user_list", "pearson", "selected_beta_and_k")
    bb, bk = best_beta[mode_best], best_k[mode_best]
    ov = info["overlap_percent_at_least"]

    pr = pd.read_csv(c.OUT / "prediction_results.csv")
    pr = pr[(pr["mode"] == "user_list") & (pr.method == "pearson")
            & (pr.configuration == "selected_beta_and_k")].dropna(subset=["prediction"])
    fit = pd.concat(load_data_split()[:2])
    mean_error = pr.rating - pr.user_id.map(fit.groupby("user_id").rating.mean())
    cf_error = pr.rating - pr.prediction
    user_mean_note = "\n".join(
        [f"| predictor ({len(pr):,} pairs) | MAE | RMSE |", "|---|---|---|"]
        + [f"| {n} | {e.abs().mean():.4f} | {(e ** 2).mean() ** 0.5:.4f} |"
           for n, e in [("Pearson neighborhood", cf_error), ("target user's mean rating", mean_error)]]
    ) + "\n\nThe neighborhood method is only modestly better on MAE and barely better on RMSE."
    text = f"""# AIE425 Section 2, Part 1: User-Based Collaborative Filtering

## 1. Objective and experimental setup
Examine how rating bias, similarity measure, neighborhood size and significance weighting affect user-based rating prediction. Similarities and means are computed on **training** data; beta, k and the method are selected on **validation**; the selected settings are then refitted on train + validation and evaluated on **test**. Nothing was tuned on test data.

**Two readings of "top-k neighbors" are reported:**

- **Fixed top-k list (primary, the literal reading):** each target has one list of k positive neighbors; only those who rated the item contribute.
- **Item-specific top-k (sensitivity):** the k most similar positive neighbors *among those who rated the item*, the usual textbook peer group P_u(i).

Please confirm with the course which definition is intended.

## 2. Dataset and saved split
Goodbooks-10k, using the Section 1 split (seed {c.SEED}), loaded with `load_data_split()` and checked against its stored hashes: train {info['train']:,}, validation {info['validation']:,}, test {info['test']:,}. No new split was made.

## 3. Target users
Eligible: at least {c.MIN_TRAIN_RATINGS} training and {c.MIN_TEST_RATINGS} test ratings ({info['eligible_users']:,} users). Activity groups are terciles of **training** counts: low <= {info['low_max']:.0f}, medium <= {info['medium_max']:.0f}, high above. {c.USERS_PER_GROUP} users per group were sampled (seed {c.SEED}): {info['targets']} targets. Test counts were used only for eligibility. These are relative groups; "low" users are not cold-start users. Validation requests: {info['validation_requests']:,}; test requests: {info['test_requests']:,}.

{table(cohort.groupby('activity_group', sort=False).agg(users=('user_id', 'size'), min_train=('train_ratings', 'min'), max_train=('train_ratings', 'max'), mean_test=('test_ratings', 'mean')).reset_index())}

Full list: `outputs/target_users.csv`.

## 4. Similarity definitions
I is the set of books rated by both u and v.

- **Raw cosine:** sum(r_ui r_vi) / sqrt(sum r_ui^2 x sum r_vi^2), sums over I.
- **Mean-centered cosine:** the same formula on (r_ui - mean_u) and (r_vi - mean_v), where each mean is over **all** the user's training ratings; sums over I.
- **Pearson:** the same formula, but each mean is over the ratings **in I only**.

A similarity is undefined (never set to 0) if |I| < {c.MIN_OVERLAP} or either sum of squares is zero. Only defined, positive similarities are eligible, and the target is never its own neighbor. Ties are ordered by larger |I|, then smaller user ID. Missing ratings are never used.

Overlap between targets and candidates sharing at least one book: median {info['overlap_median']:.0f}, maximum {info['overlap_max']}. Share with at least 2 / 5 / 10 / 20 / 40 common books: {ov['2']:.2f}% / {ov['5']:.2f}% / {ov['10']:.2f}% / {ov['20']:.4f}% / {ov['40']:.6f}%.

## 5. Similarity comparison and ranking reversals
Mean agreement between top-10 lists over the {info['targets']} targets:

{table(shared)}

![Similarities](../figures/similarity_comparison.png)

The scatter (5,000 candidate pairs sampled with the seed; undefined values omitted) shows that high raw cosine accompanies almost any value, positive or negative, of the two centered measures.

![Ranking](../figures/neighbor_ranking_changes.png)

Mean-centered cosine and Pearson lists differ most. On average {100 * comp_pearson_undefined:.1f}% of the mean-centered top-10 neighbors have **undefined** Pearson correlation: ratings on the common books are constant for at least one user, so there is no variance around the common mean, although deviations from the overall mean still give a cosine near 1. Pearson's top-10 are exact or near-exact 1.0 values on small overlaps.

Five cases (raw cosine vs. Pearson, fewest shared neighbors):

{table(five[['target_id', 'shared_neighbors', 'replaced', 'first_neighbor_a', 'first_neighbor_b']].rename(columns={'first_neighbor_a': 'first (raw)', 'first_neighbor_b': 'first (Pearson)'}).astype(int))}

All lists: `outputs/neighbor_rankings.csv`; per-target comparisons: `outputs/ranking_reversal_cases.csv`.

### Two worked cases
The tables show each method's first neighbor, with both kinds of centering.

""" + "\n\n".join(detail) + f"""

## 6. Prediction method
- Raw cosine: prediction = sum(s_uv r_vi) / sum(|s_uv|).
- Mean-centered cosine and Pearson: mean_u + sum(s_uv (r_vi - mean_v)) / sum(|s_uv|).

Sums run over selected neighbors who rated item i. With no such neighbor the prediction is unavailable. All predictions are clipped to [1, 5], the rating scale. The assignment images give no separate equation for Pearson, so the standard mean-centered form is used.

## 7. MAE, RMSE and coverage (test, k = {c.BASE_K}, no discount)
"common" columns use only the pairs all three methods could predict within the same mode.

{results(base, [])}

For reference, predicting each target's own mean gives MAE {ref.mae:.2f}, RMSE {ref.rmse:.2f} at 100% coverage. With fixed lists at k = 10 and no discount, coverage is low and overall errors are **not better** than this simple reference. Methods have different coverage, so compare the common-pair columns as well as overall errors.

## 8. Questions Q2.1-Q2.3
### Q2.1 Can raw cosine similarity be close to +1 while Pearson correlation is strongly negative? Identify or construct a valid example and explain the mathematical reason.
**Yes.** Real training example, users {u1} and {v1}, {int(ex1.n)} common books:

{table(e1.reset_index())}

Raw cosine = **{ex1.raw_cosine:.4f}**, Pearson = **{ex1.pearson:.4f}**. Raw cosine measures the angle between all-positive vectors, which stays small whenever both use positive numbers. Pearson first subtracts the common-book means, leaving only whether the ratings move together, and here they move in opposite directions. {len(q1):,} target-candidate pairs satisfy raw >= 0.95 and Pearson <= -0.7 with at least 3 common books.

### Q2.2 Does mean-centering always improve prediction accuracy? Identify a case in which it does not and explain the possible reasons.
**No.** Validation, item-specific, k = 10: target {int(w.user_id)}, book {int(w.book_id)}, actual {int(w.rating)}. Raw cosine predicts {w.raw:.2f} (error {w.err_raw:.2f}); mean-centered cosine predicts {w.centered:.2f} (error {w.err_centered:.2f}).

Mean-centered error is larger on {int((cmpf.err_centered > cmpf.err_raw).sum()):,} of {len(cmpf):,} predictions, and {int((per_user.err_centered > per_user.err_raw).sum())} of {len(per_user)} users have a higher MAE with it. Overall it is still better here ({cmpf.err_centered.mean():.2f} vs. {cmpf.err_raw.mean():.2f}). Possible reasons (not tested separately): the target's mean can pull the prediction away from an unusual rating; the two methods choose different neighbors; and means or deviations estimated from little overlap are noisy.

### Q2.3 Can changing the similarity measure alter neighbor ranking without changing the predicted rating? Explain the circumstances under which this can occur.
**Yes**, when the ranking change does not alter the weighted average: (1) only one selected neighbor rated the item, so s/|s| = 1; (2) all contributors have the same deviation; or (3) the changed neighbors did not rate the item. This holds between methods using the same prediction formula.

{q3_text}

## 9. Discount factor methodology
The assignment images name a discount score (DS) without giving its formula, and no course material was available, so the standard significance weighting is used:

**DS = similarity x min(common books / beta, 1)**

DS replaces the similarity both for ranking and as the prediction weight. beta = {c.BETAS} was tested. Only {ov['20']:.2f}% of pairs share 20 or more books and {ov['40']:.4f}% share 40 or more, so beta = 40 discounts almost every pair and is hardly meaningful as a "sufficient overlap" threshold.

## 10. Results for beta = 5, 10, 20, 40
### Validation (k = 10)
{results(beta_v.fillna({'beta': 0}), ['beta'])}

"none" means no discounting. Common pairs are those predicted by every setting in the table.

![MAE](../figures/beta_vs_mae.png)

With item-specific neighbors, discounting helps the two centered methods and slightly hurts raw cosine. With fixed lists, overall MAE and RMSE move unevenly because the set of predictable pairs changes.

![Coverage](../figures/beta_vs_coverage.png)

With fixed lists, coverage generally **rises** with beta: neighbors with larger overlap enter the lists and they have rated more books. Item-specific coverage is unaffected.

**Selection rule:** among beta in {c.BETAS} with coverage at least 95% of the best of them, choose the lowest RMSE on their common validation pairs.

{table(selection.rename(columns={'best_beta': 'beta', 'best_k': 'k', 'best_method_in_mode': 'best in mode'}))}

### Test (after selection)
In test tables, "common" means pairs predicted by all three methods for the same mode and configuration.

{results(test_b.fillna({'beta': 0}), ['configuration', 'beta'])}

Before and after on **identical** test pairs:

{table(paired)}

The paired table is the fair comparison. A selected beta can raise overall error on test while also raising coverage.

## 11. Neighbor replacement
Mean percentage of the original top-10 replaced:

{table(repl.rename(columns={'percent_replaced': '% replaced'}))}

At beta = 5 Pearson and raw cosine lists barely change, since their tied 1.0 neighbors were already ordered by overlap, while mean-centered cosine lists change noticeably. From beta = 10, most neighbors are replaced for all three. Per target: `outputs/neighbor_replacement.csv`.

### Examples where discounting helps and hurts
Validation requests, Pearson, fixed lists, largest changes (one per user). These are chosen to illustrate extremes, not typical behavior.

""" + "\n\n".join(cards) + f"""

## 12. Negative, zero and undefined similarities
- **Neighbor selection:** only DS > 0 is kept. Negative and zero values are excluded; they are never made positive.
- **Undefined** (too little overlap or zero variance): kept as missing, never converted to zero, and excluded.
- **Prediction:** excluded neighbors contribute nothing. Without any contributor, the prediction is reported as unavailable.
- **Discounting** multiplies by a positive factor, so signs never change and no excluded neighbor becomes eligible.

## 13. Questions Q2.4-Q2.7
### Q2.4 Can discounting reduce the absolute value of a negative similarity while increasing its numerical value? Explain the effect on neighbor ranking.
**Yes.** For s < 0 and factor 0 < f < 1: |fs| = f|s| < |s|, and fs > s. Real values for target {int(a1.target_id)}:

{table(negt, 4)}

The first neighbor has the lower (more negative) original value, but after discounting its value is higher than the second's, so their order among negative neighbors **reverses**. It still ranks below every positive neighbor and is excluded from positive-only selection, so predictions here do not change.

### Q2.5 Why might a larger value of beta reduce prediction coverage even if it improves the reliability of selected neighbors?
In a fixed list, a larger beta can promote neighbors with more common books **with the target** who have not rated the particular **target item**. Reliability of a similarity and availability of a rating are different things. Changes against no discounting:

{table(lost)}

So predictions are indeed lost, although in this experiment more are usually gained and net coverage rises. Under item-specific selection a positive discount never changes eligibility, so coverage cannot fall.

### Q2.6 Is it possible for the optimal beta to differ between cosine similarity and Pearson correlation? Explain why.
**Yes.** The measures have different distributions at small overlap, so the same shrinkage reorders their neighbors differently. Validation selections: fixed lists, raw cosine {best_beta['user_list', 'raw_cosine']} and Pearson {best_beta['user_list', 'pearson']}; item-specific, raw cosine {best_beta['item_specific', 'raw_cosine']} and Pearson {best_beta['item_specific', 'pearson']}. The differences between neighboring beta values are often small, and these come from {info['targets']} users, so they are not precise optima.

### Q2.7 Can a neighbor with lower original similarity become more influential after discounting? Demonstrate using a numerical example.
**Yes.** Target {q7_user}:

{table(q7, 4)}

Originally {s1:.4f} > {s2:.4f}. After discounting {d1:.4f} < {d2:.4f}, so the second neighbor ranks higher and receives more weight when both rated the item.

## 14. Neighborhood size (k = 5, 10, 20, 40)
Each method uses its selected beta.

### Validation
{results(k_v, ['k', 'beta'])}

"common" uses pairs predicted at every k (and every method and mode in this table).

![k MAE](../figures/k_vs_mae.png)

Larger k generally lowers error, with smaller gains at the upper end.

![k coverage](../figures/k_vs_coverage.png)

With fixed lists, coverage rises strongly with k; item-specific coverage is already near 100% at k = 5.

### Do more neighbors give more evidence?
{table(evidence)}

Not always. In fixed lists, the last column shows that doubling k adds **no new rater** for a large share of requests. In item-specific mode it almost always does, except where few positive neighbors rated the item. More raters also means including weaker similarities.

### Test (selected settings)
{results(test_k.fillna({'beta': 0}), ['configuration', 'beta', 'k'])}

## 15. Users for whom a larger k is worse
Per-user MAE on pairs predicted at every k. Number of users whose MAE rises:

{table(counts)}

Largest increases for the best configuration (item-specific Pearson, validation):

{table(examples_k)}

Each user has few pairs, so individual changes are noisy. All values: `outputs/user_level_errors.csv`.

### Recommendation
Use **k = {bk}** (item-specific, Pearson, beta = {bb}): it gave the best validation trade-off under the rule, with near-complete coverage. Gains from 20 to 40 are small, so **k = 20 is a reasonable cheaper choice**. Computing similarities dominates the cost and is the same for every k; larger k adds a little prediction work but includes less similar neighbors. k = 40 and beta = 40 lie at the edge of the tested grids, so better values may exist outside them.

## 16. Question Q2.8
### Q2.8 Can discounting reduce the absolute value of a negative similarity while increasing its numerical value? Explain the effect on neighbor ranking.
*Note: in the supplied assignment image, Q2.8 repeats Q2.4 word for word, although it sits under the neighborhood-size case study. Please check this with the instructor.*

**Yes**, as shown in Q2.4: for example {a1.pearson:.4f} becomes {a1.pearson * a1.n / beta4:.4f} with beta = {beta4}. In relation to neighborhood size: with positive-only selection, a discounted negative neighbor stays excluded for **every** k. A larger k therefore never admits it, even if fewer than k positive neighbors exist. If negative neighbors were allowed, their order could change and they could enter a large enough neighborhood with a smaller weight; that variant was not tested.

## 17. Findings and limitations
**Findings**

- The similarity measure changes neighbor identities greatly; high similarities on tiny or constant overlaps are common.
- Fixed top-10 lists give low coverage (about {base[base['mode'] == 'user_list'].coverage_percent.min():.0f}-{base[base['mode'] == 'user_list'].coverage_percent.max():.0f}% on test).
- Validation-selected overall (the coverage rule excludes fixed lists): **item-specific Pearson, beta = {bb}, k = {bk}**; test MAE {best.mae:.4f}, RMSE {best.rmse:.4f}, coverage {best.coverage_percent:.2f}%.
- Best fixed-list setting: Pearson, beta = {best_beta['user_list', 'pearson']}, k = {best_k['user_list', 'pearson']}; test MAE {ulist.mae:.4f}, RMSE {ulist.rmse:.4f}, coverage {ulist.coverage_percent:.2f}%.
- Item-specific mean-centered cosine had slightly lower test error than the selected Pearson setting; the selection was not changed, since it was fixed on validation.

**Limitations**

- {info['targets']} sampled users; small differences may not be significant and no significance test was run.
- The DS formula and the neighbor definition are assumptions to confirm.
- Minimum overlap of {c.MIN_OVERLAP} allows unstable similarities before discounting.
- The split is random, not chronological.
- Predictions cover only these users and only popular books.
- **The selection rule matters.** The 95% coverage requirement can exclude a beta with much lower common-pair error (for raw cosine with fixed lists, compare beta = 5 and 20 in section 10). Fixed-list beta comparisons also rest on few common pairs.

**Comparison with a simple predictor on identical test pairs** (fixed-list Pearson, selected beta and k)

{user_mean_note}
"""
    (c.REPORT / "section2_part1_report.md").write_text(text, encoding="utf-8")
