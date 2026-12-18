# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Hazem Mohamed Aboelrous - 223105573
# Ahmed Nabil Hasan - 223103503
# Hussien Naser Mahdy - 223103491
"""Test metrics for EVERY beta (required "for each threshold"). Reporting only.

beta and k were already selected on validation and are not changed by anything here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (subfolder imports)

import pandas as pd

import config as c
import part1_user_based_cf as p1
import part2_item_based_cf as p2
from evaluation import metrics
from item_discounting import ranked_similar_items
from item_similarity import Ratings, item_similarities
from utils.data_split import load_data_split

BETAS = [None] + c.BETAS


def main():
    train, validation, test = load_data_split()
    targets = pd.read_csv(c.OUT / "target_users.csv").user_id.tolist()
    user = p1.Experiment(pd.concat([train, validation], ignore_index=True), test, targets)
    rows = []
    for mode in c.MODES:
        for method in c.METHODS:
            for beta in BETAS:
                rows.append({"neighborhood": mode, "similarity": method, "beta": beta or "none", "k": c.BASE_K,
                             **metrics(user.run(method, beta, c.BASE_K, mode))})
    data = Ratings(train)
    items = pd.read_csv(c.OUT / "target_items.csv")
    requests = p2.requests_for(test, items)
    sims = {i: item_similarities(data, i) for i in items.book_id}
    for beta in BETAS:
        ranked = {(i, beta): ranked_similar_items(sims[i], beta) for i in items.book_id}
        rows.append({"neighborhood": "item_fixed_top10", "similarity": "adjusted_cosine", "beta": beta or "none",
                     "k": 10, **metrics(p2.run_item(data, requests, ranked, beta, 10, "fixed_list"))})
    out = pd.DataFrame(rows)

    # the previously saved values must be reproduced exactly
    old = pd.read_csv(c.OUT / "beta_test_results.csv")
    sel = pd.read_csv(c.OUT / "validation_selection.csv")
    checked = 0
    for s in sel.itertuples():
        for name, beta in [("baseline", "none"), ("selected_beta_k10", s.best_beta)]:
            a = old[(old["mode"] == s.mode) & (old.method == s.method) & (old.configuration == name)].iloc[0]
            b = out[(out.neighborhood == s.mode) & (out.similarity == s.method) & (out.beta == beta)].iloc[0]
            assert abs(a.mae - b.mae) < 1e-8 and abs(a.rmse - b.rmse) < 1e-8
            checked += 1
    out.to_csv(c.OUT / "beta_test_all_thresholds.csv", index=False, float_format="%.10g")
    print(out.to_string(index=False))
    print("reproduced saved values:", checked)


if __name__ == "__main__":
    main()
