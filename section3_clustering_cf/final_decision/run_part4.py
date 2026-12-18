# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Group 22 (Shared Work)
# Contributor: Hazem Mohamed Aboelrous - 223105573
# Contributor: Ahmed Nabil Hasan - 223103503
# Contributor: Hussien Naser Mahdy - 223103491
"""Section 3, Part 4. Reads saved outputs only (runs no experiment except a seeded bootstrap):

    python section3_clustering_cf/final_decision/run_part4.py
"""
import json

import pandas as pd

import settings as s
import final_comparison as fc
import recommendation_analysis as ra


def main():
    s.FIGURES.mkdir(parents=True, exist_ok=True)
    table = fc.build()
    table.to_csv(s.OUT / "final_method_comparison.csv", index=False, float_format="%.10g")
    res = ra.analyse(table)
    (s.OUT / "final_recommendation.json").write_text(json.dumps({
        "recommended_configuration": res["chosen_method"],
        "recommended_key": res["chosen_key"],
        "specification": {"similarity": "mean-centered cosine", "beta": 40, "k_max_neighbors": 40, "neighbourhood": "item-specific", "candidates": "all training users"}
        if res["chosen_key"] == "global" else {"see": "final_method_comparison.csv"},
        "decision_rule": ("1) eligibility: test coverage >= 99% on the system's own cohort; 2) drop systems dominated on test common-pair RMSE and measured online time; "
                          "3) among the remaining, a cheaper system replaces the most accurate one only if its RMSE and MAE increases have 95% user-bootstrap intervals that include zero; 4) cheapest of the qualified systems."),
        "analysis": res}, indent=2, default=lambda o: o if not hasattr(o, "item") else o.item()), encoding="utf-8")
    import report_part4
    report_part4.main()
    print("recommended:", res["chosen_method"])


if __name__ == "__main__":
    main()
