# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Group 22 (Shared Work)
# Contributor: Hazem Mohamed Aboelrous - 223105573
# Contributor: Ahmed Nabil Hasan - 223103503
# Contributor: Hussien Naser Mahdy - 223103491
"""Part 4, Task 2: evidence and decision rule (code-executed, saved to final_recommendation.json)."""
import numpy as np
import pandas as pd

import settings as s
from paired_stats import paired_bootstrap


def analyse(table):
    preds = pd.read_csv(s.PART2 / "final_predictions_test.csv")
    f = {k: preds[preds.system == k] for k in ["global", "strict K=5", "relaxed L=10"]}
    stats = {"global_to_strict": paired_bootstrap(f["global"], f["strict K=5"]),
             "global_to_relaxed": paired_bootstrap(f["global"], f["relaxed L=10"]),
             "strict_to_relaxed": paired_bootstrap(f["strict K=5"], f["relaxed L=10"])}
    t = table.set_index("method")
    names = {"global": "Global user-based CF", "strict": "Strict clustering-based user CF", "relaxed": "Boundary-relaxed clustering-based user CF", "item": "Global item-based CF"}
    four = {k: t.loc[v] for k, v in names.items()}
    # 1. eligibility: coverage floor on each system's own cohort (test)
    eligible = {k: bool(r.test_coverage_percent >= s.COVERAGE_FLOOR_PERCENT) for k, r in four.items()}
    # 2. dominance among eligible systems on common-pair RMSE (test) and measured online time
    cand = [k for k in ("global", "strict", "relaxed") if eligible[k]]
    dominated = {}
    for k in cand:
        dominated[k] = [o for o in cand if o != k and four[o].test_rmse_common <= four[k].test_rmse_common
                        and four[o].measured_online_seconds_60_users_test <= four[k].measured_online_seconds_60_users_test]
    front = [k for k in cand if not dominated[k]]
    # 3. best accuracy among non-dominated; a cheaper system qualifies only if its accuracy loss is not statistically supported
    best = min(front, key=lambda k: four[k].test_rmse_common)
    pair_key = {"strict": "global_to_strict", "relaxed": "global_to_relaxed"}
    qualified = [best]
    for k in front:
        if k == best:
            continue
        st = stats[pair_key[k]] if best == "global" and k in pair_key else None
        if st is not None and not st["interval_excludes_zero_rmse"] and not st["interval_excludes_zero_mae"]:
            qualified.append(k)
    chosen = min(qualified, key=lambda k: four[k].measured_online_seconds_60_users_test)
    return {"names": names, "eligible": eligible, "dominated_by": dominated, "pareto_front": front, "best_accuracy_on_front": best,
            "qualified_for_cost_tiebreak": qualified, "chosen_key": chosen, "chosen_method": names[chosen], "bootstrap": stats}
