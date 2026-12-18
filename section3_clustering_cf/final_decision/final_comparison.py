# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Author: Group 22 (Shared Work)
# Contributor: Hazem Mohamed Aboelrous - 223105573
# Contributor: Ahmed Nabil Hasan - 223103503
# Contributor: Hussien Naser Mahdy - 223103491
"""Part 4, Task 1: the final comparison table, assembled only from saved outputs (each cell has a source)."""
import json

import numpy as np
import pandas as pd

import settings as s

GLOBAL, STRICT, RELAXED = "global", "strict K=5", "relaxed L=10"


def build():
    test = pd.read_csv(s.PART2 / "final_comparison_test.csv").set_index("system")
    grid = pd.read_csv(s.PART2 / "boundary_relaxation_parameter_comparison.csv")
    val = grid[grid.system.isin([GLOBAL, STRICT, RELAXED])].set_index("system")
    run = pd.read_csv(s.PART3 / "runtime_summary.csv").set_index("system")
    mem = pd.read_csv(s.PART3 / "memory_estimates.csv")
    peak = pd.read_csv(s.PART3 / "measured_process_memory.csv").set_index("system")
    allp = pd.read_csv(s.PART3 / "comparison_counts_all_pairs.csv")
    tgt = pd.read_csv(s.PART3 / "comparison_counts_target_cohort.csv")
    tvr = pd.read_csv(s.PART3 / "theory_vs_runtime_reduction.csv")
    a5, t5 = allp[allp.K == 5].iloc[0], tgt[tgt.K == 5].iloc[0]
    item_info = json.loads((s.S2 / "item_experiment_info.json").read_text())
    item_test = pd.read_csv(s.S2 / "item_beta_test_results.csv")
    item_test = item_test[(item_test.group == "all") & (item_test.configuration == "selected_beta_k10") & (item_test["mode"] == "fixed_list")].iloc[0]
    paired = pd.read_csv(s.S2 / "user_vs_item_paired_metrics.csv")
    pt = paired[(paired.split == "test") & (paired.group == "all")].set_index("method")
    pv = paired[(paired.split == "validation") & (paired.group == "all")].set_index("method")
    item_p, user_p = pt.loc["item-based (primary: fixed top-10)"], pt.loc["user-based (per book)"]
    item_v = pv.loc["item-based (primary: fixed top-10)"]
    s2 = pd.read_csv(s.S2 / "neighborhood_size_test.csv")
    pear = s2[(s2["mode"] == "item_specific") & (s2.method == "pearson") & (s2.configuration == "selected_beta_and_k")].iloc[0]
    n_items = int(mem[mem.scenario.str.startswith("global item-item") & mem.structure.str.startswith("dense")].stored_values.iloc[0] ** 0.5)
    gm = lambda sc, st: mem[(mem.scenario == sc) & mem.structure.str.startswith(st) & mem.K.isna()].iloc[0]  # noqa: E731
    gd, gt = gm("global user-user", "dense"), gm("global user-user", "symmetric")
    cd = mem[(mem.K == 5) & mem.structure.str.contains("dense")].iloc[0]
    ct = mem[(mem.K == 5) & mem.structure.str.contains("symmetric")].iloc[0]
    idn, itr = gm("global item-item (reference)", "dense"), gm("global item-item (reference)", "symmetric")
    tv = tvr.set_index("measure")
    n_targets_items = 20

    def user_row(name, key, similarity, config, comp_all, comp_tgt, red, adv, lim, mem_dense, mem_tri, run_key, peak_key, note):
        t, v, r = test.loc[key], val.loc[key], run.loc[run_key]
        return {
            "method": name, "similarity_approach": similarity, "selected_configuration": config,
            "evaluation_cohort": "60 target users; test requests 1,380 pairs",
            "test_requested": int(t.requested), "test_successful": int(t.successful), "test_coverage_percent": t.coverage_percent,
            "test_mae_full_subset": t.mae, "test_rmse_full_subset": t.rmse,
            "test_common_pairs_all_three_user_systems": int(t.common_pairs), "test_mae_common": t.common_mae, "test_rmse_common": t.common_rmse,
            "validation_coverage_percent": v.coverage_percent, "validation_mae_full_subset": v.mae, "validation_rmse_full_subset": v.rmse,
            "comparisons_all_pairs_population": comp_all, "comparisons_executed_for_targets": comp_tgt,
            "theoretical_comparison_reduction_percent": red,
            "measured_online_seconds_60_users_test": r.online_total_seconds, "measured_seconds_per_user": r.online_total_seconds_per_user,
            "runtime_range_seconds": f"{r.online_total_min:.2f}-{r.online_total_max:.2f}",
            "estimated_matrix_storage_dense_GB": mem_dense, "estimated_matrix_storage_triangular_GB": mem_tri,
            "measured_memory_increase_MB": peak.loc[peak_key, "run_increase_mb"],
            "main_advantages": adv, "main_limitations": lim, "comparability_note": note}

    rows = [
        user_row("Global user-based CF", GLOBAL, "mean-centered cosine, beta 40 discount", "k=40 max neighbors, item-specific, all users as candidates",
                 int(a5.C_global), int(t5.C_global_target), 0.0, "Best accuracy among user-based systems; full coverage; no offline stage; no stored matrix; simplest to maintain",
                 "About 3x the online time of strict clustering; per-request cost grows linearly with the number of users; a stored dense user matrix would be infeasible",
                 gd.GB_decimal, gt.GB_decimal, GLOBAL, "global", "reference for the other user-based rows; same 60 users and test pairs"),
        user_row("Strict clustering-based user CF", STRICT, "mean-centered cosine, beta 40, within-cluster only", "K=5 (K-means on 3 standardized features), k=40, item-specific",
                 int(a5.C_cluster), int(t5.C_cluster_target), float(a5.reduction_percent), "Lowest measured online time; 77% fewer comparisons; lowest stored-matrix estimate",
                 "Higher error than global; 7 of 1,380 requests unanswered; only 28% of global top-10 neighbors preserved; offline K-means and tables; larger measured working memory",
                 cd.GB_decimal, ct.GB_decimal, STRICT, "strict", "same 60 users and test pairs as global; common pairs = 1,373 predicted by all three"),
        user_row("Boundary-relaxed clustering-based user CF", RELAXED, "mean-centered cosine, beta 40, cluster + up to L external neighbors", "K=5, L=10 (validation-selected), k=40, item-specific",
                 None, int(t5.C_global_target), 0.0, "Near-global accuracy; full coverage; recovers neighbors outside the cluster",
                 "Cross-cluster search covers every outside user: no comparison saving, slower than global, largest measured working memory, plus offline K-means",
                 None, None, RELAXED, "relaxed", "same 60 users and test pairs; all-pairs count and matrix storage are not defined (searched only for targets); executed count equals global"),
    ]
    item = {
        "method": "Global item-based CF", "similarity_approach": "adjusted cosine (user-mean-centered), beta 40 discount",
        "selected_configuration": "primary fixed top-10 similar-item list (beta 40, k=10), validation-selected",
        "evaluation_cohort": "20 target items; test: 8,289 eligible requests (full) / 762 paired requests",
        "test_requested": int(item_test.requested), "test_successful": int(item_test.successful), "test_coverage_percent": item_test.coverage_percent,
        "test_mae_full_subset": item_test.mae, "test_rmse_full_subset": item_test.rmse,
        "test_common_pairs_all_three_user_systems": None, "test_mae_common": None, "test_rmse_common": None,
        "validation_coverage_percent": item_v.coverage_percent, "validation_mae_full_subset": item_v.mae, "validation_rmse_full_subset": item_v.rmse,
        "comparisons_all_pairs_population": n_items * (n_items - 1) // 2,
        "comparisons_executed_for_targets": n_targets_items * (n_items - 1),
        "theoretical_comparison_reduction_percent": None,
        "measured_online_seconds_60_users_test": None, "measured_seconds_per_user": None, "runtime_range_seconds": "not comparable",
        "estimated_matrix_storage_dense_GB": idn.GB_decimal, "estimated_matrix_storage_triangular_GB": itr.GB_decimal,
        "measured_memory_increase_MB": None,
        "main_advantages": "Small item set (10,000): about 28x fewer global pairs and 0.80 GB dense matrix; best MAE on its own predicted subset",
        "main_limitations": "Predicts only 44% of eligible requests (fixed top-10 list often holds no book the user rated); RMSE 0.86-0.89 is worse than user-based on identical pairs; different cohort, so not directly comparable",
        "comparability_note": (f"Section 2 cohort (20 target items), different pairs from the 60-user cohort; only 11 pairs overlap (not used). On the 458 identical test pairs with Section 2 user-based Pearson: "
                               f"item MAE {item_p.common_mae:.4f} / RMSE {item_p.common_rmse:.4f} vs user {user_p.common_mae:.4f} / {user_p.common_rmse:.4f}. Runtime: Section 2 measured {item_info['seconds_per_target_item_similarity']:.4f} s per target-item similarity with a different (indexed) implementation; not comparable to the 60-user timings.")}
    ref = {k: None for k in item}
    ref.update({
        "method": "Reference: Section 2 user-based Pearson (not one of the four options)", "similarity_approach": "Pearson, beta 40 discount",
        "selected_configuration": "k=40, item-specific; test model refitted on train + validation (Section 2 protocol)",
        "evaluation_cohort": "same 60 target users; test requests 1,380 pairs",
        "test_requested": int(pear.requested), "test_successful": int(pear.successful), "test_coverage_percent": pear.coverage_percent,
        "test_mae_full_subset": pear.mae, "test_rmse_full_subset": pear.rmse,
        "comparisons_all_pairs_population": int(a5.C_global), "comparisons_executed_for_targets": int(t5.C_global_target), "theoretical_comparison_reduction_percent": 0.0,
        "runtime_range_seconds": "not comparable",
        "main_advantages": "Section 2 recommended similarity; accuracy equal to global mean-centered cosine within 0.01",
        "main_limitations": "Fitted on train + validation, so its test numbers are not on the same footing as the train-only Section 3 systems; not part of the Part 4 decision",
        "comparability_note": f"Section 2 per-user similarity+prediction time {json.loads((s.S2 / 'item_experiment_info.json').read_text())['seconds_per_user_similarity_and_prediction']:.3f} s (different implementation; not comparable)."})
    return pd.DataFrame(rows + [item, ref])
