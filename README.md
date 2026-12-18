# AIE425 Assignment – Group 22

**AIE425 – Intelligent Recommender Systems, Fall 2026–2027**  
Assignment 1: Neighborhood CF & Clustering in CF

**Group Number: 22**

| # | Student | ID |
|---|---|---|
| 1 | Hazem Mohamed Aboelrous | 223105573 |
| 2 | Ahmed Nabil Hasan | 223103503 |
| 3 | Hussien Naser Mahdy | 223103491 |


## Setup (VS Code terminal, project root)
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt

## Run
    python section1_statistical_analysis/part1_rating_distribution.py

`utils/data_preprocessing.py` provides `load_clean_ratings(root)` for later sections.
The original Goodbooks-10k files are in `dataset/` (see its README.md and LICENSE).

## Section 1, Part 2
    python section1_statistical_analysis/part2_corating_reliability.py
Writes `section1_statistical_analysis/section1_part2_report.md` and new files under `results/`; Part 1 outputs are not changed.

## Shared data split (used by all sections)
    python utils/data_split.py
Creates the split on first use and only verifies it afterwards. Files: `dataset/splits/train.csv`, `validation.csv`, `test.csv`, `split_summary.json`. Do not delete or edit them.

Load it from any script run with the project root on `sys.path`:

    from utils.data_split import load_data_split
    train_df, validation_df, test_df = load_data_split()

Later comparable models must use these same observations.

## Training-only similarity and combined report
    python section1_statistical_analysis/part2_training_only.py
    python section1_statistical_analysis/build_combined_report.py
Combined report: `section1_statistical_analysis/section1_combined_report.md`.

## Section 2, Part 1: User-based collaborative filtering
Implements raw cosine, mean-centered cosine and Pearson similarity, neighborhood prediction, discounting (beta = 5, 10, 20, 40) and neighborhood size (k = 5, 10, 20, 40).

Install dependencies as above, open the project root in VS Code and run:

    python section2_neighborhood_cf/user_based/part1_user_based_cf.py

- `section2_neighborhood_cf/outputs/`: CSV/JSON results (`q2_examples/` holds the worked examples)
- `section2_neighborhood_cf/figures/`: plots
- `section2_neighborhood_cf/report/section2_part1_report.md`: report
- Settings: `section2_neighborhood_cf/config.py` (shared)

It reuses the saved Section 1 split through `load_data_split()` (hash-checked, never regenerated). Parameters are selected on validation; test data is used for final reporting only. Section 1 files are not rewritten.

## Section 2, Part 2: Item-based collaborative filtering
    python section2_neighborhood_cf/item_based/part2_item_based_cf.py
(about 4 minutes; Part 1 outputs must already exist, and Part 1 is not rerun or modified)

- **Primary (assignment) method, `fixed_list`:** only each target book's top-10 similar items may contribute; unavailable if the user rated none of them. beta (5, 10, 20, 40) is selected on validation, k is fixed at 10.
- **Exploratory only, `rated_topk`:** the k most similar books among those the user rated.
- **Target books:** 10 frequent (top 10% by training count) and 10 infrequent (bottom 25%), seed 425.
- **Similarity:** item-item adjusted cosine (user-mean centred, common raters only), training data.
- **Split:** the saved Section 1 split via `load_data_split()`; never regenerated.
- **Outputs:** `section2_neighborhood_cf/outputs/` (`item_*`, `user_vs_item_*`, `section2_*`; earlier exploratory files in `supplementary_rated_topk/`), `figures/`, and `report/section2_part2_report.md`.

## Section 2 – Consolidated Report
`section2_neighborhood_cf/report/section2_combined_report.md` compares the user-based and item-based results and gives the final recommendation. It integrates `section2_part1_report.md` and `section2_part2_report.md`, which are kept unchanged.

- Original CSV results: `section2_neighborhood_cf/outputs/`; original figures: `section2_neighborhood_cf/figures/`
- Derived tables and figures: files named `combined_*`
- Rebuild from saved results (runs no experiment): `python section2_neighborhood_cf/build_combined_report.py`

## Dataset
Goodbooks-10k, https://github.com/zygmuntz/goodbooks-10k: 53,424 users, 10,000 books (items), 5,976,479 ratings (1-5).
The files are included in `dataset/`. To download again, take `ratings.csv` and `books.csv` from the repository above into `dataset/`.

## Group report
    python report/build_report.py
Builds `report/AIE425_Assignment 1_Group22_Report.docx` from the section reports (runs no experiment).
The cover page (Group 22, names and IDs) is filled in; export the PDF from the DOCX (LibreOffice or Word).

## Target users in Section 1 Part 2 and test results per beta
Section 1 Part 2 uses 30 users of the Section 2 cohort, so run Section 2 Part 1 first if `target_users.csv` is missing.
Large co-rating tables are stored as `.csv.gz`. Earlier six-user outputs are in `section1_statistical_analysis/results/previous_6_targets/`.

    python section2_neighborhood_cf/significance_weighting/beta_test_all.py      # test metrics for every beta (reporting only)

## Folder layout (specification page 14)
`section2_neighborhood_cf/`: `user_based/`, `item_based/`, `significance_weighting/` hold the code; `config.py`, `evaluation.py`, `_paths.py` and `build_combined_report.py` are shared; `outputs/`, `figures/`, `report/` hold the saved evidence.
`section3_clustering_cf/kmeans/` holds Section 3 Part 1; `neighbor_preservation/` holds Section 3 Part 2; `complexity/` holds Section 3 Part 3; `final_decision/` holds Section 3 Part 4; `results/` is empty (outputs are stored beside the code that produced them).

    python section2_neighborhood_cf/lecture_check.py    # reproduces the Lecture 6/7 worked examples, writes nothing

Audit of Sections 1 and 2: `report/AUDIT_SECTIONS_1_2.md`.

## Section 3, Part 1: K-means clustering and cluster-based CF
    python section3_clustering_cf/kmeans/run_part1.py      # about 4 minutes on one CPU
    python section3_clustering_cf/kmeans/report_part1.py   # rebuild the Part 1 report from saved outputs

Requires the saved split and Section 2 outputs (`validation_selection.csv`, `target_users.csv`); neither is modified.
Outputs: `section3_clustering_cf/kmeans/outputs/`; report: `section3_clustering_cf/kmeans/part1_report.md`.
Timing values differ between machines and runs; all other results are deterministic.

## Section 3, Part 2: The missing neighbor problem
    python section3_clustering_cf/neighbor_preservation/run_part2.py      # about 2 minutes on one CPU
    python section3_clustering_cf/neighbor_preservation/report_part2.py    # rebuild the report from saved outputs

Uses the approved K = 5 clusters, beta = 40, k = 40 and the saved split; it does not rerun Sections 1-2 or Part 1 and does not refit K-means.
Outputs: `section3_clustering_cf/neighbor_preservation/outputs/`; report: `section3_clustering_cf/neighbor_preservation/part2_report.md`.
Timing values vary between runs; all other results are deterministic.

## Section 3, Part 3: Computational complexity challenge
    python section3_clustering_cf/complexity/run_part3.py                 # full run, about 6 minutes on one CPU
    python section3_clustering_cf/complexity/run_part3.py --reuse-timings # rebuild tables, figures and report from saved timings
    python section3_clustering_cf/complexity/run_part3.py --steps=online  # or ksweep, memory, finish (one step at a time)

Reuses the approved K = 5 assignments, Part 1/2 predictions and cost tables; refits nothing. New timed passes must reproduce the approved predictions (asserted).
Modules: `comparison_counts.py` (Tasks 1-4), `runtime_benchmark.py` and `bench_worker.py` (Tasks 5, 6, 10), `memory_estimation.py` (Task 7), `cluster_imbalance.py` (Task 8), `k_sensitivity.py` (Task 9), `paired_stats.py`, `report_part3.py`.
Outputs: `section3_clustering_cf/complexity/outputs/` (CSV/JSON/figures); report: `section3_clustering_cf/complexity/part3_report.md`. Timing and memory values vary between machines and runs; counts and estimates are deterministic.

## Section 3, Part 4: Final engineering decision
    python section3_clustering_cf/final_decision/run_part4.py     # reads saved outputs; seeded bootstrap only (seconds)

Outputs: `section3_clustering_cf/final_decision/outputs/final_method_comparison.csv` and `final_recommendation.json`; report: `section3_clustering_cf/final_decision/part4_report.md`.
**Recommendation: global user-based CF** (mean-centered cosine, beta = 40, k = 40, item-specific neighborhoods).

## Status
Sections 1 and 2 and all four parts of Section 3 are implemented. The report cover page is completed with Group 22, all three student names, and their student IDs.
