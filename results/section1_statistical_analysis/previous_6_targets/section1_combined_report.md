# Section 1: Statistical Analysis and Rating Reliability

## 1. Introduction and Objectives
Part 1 asks whether rating distributions and rating habits can mislead similarity calculations. Part 2 asks whether the number of common ratings is enough evidence to trust a similarity score.

## 2. Dataset Description
Source: Goodbooks-10k (`dataset/ratings.csv`), explicit 1-5 star ratings with columns `user_id`, `book_id` (the item) and `rating`. It holds 5,976,479 ratings by 53,424 users on 10,000 books. The dataset's README states that it covers the most-rated books, that editions are aggregated under one `book_id`, and that rows are sorted by time (there is no timestamp column). `books.csv` also has an `average_rating` column taken from Goodreads metadata; it is not used, because all statistics here come from the observed rows of `ratings.csv`.

The rating scale is 1-5 stars.

### Data validation
Records before cleaning: **5,976,479**. Records after cleaning: **5,976,479**.

| Check | Rows affected |
|---|---|
| Missing values (all three columns) | 0 |
| Missing or non-numeric | 0 |
| Non-integer | 0 |
| Outside 1-5 | 0 |
| Exact duplicates | 0 |
| Conflicting user-book duplicates | 0 |

Policy: invalid rows are removed, exact duplicates are collapsed, and all rows of a conflicting user-book pair are removed because there is no basis for choosing one. Every removed row is logged in `results/statistics/removed_records.csv`. Missing ratings are never filled with zero.

## 3. Experimental Data Preparation
**Cleaning:** as in the data validation above; 5,976,479 observations are used.

**Split procedure** (`utils/data_split.py`, random seed 425):

1. Clean ratings with load_clean_ratings() and sort by (user_id, book_id).
2. Shuffle all rows once with numpy.random.default_rng(425).
3. Protect the first shuffled row of every user and of every book; protected rows stay in train.
4. Test = first round(0.20 x N) unprotected rows in shuffled order.
5. Validation = next round(0.20 x (N - test)) unprotected rows.
6. Train = all other rows.

| Set | Observations | % of all | Users | Items | Users absent from train | Items absent from train |
|---|---|---|---|---|---|---|
| train | 3,824,946 | 64.0000 | 53,424 | 10,000 | - | - |
| validation | 956,237 | 16.0000 | 53,423 | 10,000 | 0 | 0 |
| test | 1,195,296 | 20.0000 | 53,420 | 9,999 | 0 | 0 |

Validation is 20.0000% of the non-test observations. Percentages differ from 64/16/20 only by rounding to whole rows. 56,357 rows were protected to guarantee coverage; they can never be in validation or test, so the sampling is slightly non-uniform. No rating is discarded.

**Use of the split.** All later comparable models must use these saved files through `load_data_split()`, and be tested on the same test observations. Parameters are selected using train and validation; the chosen model may then be refitted on train + validation (80%) before testing, with similarities recomputed on those rows.

**Which data each result uses:**

| Results | Data |
|---|---|
| Section 4 (Part 1) | Full cleaned data, descriptive |
| Section 5.1-5.12 (Part 2) | Full cleaned data, descriptive |
| Section 5.13 (similarity evidence for later models) | Training split only |

The six Part 2 target users and their rater categories were chosen from Part 1's full-data categories. This affects only which users are illustrated; later models must derive any user statistic from training data.

## 4. Part 1: Rating Distribution and User Behavior

### 4.1 User and item statistics

*Data: descriptive, full cleaned data.*

| Global statistic | Value |
|---|---|
| Observed ratings | 5,976,479 |
| Users | 53,424 |
| Books | 10,000 |
| Mean | 3.9199 |
| Median | 4.0 |
| Standard deviation | 0.9911 |
| Range | 1 to 5 |

Per-user statistics (full data: `results/tables/user_statistics.csv`):

| summary | n_ratings | mean_rating | std_rating |
|---|---|---|---|
| mean | 111.869 | 3.929 | 0.863 |
| std | 26.071 | 0.450 | 0.213 |
| min | 19.000 | 1.000 | 0.000 |
| 25% | 96.000 | 3.634 | 0.740 |
| 50% | 111.000 | 3.920 | 0.862 |
| 75% | 128.000 | 4.223 | 0.992 |
| max | 200.000 | 5.000 | 2.009 |

Per-book statistics (full data: `results/tables/item_statistics.csv`):

| summary | n_ratings | mean_rating | std_rating |
|---|---|---|---|
| mean | 597.648 | 3.903 | 0.932 |
| std | 1,267.290 | 0.285 | 0.108 |
| min | 8.000 | 2.078 | 0.484 |
| 25% | 155.000 | 3.728 | 0.860 |
| 50% | 248.000 | 3.922 | 0.926 |
| 75% | 503.000 | 4.098 | 0.997 |
| max | 22,806.000 | 4.830 | 1.542 |

Standard deviations are sample values (ddof = 1); they are undefined for a group with one rating. Book popularity is strongly skewed: the median book has 248 ratings and the most-rated has 22,806.

### 4.2 Matrix density and sparsity

*Data: descriptive, full cleaned data.*

With m = 53,424 and n = 10,000, m x n = 534,240,000.

- Density = 5,976,479 / 534,240,000 x 100 = **1.1187%**
- Sparsity = (1 - 5,976,479 / 534,240,000) x 100 = **98.8813%**
- Sum = 1.1187% + 98.8813% = 100%

No dense matrix is built; the values come from counts. Sparsity matters because neighborhood CF compares users only on books both have rated. Small overlaps give unstable similarities, some pairs have none, and most predictions must rest on limited evidence. A blank cell means "not observed", not "disliked".

### 4.3 Rating distribution analysis

*Data: descriptive, full cleaned data.*

| rating | frequency | percentage |
|---|---|---|
| 1 | 124,195 | 2.08 |
| 2 | 359,257 | 6.01 |
| 3 | 1,370,916 | 22.94 |
| 4 | 2,139,018 | 35.79 |
| 5 | 1,983,093 | 33.18 |

![rating_distribution.png](results/figures/rating_distribution.png)

*Interpretation:* The distribution has a single peak at 4 stars. Ratings of 4 and 5 make up 68.97% of all ratings, while 1 and 2 make up 8.09%.

![rating_distribution_percent.png](results/figures/rating_distribution_percent.png)

*Interpretation:* The same shape expressed as shares of all observed ratings.

**Classification:** a left-skewed (negatively skewed), unimodal distribution concentrated on positive ratings. It resembles a J shape in its positive bias, but it is **not a strict J shape**: frequency falls from 4 stars (35.79%) to 5 stars (33.18%), and there is no secondary peak at 1 star. It is therefore neither U-shaped nor uniform.

**Implications:** a high raw rating is common and so carries limited information; a 3 may be a relatively negative signal for some users. Mean-centering (or z-scoring) per user helps. Self-selection (people choose what to read and rate) is a plausible reason for the positive skew, but these data cannot test it.

Tables: `results/tables/rating_distribution.csv`.

### 4.4 Top 10% item analysis

*Data: descriptive, full cleaned data.*

The top 10% is ceil(0.10 x 10,000) = **1,000 books**, ranked by rating count (ties broken by `book_id`; 1 book(s) have the cutoff count of 1,183). They received **3,179,650** ratings:

3,179,650 / 5,976,479 x 100 = **53.20%**

![top10_item_share.png](results/figures/top10_item_share.png)

*Interpretation:* One tenth of the books holds 53.20% of ratings; the other 90% share 46.80%. CF will have much more evidence for popular books and may favor them.

List: `results/tables/top10_percent_items.csv`.

### 4.5 User rating behavior classification

*Data: descriptive, full cleaned data.*

Let mu = 3.9285 and sigma = 0.4495 be the mean and standard deviation of the 53,424 user averages.

- **Strict:** user mean < mu - 0.5 sigma = 3.7037
- **Moderate:** 3.7037 <= user mean <= 4.1533
- **Generous:** user mean > mu + 0.5 sigma = 4.1533

The categories are exclusive and cover every user. The thresholds are relative to how users in this dataset actually rate: a fixed cut such as 3 stars would ignore the positive skew. The 0.5 sigma half-width is a modelling choice, not a natural boundary; a different width would change the proportions. These labels describe averages only, and a low average may reflect the books chosen as much as strictness. No user is excluded; 1 user(s) with fewer than 20 ratings are flagged in `user_rating_behavior.csv`.

| category | n_users | percent_users |
|---|---|---|
| strict | 16,348 | 30.60 |
| moderate | 20,998 | 39.30 |
| generous | 16,078 | 30.10 |

![user_category_proportions.png](results/figures/user_category_proportions.png)

*Interpretation:* Moderate raters are the largest group (39.30%); strict (30.60%) and generous (30.10%) are similar in size.

Tables: `results/tables/user_rating_behavior.csv`, `results/tables/user_category_distribution.csv`.

### 4.6 Rating activity comparison

*Data: descriptive, full cleaned data.*

| category | n_users | percent_users | mean_ratings_per_user | median_ratings_per_user | std_ratings_per_user | average_user_rating |
|---|---|---|---|---|---|---|
| strict | 16,348 | 30.600 | 114.380 | 113.000 | 27.036 | 3.423 |
| moderate | 20,998 | 39.304 | 112.376 | 111.000 | 25.332 | 3.924 |
| generous | 16,078 | 30.095 | 108.653 | 107.000 | 25.696 | 4.447 |

![category_activity_comparison.png](results/figures/category_activity_comparison.png)

*Interpretation:* Mean and median activity are highest for strict raters and decline towards generous raters.

- **Most frequent raters:** the strict group, averaging 114.38 ratings per user. This is also the highest activity of the three groups.
- **Strict raters** are slightly more active than generous raters (114.38 vs. 108.65, a difference of 5.73 ratings).
- **Meaningful difference?** A Kruskal-Wallis test gives H = 490.5 (p = 3.05e-107), but epsilon squared = 0.0092. The difference is detectable because the sample is large, yet very small in practice. It does not show that strictness causes activity.

Tables: `results/tables/category_activity_comparison.csv`.

### 4.7 Activity vs. average rating

*Data: descriptive, full cleaned data.*

| Measure | Value |
|---|---|
| Pearson r | -0.0825 (p = 2.13e-81) |
| Spearman rho | -0.0991 (p = 8.79e-117) |
| r squared | 0.0068 |
| Fitted change per tenfold increase in activity | -0.271 stars |

![activity_vs_average_rating.png](results/figures/activity_vs_average_rating.png)

*Interpretation:* The wide vertical spread at every activity level dwarfs the slight downward trend.

Users with more ratings tend to give **slightly lower** averages, but the relationship is **very weak**: linear activity explains about 0.7% of the variance in user means. The plotted line is fitted on log10(activity) and is a visual summary only; Pearson r above uses raw counts. The small p-values reflect the sample size, not strength, and the result is not causal.

### 4.8 Three-user comparison

*Data: descriptive, full cleaned data.*

Selection rule (deterministic): users with at least 100 ratings whose mean is within 0.005 of the median user mean (3.9205); 340 users qualify. A has the smallest standard deviation, B the largest, and C has the distribution farthest from both A and B (total variation distance).

| user | user_id | n_ratings | mean_rating | std_rating | median_rating | count_1 | count_2 | count_3 | count_4 | count_5 |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 36480 | 103 | 3.922 | 0.388 | 4.000 | 0 | 0 | 12 | 87 | 4 |
| B | 52826 | 108 | 3.917 | 1.511 | 5.000 | 17 | 3 | 16 | 8 | 64 |
| C | 20379 | 145 | 3.924 | 0.817 | 4.000 | 0 | 2 | 48 | 54 | 41 |

Percentage of each user's ratings at each star value:

| user | percent_1 | percent_2 | percent_3 | percent_4 | percent_5 |
|---|---|---|---|---|---|
| A | 0.00 | 0.00 | 11.65 | 84.47 | 3.88 |
| B | 15.74 | 2.78 | 14.81 | 7.41 | 59.26 |
| C | 0.00 | 1.38 | 33.10 | 37.24 | 28.28 |

![three_users_distributions.png](results/figures/three_users_distributions.png)

*Interpretation:* Nearly equal means arise from very different shapes.

Pairwise comparison on co-rated books:

| pair | co_rated_books | jaccard | mean_abs_difference | pearson_co_rated |
|---|---|---|---|---|
| A-B | 8 | 0.039 | 1.625 | -0.433 |
| A-C | 3 | 0.012 | 1.000 | 0.500 |
| B-C | 11 | 0.045 | 2.455 | -0.149 |

**Why the averages match:** a mean records only the total divided by the count, so low and high ratings can offset each other. **How they differ:** A gives 4 stars 84.5% of the time (SD 0.39); B uses the extremes, with 15.7% 1-star and 59.3% 5-star ratings (SD 1.51); C mostly uses 3, 4 and 5 (SD 0.82). **Why this matters for neighborhood CF:** similarity should be computed on co-rated books, not on averages. These pairs share only 3 to 11 books, so their correlations are themselves very uncertain. Require a minimum overlap or apply significance weighting.

Tables: `results/tables/three_users_comparison.csv`, `results/tables/three_users_pairwise.csv`.

### 4.9 Q1.1 Does a strong J-shaped distribution mean most users have similar preferences?

*Data: descriptive, full cleaned data.*

**No.** A rating distribution pools all users and books and discards which user gave which rating to which book. Similar preferences mean that users order the *same* books similarly.

Goodbooks-10k is positively skewed (not strictly J-shaped): 68.97% of ratings are 4 or 5. Yet in a random sample of 200,000 user pairs (seed 425), the 52,294 pairs with at least 10 co-rated books and non-constant ratings had:

- median Pearson correlation 0.112;
- 35.72% negative correlations;
- only 11.39% above 0.5.

So shared positivity does not imply strong agreement. Part of the spread is noise from small overlaps, and pairs with enough overlap are not representative of all pairs. For CF, raw agreement on "4s and 5s" can inflate similarity; use mean-centered measures, a minimum overlap and shrinkage.

### 4.10 Q1.2 Can two users have identical averages but opposite preferences?

*Data: constructed example and descriptive full data.*

**Yes.**

| Item | I1 | I2 | I3 | I4 | Mean |
|---|---|---|---|---|---|
| User U | 5 | 4 | 2 | 1 | 3 |
| User V | 1 | 2 | 4 | 5 | 3 |

Means: (5+4+2+1)/4 = 3 and (1+2+4+5)/4 = 3. Centered vectors: U = (2, 1, -1, -2), V = (-2, -1, 1, 2).

Pearson = (-4 - 1 - 1 - 4) / (sqrt(10) x sqrt(10)) = **-1**

Raw cosine = (5 + 8 + 8 + 5) / (sqrt(46) x sqrt(46)) = 26/46 = **0.565**

Raw cosine suggests moderate similarity although the preferences are exactly opposite. CF should center ratings; a negative neighbor must not be treated as a similar one.

**Relation to the three real users:** their means are 3.922, 3.917 and 3.924, but their distributions differ sharply. On the 8 books shared by A and B, Pearson is -0.433. This suggests disagreement, but the overlap is too small to establish opposite preferences. (Pearson here centers each user on the co-rated books only.)

### 4.11 Q1.3 Is 5.0 from two users more reliable than 4.3 from 500 users?

*Data: hypothetical products; global mean and k from full data, not for model fitting.*

**No, not necessarily.** The observed mean is what was recorded; reliability describes how precisely it estimates the underlying mean. The standard error is roughly s/sqrt(n). Two identical ratings give s = 0, which does not mean zero uncertainty.

A 95% Hoeffding interval for ratings bounded in [1, 5] is mean +/- 4 x sqrt(ln(2/0.05) / (2n)), clipped to the scale. A shrunk mean, (n x mean + k x global mean)/(n + k), uses global mean 3.920 and k = 248 as an illustrative prior weight.

This is an analytical example of our own, not a method or parameter required by the assignment. The prior weight k is illustrative: it was chosen as the dataset's median number of ratings per book, and a different k would give different shrunk means. Products X and Y are hypothetical, not books in the dataset.

| product | mean | n | ci_low | ci_high | shrunk_mean |
|---|---|---|---|---|---|
| Product X | 5.000 | 2 | 1.159 | 5.000 | 3.929 |
| Product Y | 4.300 | 500 | 4.057 | 4.543 | 4.174 |

The interval for X is far wider than for Y, and the two overlap. **We can conclude** that X has the higher observed average and that Y's estimate is much more precise. **We cannot conclude** that X is truly better, or that either average represents all potential readers: the intervals assume independent, representative ratings, which self-selected ratings need not be. These two products are hypothetical.

## 5. Part 2: Co-Rating Evidence and Similarity Reliability

### 5.1 Dataset and methodology

*Data: descriptive, full cleaned data.*

All 5,976,479 cleaned Goodbooks-10k ratings (same loader and cleaning rules as Part 1). This is a **descriptive full-data** analysis: it includes ratings that the shared split later assigns to validation and test, so it must not be used to fit or tune models. Training-only results are in `section1_combined_report.md` and `results/training_only/`.

For users u and v, with C the books both rated:

- Raw cosine = sum over C of r_u x r_v / (sqrt(sum over C of r_u^2) x sqrt(sum over C of r_v^2))
- Jaccard = |C| / (|I_u| + |I_v| - |C|)
- Relative overlap for u = |C| / |I_u|

Both measures are implemented in the script with pandas joins and sums. Missing ratings are never zero. With no co-rated book, cosine is undefined and the pair is excluded.

### 5.2 Target users and candidate neighbors

*Data: descriptive, full cleaned data.*

2 target users were drawn at random (seed 425) from each Part 1 rater category. Every other user with at least one co-rated book is an eligible candidate: 281,730 target-candidate pairs.

| target_user_id | category | ratings | candidates | median_overlap | max_overlap | pairs_30_plus |
|---|---|---|---|---|---|---|
| 3324 | strict | 90 | 35238 | 2.0 | 32 | 1 |
| 8527 | strict | 103 | 44600 | 2.0 | 27 | 0 |
| 46702 | moderate | 135 | 48509 | 7.0 | 59 | 394 |
| 8723 | moderate | 85 | 51993 | 10.0 | 59 | 866 |
| 42727 | generous | 121 | 51479 | 9.0 | 45 | 390 |
| 42079 | generous | 114 | 49911 | 6.0 | 33 | 3 |

### 5.3 Co-rating overlap statistics

*Data: descriptive, full cleaned data.*

Median overlap is 5 books and the maximum is 59.

| Group | Co-rated books | Pairs | % of pairs |
|---|---|---|---|
| single | 1 | 41,193 | 14.62 |
| low | 2-5 | 100,179 | 35.56 |
| medium | 6-29 | 138,704 | 49.23 |
| high | 30+ | 1,654 | 0.59 |

Full table: `results/tables/corating_overlap_statistics.csv`.

### 5.4 Five or more low-overlap, high-cosine counterexamples

*Data: descriptive, full cleaned data.*

**Criteria.** Small overlap: 2 to 5 books (up to about the median overlap). A single book is excluded because its cosine is always 1 (41,193 such pairs), which would make the example trivial. High cosine: at least 0.99. These are analyst-chosen thresholds. 31,301 pairs qualify; one was drawn at random (seed 425) per target.

| User A (target) | User B | A total | B total | Co-rated | Cosine | Mean abs. diff. | Jaccard | % of A | % of B |
|---|---|---|---|---|---|---|---|---|---|
| 3324 | 24506 | 90 | 97 | 2 | 0.9985 | 1.0000 | 0.0108 | 2.2222 | 2.0619 |
| 8527 | 46998 | 103 | 121 | 4 | 0.9939 | 0.5000 | 0.0182 | 3.8835 | 3.3058 |
| 46702 | 17481 | 135 | 94 | 2 | 1.0000 | 0.0000 | 0.0088 | 1.4815 | 2.1277 |
| 8723 | 1768 | 85 | 100 | 2 | 0.9939 | 0.5000 | 0.0109 | 2.3529 | 2.0000 |
| 42727 | 49783 | 121 | 143 | 3 | 0.9949 | 0.3333 | 0.0115 | 2.4793 | 2.0979 |
| 42079 | 7190 | 114 | 102 | 4 | 0.9956 | 0.2500 | 0.0189 | 3.5088 | 3.9216 |

**Why each looks similar:**

- **3324 and 24506:** only 2 books enter the calculation (3 vs 4, 2 vs 3). Positive ratings pointing in nearly the same direction give cosine 0.9985; the 183 books rated by only one of them are ignored.
- **8527 and 46998:** only 4 books enter the calculation (4 vs 5, 4 vs 5, 4 vs 4, 4 vs 4). Positive ratings pointing in nearly the same direction give cosine 0.9939; the 216 books rated by only one of them are ignored.
- **46702 and 17481:** only 2 books enter the calculation (1 vs 1, 3 vs 3). Positive ratings pointing in nearly the same direction give cosine 1.0000; the 225 books rated by only one of them are ignored.
- **8723 and 1768:** only 2 books enter the calculation (5 vs 4, 4 vs 4). Positive ratings pointing in nearly the same direction give cosine 0.9939; the 181 books rated by only one of them are ignored.
- **42727 and 49783:** only 3 books enter the calculation (5 vs 5, 4 vs 5, 5 vs 5). Positive ratings pointing in nearly the same direction give cosine 0.9949; the 258 books rated by only one of them are ignored.
- **42079 and 7190:** only 4 books enter the calculation (4 vs 4, 5 vs 5, 5 vs 5, 4 vs 5). Positive ratings pointing in nearly the same direction give cosine 0.9956; the 208 books rated by only one of them are ignored.

With ratings restricted to 1-5, all vector components are positive, so raw cosine is high by construction. It does not remove each user's mean. Source: `low_overlap_high_cosine_pairs.csv`.

### 5.5 Large-overlap pairs

*Data: descriptive, full cleaned data.*

**Criteria.** At least 30 co-rated books (the top 0.59% of pairs). For each target having such a pair, the one with the **largest overlap** was taken, without looking at cosine.

| User A (target) | User B | A total | B total | Co-rated | Cosine | Mean abs. diff. | Jaccard | % of A | % of B |
|---|---|---|---|---|---|---|---|---|---|
| 8723 | 12944 | 85 | 133 | 59 | 0.9174 | 1.1356 | 0.3711 | 69.4118 | 44.3609 |
| 46702 | 35645 | 135 | 157 | 59 | 0.9631 | 0.8305 | 0.2532 | 43.7037 | 37.5796 |
| 42727 | 11911 | 121 | 170 | 45 | 0.9866 | 0.5556 | 0.1829 | 37.1901 | 26.4706 |
| 42079 | 12193 | 114 | 174 | 33 | 0.9769 | 0.8485 | 0.1294 | 28.9474 | 18.9655 |
| 3324 | 46398 | 90 | 157 | 32 | 0.9564 | 1.2188 | 0.1488 | 35.5556 | 20.3822 |

1. **More convincing evidence?** Yes in the sense that each value rests on many more observations. It is not proof of shared taste.
2. **Does high overlap force high cosine?** No. Cosines here range from 0.9174 to 0.9866, all below the low-overlap examples (minimum 0.9939).
3. **Stability across overlap sizes:**

| overlap | pairs | median_cosine | p05 | p95 | std | percent_ge_0_99 |
|---|---|---|---|---|---|---|
| 1 | 41193 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100.0000 |
| 2-5 | 100179 | 0.9778 | 0.8783 | 1.0000 | 0.0443 | 31.2451 |
| 6-9 | 57418 | 0.9711 | 0.9053 | 0.9938 | 0.0300 | 10.9931 |
| 10-19 | 68389 | 0.9668 | 0.9124 | 0.9894 | 0.0255 | 4.2273 |
| 20-29 | 12897 | 0.9605 | 0.9112 | 0.9852 | 0.0240 | 1.3026 |
| 30+ | 1654 | 0.9572 | 0.9013 | 0.9832 | 0.0293 | 0.4837 |

![Spread](results/figures/cosine_spread_by_overlap.png)

Median cosine falls as overlap grows. The standard deviation shrinks up to the 20-29 group and rises slightly for 30+. Cosine becomes less extreme with more evidence, but does not converge to one value. (This compares different pairs, not one pair over time.)

### 5.6 Jaccard similarity

*Data: descriptive, full cleaned data.*

Cosine measures agreement in the **direction of rating values** on common books. Jaccard measures overlap of the **sets of rated books** and ignores the values. In the low-overlap examples Jaccard is at most 0.0189; in the large-overlap pairs it is at least 0.1294. Selected pairs are listed in `cosine_vs_jaccard.csv`.

![Comparison](results/figures/cosine_vs_jaccard_comparison.png)

### 5.7 Cosine vs. overlap

*Data: descriptive, full cleaned data.*

![Scatter](results/figures/cosine_vs_overlap_scatter.png)

- **High cosine at low overlap?** Yes: 31.25% of 2-5 book pairs reach 0.99, against 0.48% of 30+ pairs.
- **More stable with overlap?** The range narrows markedly from 2-5 to 20-29 books. There are far fewer pairs at large overlap, which also affects the visible spread.
- **Suspicious values?** Yes: perfect or near-perfect scores resting on one or a few books.

The figure uses transparency and a log x-axis; data are in `cosine_vs_overlap_plot_data.csv`.

### 5.8 High cosine vs. high Jaccard

*Data: descriptive, full cleaned data.*

They **do not necessarily occur together**. Definitions (pairs with overlap >= 2): high cosine >= 0.99; low Jaccard <= median (0.0312); high Jaccard >= 99th percentile (0.1370); lower cosine < median (0.9707).

- high cosine, low Jaccard: 34,056 pairs
- high cosine, high Jaccard: 6 pairs
- high Jaccard, lower cosine: 2,063 pairs

| case | target_user_id | candidate_user_id | corated | raw_cosine | jaccard |
|---|---|---|---|---|---|
| high cosine, low Jaccard | 46702 | 9806 | 2 | 0.9939 | 0.0061 |
| high cosine, low Jaccard | 46702 | 24834 | 2 | 1.0000 | 0.0062 |
| high cosine, low Jaccard | 46702 | 35146 | 2 | 0.9971 | 0.0063 |
| high cosine, high Jaccard | 46702 | 12319 | 37 | 0.9911 | 0.1602 |
| high cosine, high Jaccard | 46702 | 35209 | 32 | 0.9919 | 0.1538 |
| high cosine, high Jaccard | 42727 | 30044 | 31 | 0.9907 | 0.1512 |
| high Jaccard, lower cosine | 8723 | 12354 | 56 | 0.8357 | 0.4870 |
| high Jaccard, lower cosine | 8723 | 13015 | 51 | 0.9182 | 0.4857 |
| high Jaccard, lower cosine | 8723 | 14542 | 53 | 0.8410 | 0.4732 |

Correlation between cosine and Jaccard over 240,537 pairs with overlap >= 2: Pearson -0.0819, Spearman -0.2375 (Pearson over all pairs: -0.2206). The association is weak and negative, so the metrics are not interchangeable. Part of this is mechanical: small overlaps give both low Jaccard and extreme cosines. Pairs sharing the same target are not independent, so no significance test is reported.

### 5.9 High agreement, low relative overlap

*Data: descriptive, full cleaned data.*

**Criteria.** Cosine >= 0.98, mean absolute rating difference <= 0.5 star, at least 6 co-rated books, and overlap at most 10% of **each** history. The rating-difference condition is needed because cosine alone does not show that ratings are close. 7,857 pairs qualify; the largest-overlap one per target is shown.

| User A (target) | User B | A total | B total | Co-rated | Cosine | Mean abs. diff. | Jaccard | % of A | % of B |
|---|---|---|---|---|---|---|---|---|---|
| 46702 | 597 | 135 | 132 | 13 | 0.9880 | 0.3846 | 0.0512 | 9.6296 | 9.8485 |
| 42727 | 119 | 121 | 137 | 12 | 0.9877 | 0.4167 | 0.0488 | 9.9174 | 8.7591 |
| 42079 | 192 | 114 | 111 | 11 | 0.9914 | 0.3636 | 0.0514 | 9.6491 | 9.9099 |
| 8527 | 3519 | 103 | 155 | 10 | 0.9863 | 0.5000 | 0.0403 | 9.7087 | 6.4516 |
| 3324 | 2990 | 90 | 102 | 9 | 0.9904 | 0.3333 | 0.0492 | 10.0000 | 8.8235 |
| 8723 | 376 | 85 | 144 | 8 | 0.9852 | 0.3750 | 0.0362 | 9.4118 | 5.5556 |

Agreement is computed only on the common books, while relative overlap divides by everything each user rated. The two can therefore differ widely: these users agree on a small shared part, and nothing is known about their agreement on books only one of them rated. Source: `high_agreement_low_relative_overlap.csv`.

### 5.10 Q1.4 Can cosine be 1.0 while Jaccard is very low?

*Data: constructed example and descriptive full data.*

**Yes.** Cosine is 1 when the two co-rated vectors are proportional; Jaccard depends only on set sizes.

Let u and v each have rated 100 books, sharing 2, with u = (4, 2) and v = (4, 2) on them.

- Cosine = (16 + 4) / (sqrt(20) x sqrt(20)) = **1.0**
- Jaccard = 2 / (100 + 100 - 2) = 2/198 = **0.0101**

Even v = (2, 1) gives cosine (8 + 2) / (sqrt(20) x sqrt(5)) = 1.0, although the ratings differ.

**Dataset example:** users 46702 and 24834 share 2 books with ratings (3, 3) and (5, 5). Cosine is exactly 1.0; Jaccard = 2 / (135 + 189 - 2) = 0.0062. Among pairs with overlap >= 2, 7,647 have cosine exactly 1. The two metrics answer different questions.

### 5.11 Q1.5 Should a neighbor with 30 shared ratings always be preferred over one with 3?

*Data: constructed example and descriptive full data.*

**No.** Overlap tells how much evidence there is, not what the evidence says.

Suppose the target rated 3 books (4, 5, 3) in common with A, and A gave (4, 5, 3): cosine 1.0. With B, the 30 common books are 15 where the target gave 5 and B gave 1, and 15 where the target gave 1 and B gave 5:

cosine = (30 x 5) / (sqrt(15 x 25 + 15 x 1) x sqrt(15 x 1 + 15 x 25)) = 150 / 390 = **0.3846**

B has much more evidence, and it shows strong disagreement, so B should not be preferred as a positive neighbor. A's perfect score, however, rests on only 3 books and should not be fully trusted either. In the data, target 8723 has a 59-book neighbor with cosine 0.9174 and a 2-book neighbor with cosine 0.9939; the higher score has far less support. Neighborhood selection should weigh overlap and agreement together (and check agreement with mean-centered ratings).

### 5.12 Q1.6 Does adding co-rated items necessarily increase cosine?

*Data: constructed example and descriptive full data.*

**No.** A new item adds r_u x r_v to the numerator and also adds to both norms. Cosine can rise or fall depending on whether the new pair of ratings agrees with the existing direction.

| Step | u | v | Cosine |
|---|---|---|---|
| 1 item | (5) | (5) | 25 / 25 = 1.0000 |
| add (1, 5) | (5, 1) | (5, 5) | 30 / (sqrt(26) x sqrt(50)) = 0.8321 |
| add (5, 5) | (5, 1, 5) | (5, 5, 5) | 55 / (sqrt(51) x sqrt(75)) = 0.8893 |

**Dataset evidence:** for users 8723 and 12944, adding their 59 common books one at a time raises cosine 37 times and lowers it 21 times. Books are added in `book_id` order, which is arbitrary and not a time order.

![Running cosine](results/figures/running_cosine_example.png)

### 5.13 Similarity evidence from training data only

*Data: training split only. Same targets, thresholds and formulas as above. Validation and test ratings are not used. Files are in `results/training_only/`.*

3,824,946 training ratings give 229,683 pairs with at least one co-rated book (full data: 281,730). Median overlap is 3 (full: 5); maximum is 33 (full: 59).

| Co-rated books | Full data (pairs) | Training only (pairs) |
|---|---|---|
| 1 | 41193 | 65569 |
| 2-5 | 100179 | 118028 |
| 6-29 | 138704 | 46075 |
| 30+ | 1654 | 11 |

**Low overlap, high cosine** (42,389 qualifying pairs):

| Target | Neighbor | Target total | Neighbor total | Co-rated | Cosine | Mean abs. diff. | Jaccard | Rel. target | Rel. neighbor |
|---|---|---|---|---|---|---|---|---|---|
| 3324 | 23739 | 57 | 68 | 2 | 0.9939 | 1.5000 | 0.0163 | 0.0351 | 0.0294 |
| 8527 | 38029 | 67 | 52 | 2 | 0.9939 | 1.5000 | 0.0171 | 0.0299 | 0.0385 |
| 46702 | 30342 | 85 | 73 | 2 | 1.0000 | 1.0000 | 0.0128 | 0.0235 | 0.0274 |
| 8723 | 14657 | 57 | 76 | 3 | 0.9981 | 1.0000 | 0.0231 | 0.0526 | 0.0395 |
| 42727 | 17797 | 74 | 52 | 2 | 1.0000 | 2.0000 | 0.0161 | 0.0270 | 0.0385 |
| 42079 | 38873 | 74 | 78 | 2 | 0.9939 | 0.5000 | 0.0133 | 0.0270 | 0.0256 |

**Largest overlap per target** (chosen without looking at cosine; not every one reaches 30 books):

| Target | Neighbor | Target total | Neighbor total | Co-rated | Cosine | Mean abs. diff. | Jaccard | Rel. target | Rel. neighbor |
|---|---|---|---|---|---|---|---|---|---|
| 8723 | 10523 | 57 | 91 | 33 | 0.9412 | 0.9394 | 0.2870 | 0.5789 | 0.3626 |
| 46702 | 47335 | 85 | 72 | 26 | 0.9732 | 1.2308 | 0.1985 | 0.3059 | 0.3611 |
| 42727 | 45834 | 74 | 95 | 21 | 0.9665 | 0.8571 | 0.1419 | 0.2838 | 0.2211 |
| 8527 | 25910 | 67 | 72 | 16 | 0.9550 | 1.0625 | 0.1301 | 0.2388 | 0.2222 |
| 3324 | 46398 | 57 | 106 | 16 | 0.9617 | 1.0625 | 0.1088 | 0.2807 | 0.1509 |
| 42079 | 16192 | 74 | 105 | 15 | 0.9894 | 0.5333 | 0.0915 | 0.2027 | 0.1429 |

**High agreement, low relative overlap** (1,954 qualifying pairs; one per target where available, giving 4 examples):

| Target | Neighbor | Target total | Neighbor total | Co-rated | Cosine | Mean abs. diff. | Jaccard | Rel. target | Rel. neighbor |
|---|---|---|---|---|---|---|---|---|---|
| 46702 | 7 | 85 | 98 | 8 | 0.9837 | 0.5000 | 0.0457 | 0.0941 | 0.0816 |
| 42727 | 249 | 74 | 74 | 7 | 0.9897 | 0.4286 | 0.0496 | 0.0946 | 0.0946 |
| 42079 | 251 | 74 | 90 | 7 | 0.9894 | 0.4286 | 0.0446 | 0.0946 | 0.0778 |
| 8527 | 2812 | 67 | 68 | 6 | 0.9858 | 0.5000 | 0.0465 | 0.0896 | 0.0882 |

**Cosine by overlap:**

| overlap | pairs | median_cosine | p05 | p95 | std | percent_ge_0_99 |
|---|---|---|---|---|---|---|
| 1 | 65569 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100.0000 |
| 2-5 | 118028 | 0.9806 | 0.8811 | 1.0000 | 0.0435 | 35.9144 |
| 6-9 | 36318 | 0.9660 | 0.8920 | 0.9929 | 0.0337 | 8.6706 |
| 10-19 | 9532 | 0.9554 | 0.8906 | 0.9857 | 0.0310 | 1.9198 |
| 20-29 | 225 | 0.9337 | 0.8175 | 0.9699 | 0.0485 | 0.0000 |
| 30+ | 11 | 0.9247 | 0.8050 | 0.9526 | 0.0617 | 0.0000 |

**Cosine vs. Jaccard:** Pearson -0.1671, Spearman -0.3434 over pairs with overlap >= 2. Case counts (thresholds recomputed from training pairs): high cosine, low Jaccard: 34,996; high cosine, high Jaccard: 2; high Jaccard, lower cosine: 1,559.

## 6. Integrated Discussion
**Distribution and user behavior.** Ratings are mostly 3-5 and users differ in how they use the scale (Part 1). Raw cosine does not remove a user's mean, so these positive values push it towards 1. This explains how pairs can score very high while their ratings differ.

**Sparsity.** A very sparse matrix means two users usually share few books. Removing validation and test ratings makes this worse: median overlap falls from 5 to 3, and pairs with 30 or more co-rated books fall from 1,654 to 11. Full-data results therefore overstate the evidence a training-time model will have.

**Reliability.** High cosine alone is weak evidence: at 2-5 co-rated books, 35.91% of training pairs reach 0.99. Jaccard shows how much of the two histories is shared but not whether ratings agree. Popular books (Part 1) account for a large part of all ratings, so shared items may often be popular ones; this was not tested.

**Later neighborhood-based CF** should therefore examine overlap together with agreement, and consider mean-centered measures. Their effect on prediction accuracy has not been measured here.

## 7. Key Findings
- 98.88% of the user-book matrix is unobserved.
- 68.97% of ratings are 4 or 5; the peak is at 4.
- The top 10% of books receive 53.20% of ratings.
- Strict / moderate / generous: 30.60% / 39.30% / 30.10%.
- Activity and average rating are only very weakly related (r = -0.083).
- Equal averages can hide very different rating behavior.
- 50.18% of eligible pairs (full data) share 5 books or fewer; only 0.59% share 30 or more.
- Median raw cosine is 0.9778 at 2-5 books and 0.9572 at 30+.
- Cosine and Jaccard are weakly, negatively associated (Spearman -0.2375).
- Very high cosine is common and often rests on little evidence.
- On training data, median overlap is 3 books and the largest overlap among the target pairs is 33.

## 8. Limitations
- Only popular books are included, so results may not generalize to niche items.
- Users have between 19 and 200 ratings here, a narrow range that may reflect how the data were collected and may weaken activity effects.
- No timestamps, so changes in behavior over time cannot be studied.
- Unobserved ratings are unlikely to be missing at random.
- Categories depend on the chosen 0.5 sigma width.
- The pair analysis is a sample and favors users with larger overlaps.
- Part 2 covers six target users only, and its thresholds are analyst choices.
- Raw cosine is not mean-centered.
- The split is random rather than time-based, so it does not simulate predicting future ratings.
- Coverage protection makes validation and test sampling slightly non-uniform.

## 9. Conclusion
Averages, distributions and raw cosine can each mislead on their own. Ratings are positively skewed, users use the scale differently, the matrix is very sparse and many high similarities rest on few books. Jaccard adds information about shared history but not about agreement. The shared split fixes the data for later experiments, where similarity must be built from training observations.
