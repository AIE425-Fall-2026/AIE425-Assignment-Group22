# AIE425 Section 1, Part 2: Co-Rating Evidence and Similarity Reliability

## 1. Objective
Investigate whether the number of common ratings is sufficient evidence for trusting a similarity score.

## 2. Dataset and methodology
All 5,976,479 cleaned Goodbooks-10k ratings (same loader and cleaning rules as Part 1). This is a **descriptive full-data** analysis: it includes ratings that the shared split later assigns to validation and test, so it must not be used to fit or tune models. Training-only results are in `section1_combined_report.md` and `results/training_only/`.

For users u and v, with C the books both rated:

- Raw cosine = sum over C of r_u x r_v / (sqrt(sum over C of r_u^2) x sqrt(sum over C of r_v^2))
- Jaccard = |C| / (|I_u| + |I_v| - |C|)
- Relative overlap for u = |C| / |I_u|

Both measures are implemented in the script with pandas joins and sums. Missing ratings are never zero. With no co-rated book, cosine is undefined and the pair is excluded.

## 3. Target users and candidate neighbors
2 target users were drawn at random (seed 425) from each Part 1 rater category. Every other user with at least one co-rated book is an eligible candidate: 281,730 target-candidate pairs.

| target_user_id | category | ratings | candidates | median_overlap | max_overlap | pairs_30_plus |
|---|---|---|---|---|---|---|
| 3324 | strict | 90 | 35238 | 2.0 | 32 | 1 |
| 8527 | strict | 103 | 44600 | 2.0 | 27 | 0 |
| 46702 | moderate | 135 | 48509 | 7.0 | 59 | 394 |
| 8723 | moderate | 85 | 51993 | 10.0 | 59 | 866 |
| 42727 | generous | 121 | 51479 | 9.0 | 45 | 390 |
| 42079 | generous | 114 | 49911 | 6.0 | 33 | 3 |

## 4. Co-rating overlap statistics
Median overlap is 5 books and the maximum is 59.

| Group | Co-rated books | Pairs | % of pairs |
|---|---|---|---|
| single | 1 | 41,193 | 14.62 |
| low | 2-5 | 100,179 | 35.56 |
| medium | 6-29 | 138,704 | 49.23 |
| high | 30+ | 1,654 | 0.59 |

Full table: `results/tables/corating_overlap_statistics.csv`.

## 5. Five or more low-overlap, high-cosine counterexamples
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

## 6. Large-overlap pairs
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

## 7. Jaccard similarity
Cosine measures agreement in the **direction of rating values** on common books. Jaccard measures overlap of the **sets of rated books** and ignores the values. In the low-overlap examples Jaccard is at most 0.0189; in the large-overlap pairs it is at least 0.1294. Selected pairs are listed in `cosine_vs_jaccard.csv`.

![Comparison](results/figures/cosine_vs_jaccard_comparison.png)

## 8. Cosine vs. overlap
![Scatter](results/figures/cosine_vs_overlap_scatter.png)

- **High cosine at low overlap?** Yes: 31.25% of 2-5 book pairs reach 0.99, against 0.48% of 30+ pairs.
- **More stable with overlap?** The range narrows markedly from 2-5 to 20-29 books. There are far fewer pairs at large overlap, which also affects the visible spread.
- **Suspicious values?** Yes: perfect or near-perfect scores resting on one or a few books.

The figure uses transparency and a log x-axis; data are in `cosine_vs_overlap_plot_data.csv`.

## 9. High cosine vs. high Jaccard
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

## 10. High agreement, low relative overlap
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

## 11. Analytical questions

### Q1.4 Can cosine be 1.0 while Jaccard is very low?
**Yes.** Cosine is 1 when the two co-rated vectors are proportional; Jaccard depends only on set sizes.

Let u and v each have rated 100 books, sharing 2, with u = (4, 2) and v = (4, 2) on them.

- Cosine = (16 + 4) / (sqrt(20) x sqrt(20)) = **1.0**
- Jaccard = 2 / (100 + 100 - 2) = 2/198 = **0.0101**

Even v = (2, 1) gives cosine (8 + 2) / (sqrt(20) x sqrt(5)) = 1.0, although the ratings differ.

**Dataset example:** users 46702 and 24834 share 2 books with ratings (3, 3) and (5, 5). Cosine is exactly 1.0; Jaccard = 2 / (135 + 189 - 2) = 0.0062. Among pairs with overlap >= 2, 7,647 have cosine exactly 1. The two metrics answer different questions.

### Q1.5 Should a neighbor with 30 shared ratings always be preferred over one with 3?
**No.** Overlap tells how much evidence there is, not what the evidence says.

Suppose the target rated 3 books (4, 5, 3) in common with A, and A gave (4, 5, 3): cosine 1.0. With B, the 30 common books are 15 where the target gave 5 and B gave 1, and 15 where the target gave 1 and B gave 5:

cosine = (30 x 5) / (sqrt(15 x 25 + 15 x 1) x sqrt(15 x 1 + 15 x 25)) = 150 / 390 = **0.3846**

B has much more evidence, and it shows strong disagreement, so B should not be preferred as a positive neighbor. A's perfect score, however, rests on only 3 books and should not be fully trusted either. In the data, target 8723 has a 59-book neighbor with cosine 0.9174 and a 2-book neighbor with cosine 0.9939; the higher score has far less support. Neighborhood selection should weigh overlap and agreement together (and check agreement with mean-centered ratings).

### Q1.6 Does adding co-rated items necessarily increase cosine?
**No.** A new item adds r_u x r_v to the numerator and also adds to both norms. Cosine can rise or fall depending on whether the new pair of ratings agrees with the existing direction.

| Step | u | v | Cosine |
|---|---|---|---|
| 1 item | (5) | (5) | 25 / 25 = 1.0000 |
| add (1, 5) | (5, 1) | (5, 5) | 30 / (sqrt(26) x sqrt(50)) = 0.8321 |
| add (5, 5) | (5, 1, 5) | (5, 5, 5) | 55 / (sqrt(51) x sqrt(75)) = 0.8893 |

**Dataset evidence:** for users 8723 and 12944, adding their 59 common books one at a time raises cosine 37 times and lowers it 21 times. Books are added in `book_id` order, which is arbitrary and not a time order.

![Running cosine](results/figures/running_cosine_example.png)

## 12. Key findings
- 50.18% of eligible pairs share 5 books or fewer; only 0.59% share 30 or more.
- Median raw cosine is 0.9778 at 2-5 books and 0.9572 at 30+.
- Cosine and Jaccard are weakly, negatively associated (Spearman -0.2375).
- Very high cosine is common and often rests on little evidence.

## 13. Limitations
- Six target users are a small sample; results describe these targets, not all user pairs.
- Thresholds are analyst choices.
- Full-data descriptive analysis, so no claim about predictive accuracy.
- Only popular books are in the dataset, which likely raises overlap compared with a full catalogue.
- Raw cosine is not mean-centered.

## 14. Conclusion (diagnostic summary of Section ONE)
**Is raw cosine alone trustworthy evidence?** No. It is high for most pairs, equals 1 automatically with one common book, and ignores how little of each history is shared.

**Overlap size** determines how much support a score has. Small overlaps produce extreme values; large overlaps still need the agreement itself to be examined.

**Jaccard** adds information about how much of the two reading histories is shared, which cosine cannot see. It says nothing about whether the ratings agree.

**Characteristics likely to affect later neighborhood CF experiments:** a very sparse matrix, mostly small overlaps, positively skewed ratings, different personal rating scales, and popularity concentration (see Part 1).
