# Section 2, Part 2: Item-Based CF: Reliability and Prediction Stability

## 1. Objective
Investigate whether item-based collaborative filtering is more reliable and computationally efficient than the user-based method of Part 1.

## 2. Experimental setup and saved split
The saved Section 1 split (seed 425) is loaded with `load_data_split()`, which checks file hashes; it is not recreated. Similarities, user means and popularity use **training ratings only**. beta and k are selected on **validation**. Test ratings are used only for final evaluation. No model is refitted on train + validation here.

## 3. Target-item selection
Ten books were drawn at random (seed 425) from each popularity pool, restricted to books with at least 5 validation and 5 test ratings. Only counts were used for eligibility, never ratings or errors.

## 4. Frequent and infrequent definitions
- **Frequent:** training count >= 757 (90th percentile).
- **Infrequent:** training count <= 100 (25th percentile).

| book_id | title | popularity_group | train_ratings | validation_ratings | test_ratings |
|---|---|---|---|---|---|
| 14 | Animal Farm | frequent | 9084 | 2257 | 2987 |
| 89 | The Princess Bride  | frequent | 3928 | 987 | 1187 |
| 99 | Fifty Shades Darker (Fifty Shades, #2) | frequent | 2851 | 729 | 872 |
| 177 | Crime and Punishment | frequent | 3015 | 757 | 907 |
| 218 | Bared to You (Crossfire, #1) | frequent | 1341 | 308 | 399 |
| 618 | The Hound of the Baskervilles | frequent | 1333 | 355 | 405 |
| 768 | Shutter Island | frequent | 972 | 254 | 300 |
| 786 | Falling Up | frequent | 932 | 255 | 297 |
| 941 | The Hours | frequent | 1065 | 258 | 324 |
| 986 | The Girl Who Loved Tom Gordon | frequent | 1027 | 232 | 349 |
| 5336 | The First American: The Life and Times of Benjamin Franklin | infrequent | 85 | 19 | 26 |
| 6655 | The Candymakers (The Candymakers, #1) | infrequent | 69 | 28 | 23 |
| 7091 | Rise of the Elgen (Michael Vey, #2) | infrequent | 77 | 17 | 32 |
| 7246 | Loser | infrequent | 94 | 27 | 40 |
| 7762 | Mornings in Jenin | infrequent | 87 | 30 | 22 |
| 8663 | Locke & Key, Vol. 6: Alpha & Omega | infrequent | 84 | 28 | 29 |
| 8815 | Story of the Eye | infrequent | 59 | 14 | 19 |
| 9244 | Fire Burn and Cauldron Bubble (Jolie Wilkins, #1) | infrequent | 73 | 13 | 24 |
| 9324 | Capital | infrequent | 73 | 24 | 21 |
| 9685 | Cape Fear | infrequent | 94 | 32 | 26 |

The groups differ by more than a factor of ten in training count. "Infrequent" is relative: these books still have dozens of raters.

## 5. Adjusted cosine
With U the users who rated both i and j, and d_ui = r_ui - mean_u (training mean of user u):

sim(i,j) = sum_U d_ui d_uj / ( sqrt(sum_U d_ui^2) x sqrt(sum_U d_uj^2) )

Pairs with fewer than 2 common raters or a zero denominator are undefined and excluded; a book is never its own neighbor. Missing ratings are not used.

## 6. Item similarity results (training data)
106,819 target-candidate pairs share at least one rater: 26,425 are undefined and 43,537 negative. Only positive pairs can enter a neighborhood.

![item_similarity_distribution.png](../figures/item_similarity_distribution.png)

Many pairs sit at exactly -1 or +1 before discounting; discounting pulls low-overlap values towards zero.

![item_overlap_vs_similarity.png](../figures/item_overlap_vs_similarity.png)

Extreme values occur at small overlap; the spread narrows as common raters increase.

## 7. Top-10 similar items
Full lists: `outputs/item_similarity_top10.csv`. Most similar item per target, without discounting:

| target_title | candidate_title | similarity | common_raters | candidate_train_ratings |
|---|---|---|---|---|
| Animal Farm | Making Faces | 1 | 7 | 207 |
| The Princess Bride  | His Last Bow: 8 Stories | 1 | 9 | 126 |
| Fifty Shades Darker (Fifty Shades, #2) | Lady and the Tramp | 1 | 8 | 242 |
| Crime and Punishment | Children of God (The Sparrow, #2) | 1 | 7 | 139 |
| Bared to You (Crossfire, #1) | Girl Online (Girl Online, #1) | 1 | 6 | 105 |
| The Hound of the Baskervilles | Unnatural Death (Lord Peter Wimsey, #3) | 1 | 7 | 127 |
| Shutter Island | Girls in Pants: The Third Summer of the Sisterhood (Sisterhood, #3) | 1 | 5 | 448 |
| Falling Up | The Six Wives of Henry VIII | 1 | 6 | 304 |
| The Hours | Zorba the Greek | 1 | 5 | 175 |
| The Girl Who Loved Tom Gordon | The A.B.C. Murders (Hercule Poirot, #13) | 1 | 5 | 373 |
| The First American: The Life and Times of Benjamin Franklin | The Screwtape Letters | 1 | 7 | 1585 |
| The Candymakers (The Candymakers, #1) | The Penderwicks on Gardam Street (The Penderwicks, #2) | 1 | 5 | 97 |
| Rise of the Elgen (Michael Vey, #2) | The Power of Six (Lorien Legacies, #2) | 1 | 7 | 615 |
| Loser | Emma | 1 | 4 | 3597 |
| Mornings in Jenin | Interpreter of Maladies | 1 | 4 | 1209 |
| Locke & Key, Vol. 6: Alpha & Omega | Coraline | 1 | 8 | 2042 |
| Story of the Eye | 'Salem's Lot | 1 | 4 | 2144 |
| Fire Burn and Cauldron Bubble (Jolie Wilkins, #1) | It | 1 | 5 | 3164 |
| Capital | The Subtle Knife (His Dark Materials, #2) | 1 | 5 | 2238 |
| Cape Fear | Where the Sidewalk Ends | 1 | 6 | 5261 |

The undiscounted lists are unreliable: the median number of common raters among all top-10 entries is 4. With beta = 40:

| target_title | candidate_title | similarity | weight | common_raters |
|---|---|---|---|---|
| Animal Farm | Animal Farm / 1984 | 0.66 | 0.66 | 309 |
| The Princess Bride  | The Complete Calvin and Hobbes | 0.63 | 0.63 | 45 |
| Fifty Shades Darker (Fifty Shades, #2) | Fifty Shades Trilogy (Fifty Shades, #1-3) | 0.88 | 0.88 | 90 |
| Crime and Punishment | The Complete Stories | 0.67 | 0.58 | 35 |
| Bared to You (Crossfire, #1) | Reflected in You (Crossfire, #2) | 0.66 | 0.66 | 551 |
| The Hound of the Baskervilles | The Complete Sherlock Holmes, Vol 2 | 0.81 | 0.81 | 42 |
| Shutter Island | Different Seasons | 0.52 | 0.52 | 62 |
| Falling Up | A Light in the Attic | 0.74 | 0.74 | 461 |
| The Hours | White Noise | 0.46 | 0.44 | 38 |
| The Girl Who Loved Tom Gordon | Blockade Billy | 0.67 | 0.56 | 33 |
| The First American: The Life and Times of Benjamin Franklin | The Girl with the Dragon Tattoo (Millennium, #1) | 0.53 | 0.28 | 21 |
| The Candymakers (The Candymakers, #1) | The Lightning Thief (Percy Jackson and the Olympians, #1) | 0.61 | 0.28 | 18 |
| Rise of the Elgen (Michael Vey, #2) | The Prisoner of Cell 25 (Michael Vey, #1) | 0.75 | 0.75 | 41 |
| Loser | The Giver (The Giver, #1) | 0.32 | 0.24 | 30 |
| Mornings in Jenin | The Fault in Our Stars | 0.67 | 0.40 | 24 |
| Locke & Key, Vol. 6: Alpha & Omega | Locke & Key, Vol. 1: Welcome to Lovecraft | 0.89 | 0.89 | 42 |
| Story of the Eye | To the Lighthouse | 0.72 | 0.16 | 9 |
| Fire Burn and Cauldron Bubble (Jolie Wilkins, #1) | Twilight (Twilight, #1) | 0.43 | 0.30 | 28 |
| Capital | The Rosie Project (Don Tillman, #1) | 0.52 | 0.20 | 15 |
| Cape Fear | The Odessa File | 0.65 | 0.31 | 19 |

Example list for "Animal Farm", before:

| rank | candidate_title | similarity | common_raters |
|---|---|---|---|
| 1 | Making Faces | 1 | 7 |
| 2 | Inside of a Dog: What Dogs See, Smell, and Know | 1 | 5 |
| 3 | Heartless | 1 | 4 |
| 4 | Forever Black (Forever, #1) | 1 | 3 |
| 5 | Left Drowning (Left Drowning, #1) | 1 | 3 |
| 6 | The Murderer's Daughters | 1 | 3 |
| 7 | Crimson Shore (Pendergast, #15) | 1 | 3 |
| 8 | Si-cology 1: Tales and Wisdom from Duck Dynasty’s Favorite Uncle | 1 | 3 |
| 9 | Blood Defense (Samantha Brinkman, #1) | 1 | 3 |
| 10 | Command Authority (Jack Ryan Universe, #16) | 1 | 3 |

and after discounting:

| rank | candidate_title | similarity | weight | common_raters |
|---|---|---|---|---|
| 1 | Animal Farm / 1984 | 0.66 | 0.66 | 309 |
| 2 | ثلاثية غرناطة | 0.47 | 0.47 | 46 |
| 3 | 1984 | 0.47 | 0.47 | 3588 |
| 4 | Lone Wolf | 0.46 | 0.46 | 48 |
| 5 | Bad Science | 0.44 | 0.44 | 43 |
| 6 | Earth Abides | 0.44 | 0.44 | 40 |
| 7 | Mercy | 0.43 | 0.43 | 48 |
| 8 | The Overcoat | 0.62 | 0.42 | 27 |
| 9 | Startide Rising (The Uplift Saga, #2) | 0.41 | 0.41 | 51 |
| 10 | Cabal | 0.52 | 0.40 | 31 |

Discounting replaces tiny-overlap matches with books supported by many more readers. It does not guarantee sensible neighbors, especially for infrequent targets.

## 8. Prediction methodology
prediction = mean_u + sum(w x (r_uj - mean_u)) / sum(|w|), over similar items j the user rated in training, with w the (discounted) similarity, positive values only, clipped to [1, 5]. No fallback is used; an empty neighborhood gives "unavailable". The equation was not supplied by course material, so two readings of the neighborhood are reported:
- **fixed_list:** only the target's global top-k similar items can contribute (literal reading of the top-10 list).
- **rated_topk:** the k most similar items among those the user rated (usual textbook method).

## 9. Item-based MAE, RMSE and coverage
**Test, no discounting, k = 10:**

| mode | group | requested | successful | failed | coverage_percent | mae | rmse |
|---|---|---|---|---|---|---|---|
| fixed_list | frequent | 8027 | 120 | 7907 | 1.49 | 0.96 | 1.36 |
| fixed_list | infrequent | 262 | 90 | 172 | 34.35 | 0.73 | 1.02 |
| fixed_list | all | 8289 | 210 | 8079 | 2.53 | 0.86 | 1.22 |
| rated_topk | frequent | 8027 | 8027 | 0 | 100.00 | 0.70 | 0.91 |
| rated_topk | infrequent | 262 | 261 | 1 | 99.62 | 0.64 | 0.80 |
| rated_topk | all | 8289 | 8288 | 1 | 99.99 | 0.70 | 0.91 |

**Test, validation-selected beta and k:**

| mode | group | requested | successful | failed | coverage_percent | mae | rmse |
|---|---|---|---|---|---|---|---|
| fixed_list | frequent | 8027 | 5435 | 2592 | 67.71 | 0.63 | 0.93 |
| fixed_list | infrequent | 262 | 255 | 7 | 97.33 | 0.62 | 0.82 |
| fixed_list | all | 8289 | 5690 | 2599 | 68.65 | 0.63 | 0.92 |
| rated_topk | frequent | 8027 | 8027 | 0 | 100.00 | 0.67 | 0.87 |
| rated_topk | infrequent | 262 | 261 | 1 | 99.62 | 0.59 | 0.76 |
| rated_topk | all | 8289 | 8288 | 1 | 99.99 | 0.67 | 0.86 |

The fixed list almost never applies without discounting, because its ten neighbors are obscure books that few users rated. Its MAE is measured on far fewer and different pairs, so it is not directly comparable with rated_topk. Predictions with their similar items and weights are in `outputs/item_prediction_results.csv`.

## 10. Comparison with the best user-based method
Part 1 selected on validation: **Pearson, beta = 40, k = 40, per-book neighborhood**, mean-centered prediction. That configuration is frozen and applied to the same pairs as the item method, using training data only for both. Part 1 files are unchanged. The fixed-list variant of Part 1 is also shown.

Part 1's saved predictions cover only 11 of these test pairs (MAE item 0.61, user 0.62). They were also refitted on train + validation, so this intersection is not an equal-data comparison and supports no conclusion.

## 11. Paired evaluation on identical observations
Up to 50 pairs per target book were sampled with seed 425 from each split. MAE/RMSE are over each method's successful predictions; `common` columns use exactly the pairs both main methods predicted.

| split | group | method | requested | successful | failed | coverage_percent | mae | rmse | common_pairs | common_mae | common_rmse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | frequent | user-based (per book) | 500 | 498 | 2 | 99.60 | 0.67 | 0.85 | 498.00 | 0.67 | 0.85 |
| validation | frequent | user-based (fixed list) | 500 | 445 | 55 | 89.00 | 0.76 | 0.98 | n/a | n/a | n/a |
| validation | frequent | item-based (selected) | 500 | 500 | 0 | 100.00 | 0.67 | 0.87 | 498.00 | 0.67 | 0.87 |
| validation | infrequent | user-based (per book) | 232 | 229 | 3 | 98.71 | 0.67 | 0.87 | 229.00 | 0.67 | 0.87 |
| validation | infrequent | user-based (fixed list) | 232 | 57 | 175 | 24.57 | 0.73 | 1.07 | n/a | n/a | n/a |
| validation | infrequent | item-based (selected) | 232 | 232 | 0 | 100.00 | 0.68 | 0.91 | 229.00 | 0.69 | 0.91 |
| validation | all | user-based (per book) | 732 | 727 | 5 | 99.32 | 0.67 | 0.85 | 727.00 | 0.67 | 0.85 |
| validation | all | user-based (fixed list) | 732 | 502 | 230 | 68.58 | 0.75 | 0.99 | n/a | n/a | n/a |
| validation | all | item-based (selected) | 732 | 732 | 0 | 100.00 | 0.67 | 0.88 | 727.00 | 0.68 | 0.88 |
| test | frequent | user-based (per book) | 500 | 497 | 3 | 99.40 | 0.65 | 0.82 | 497.00 | 0.65 | 0.82 |
| test | frequent | user-based (fixed list) | 500 | 457 | 43 | 91.40 | 0.71 | 0.94 | n/a | n/a | n/a |
| test | frequent | item-based (selected) | 500 | 500 | 0 | 100.00 | 0.65 | 0.82 | 497.00 | 0.65 | 0.82 |
| test | infrequent | user-based (per book) | 262 | 258 | 4 | 98.47 | 0.59 | 0.76 | 257.00 | 0.59 | 0.76 |
| test | infrequent | user-based (fixed list) | 262 | 66 | 196 | 25.19 | 0.62 | 0.81 | n/a | n/a | n/a |
| test | infrequent | item-based (selected) | 262 | 261 | 1 | 99.62 | 0.59 | 0.76 | 257.00 | 0.59 | 0.75 |
| test | all | user-based (per book) | 762 | 755 | 7 | 99.08 | 0.63 | 0.80 | 754.00 | 0.63 | 0.80 |
| test | all | user-based (fixed list) | 762 | 523 | 239 | 68.64 | 0.70 | 0.92 | n/a | n/a | n/a |
| test | all | item-based (selected) | 762 | 761 | 1 | 99.87 | 0.63 | 0.80 | 754.00 | 0.63 | 0.80 |

- **Validation:** common RMSE 0.854 (user) vs 0.882 (item). Mean squared-error difference (item minus user) 0.048, bootstrap 95% interval [0.006, 0.089].
- **Test:** common RMSE 0.800 vs 0.800; difference 0.000, interval [-0.032, 0.033].

The small user-based advantage on validation does not appear on test. The bootstrap treats pairs as independent, so the intervals are probably too narrow.

## 12. Substantially different predictions
"Substantial" means a difference of at least 1 star. Only **3 of 754** commonly predicted test pairs qualify, so fewer than five examples exist; the item method had the larger error in 2 of them. All distinct examples are shown.

### Example 1: user 20913, book 8815 (Story of the Eye)
Actual 5; user-based 3.62 (error 1.38); item-based 4.86 (error 0.14). The user has 55 training ratings (SD 0.92).

First (up to 5) user neighbors who rated the book:

| neighbor | Pearson | common items | discounted | rating of target book |
|---|---|---|---|---|
| 51296 | 0.87 | 4 | 0.09 | 3 |
| 1587 | 0.67 | 5 | 0.08 | 4 |
| 11022 | 0.53 | 5 | 0.07 | 2 |
| 1420 | 0.41 | 5 | 0.05 | 3 |
| 10533 | 1.00 | 2 | 0.05 | 5 |

First (up to 5) similar items the user rated:

| item | title | adjusted cosine | common raters | discounted | user's rating |
|---|---|---|---|---|---|
| 7232 | Crash | 1.00 | 2 | 0.05 | 5 |
| 7872 | The Acid House | 0.95 | 2 | 0.05 | 5 |
| 1250 | The Dharma Bums | 0.23 | 6 | 0.04 | 5 |
| 1940 | The Wasp Factory | 0.30 | 3 | 0.02 | 5 |
| 59 | Charlotte's Web | 0.07 | 6 | 0.01 | 3 |

### Example 2: user 31279, book 99 (Fifty Shades Darker (Fifty Shades, #2))
Actual 4; user-based 3.81 (error 0.19); item-based 4.98 (error 0.98). The user has 55 training ratings (SD 0.51).

First (up to 5) user neighbors who rated the book:

| neighbor | Pearson | common items | discounted | rating of target book |
|---|---|---|---|---|
| 26674 | 0.65 | 7 | 0.11 | 2 |
| 15922 | 0.55 | 8 | 0.11 | 3 |
| 17604 | 1.00 | 4 | 0.10 | 3 |
| 46182 | 1.00 | 4 | 0.10 | 5 |
| 6808 | 0.54 | 7 | 0.09 | 1 |

First (up to 5) similar items the user rated:

| item | title | adjusted cosine | common raters | discounted | user's rating |
|---|---|---|---|---|---|
| 96 | Fifty Shades Freed (Fifty Shades, #3) | 0.87 | 1541 | 0.87 | 5 |
| 1979 | Dead Ever After (Sookie Stackhouse, #13) | 0.44 | 88 | 0.44 | 5 |
| 655 | Crossed (Matched, #2) | 0.38 | 132 | 0.38 | 5 |
| 52 | Eclipse (Twilight, #3) | 0.33 | 761 | 0.33 | 5 |
| 3 | Twilight (Twilight, #1) | 0.28 | 916 | 0.28 | 5 |

### Example 3: user 7123, book 99 (Fifty Shades Darker (Fifty Shades, #2))
Actual 2; user-based 2.12 (error 0.12); item-based 3.34 (error 1.34). The user has 93 training ratings (SD 0.82).

First (up to 5) user neighbors who rated the book:

| neighbor | Pearson | common items | discounted | rating of target book |
|---|---|---|---|---|
| 36743 | 0.88 | 10 | 0.22 | 1 |
| 31638 | 0.87 | 10 | 0.22 | 3 |
| 36891 | 0.80 | 10 | 0.20 | 2 |
| 19504 | 0.79 | 10 | 0.20 | 3 |
| 938 | 0.68 | 11 | 0.19 | 3 |

First (up to 5) similar items the user rated:

| item | title | adjusted cosine | common raters | discounted | user's rating |
|---|---|---|---|---|---|
| 843 | Fifty Shades Trilogy (Fifty Shades, #1-3) | 0.88 | 90 | 0.88 | 3 |
| 34 | Fifty Shades of Grey (Fifty Shades, #1) | 0.84 | 1636 | 0.84 | 2 |
| 484 | Choke | 0.41 | 34 | 0.35 | 5 |
| 122 | Wicked: The Life and Times of the Wicked Witch of the West (The Wicked Years, #1) | 0.33 | 210 | 0.33 | 3 |
| 501 | The No. 1 Ladies' Detective Agency  (No. 1 Ladies' Detective Agency, #1) | 0.30 | 57 | 0.30 | 3 |

**Attribution.** Averages for large versus other differences:

| mean of | difference < 1 | difference >= 1 |
|---|---|---|
| user_train_ratings | 73.53 | 67.67 |
| user_rating_std | 0.86 | 0.75 |
| item_train_ratings | 1711.67 | 1920.33 |
| n_item_specific | 34.67 | 20.33 |
| item_contributors | 19.08 | 15.33 |
| median_common_raters_items | 100.26 | 71.17 |
| user_error | 0.63 | 0.56 |
| item_error | 0.63 | 0.82 |

- **Item overlap:** large differences have fewer common raters behind the item similarities on average. In the examples, a similarity near 1 from very few raters can carry a large weight.
- **Neighborhood composition:** large differences have fewer contributing user neighbors and similar items.
- **User behavior:** users in the large cases have slightly fewer training ratings and a lower rating SD on average (table above), which is too little to show an effect. In Example 2 the listed similar items were all rated 5 by the user, so the item method predicts near 5 while the actual rating is 4.
- **Popularity:** the share of large differences is 0.4% (frequent) and 0.4% (infrequent): no visible effect.

With 3 cases, these are observations about individual predictions, not established causes.

![user_vs_item_prediction_comparison.png](../figures/user_vs_item_prediction_comparison.png)

Most points lie near the diagonal: the two methods usually agree.

## 13. Q2.9 Why is user-mean centering appropriate when calculating adjusted cosine similarity between items?
An item vector is filled by **different users with different rating scales**. A generous user raises the ratings of both books and a strict user lowers both, so raw ratings look aligned even when nobody preferred either. Subtracting mean_u leaves "liked more or less than this user usually does". Without it all components are positive and raw cosine is pushed towards 1. (Item-mean centering would remove item differences, not user bias.)

Evidence: training user means range from 1.00 to 5.00 (SD 0.45). For 200 sampled item pairs with at least 100 common raters, median raw cosine is 0.95 and median adjusted cosine 0.00; 50% are negative after centering although raw cosine cannot be. This shows that centering changes the measure; by itself it does not show better prediction.

## 14. Q2.10 Can two items have strongly positive adjusted cosine similarity even when their average ratings are substantially different?
**Yes.** The formula uses each rating's deviation from the **user's** mean, not the item's average. Two books can move together while one sits higher.

*Mathematical illustration (not experimental data).* Users U1, U2, U3 have mean ratings 3, 2.5 and 3 over all their books. They rate item A (5, 4, 4) and item B (4, 3, 3.5), so B is lower for everyone. Deviations: A = (2, 1.5, 1), B = (1, 0.5, 0.5). Adjusted cosine = (2 + 0.75 + 0.5) / (sqrt(7.25) x sqrt(1.5)) = 3.25 / 3.298 = **0.99**, while the item averages are 4.33 and 3.50.

**Real training example:** "The Princess Bride " (mean 4.29) and book 3628 (mean 4.82) differ by 0.52 stars, yet adjusted cosine is 0.63 over 45 common raters. It is the largest gap among target pairs with similarity >= 0.5 and at least 40 common raters (`outputs/q2_10_mean_gap_pairs.csv`).

## 15. Q2.11 Why might an item-based method provide more stable recommendations while still producing inaccurate predictions for particular users?
Item pairs can be supported by hundreds of common raters and change little as data arrives, whereas two users share only a few books. Stability is a property of the similarity table; accuracy also depends on the particular user. A user may dislike a book that most readers of its neighbors like, may have rated few similar items (so one or two ratings decide), or the retained neighbors may be weakly related.

Stability check (diagnostic only): top-10 entries kept when validation ratings are added to training.

| side | group | beta | kept_percent |
|---|---|---|---|
| item | frequent | none | 21.00 |
| item | frequent | 40 | 50.00 |
| item | infrequent | none | 29.00 |
| item | infrequent | 40 | 53.00 |
| user | Part 1 target users | none | 16.67 |
| user | Part 1 target users | 40 | 35.83 |

Item lists kept more entries than the sampled user lists, and discounting helped both, but about half the item entries still changed. So "more stable" is only relative here. Meanwhile large individual errors remain: 2.8% of item predictions miss by 2 stars or more; the worst is user 11898, book 768: actual 1, predicted 4.81 from 20 similar items. Coverage also limits usefulness: the fixed list reaches only 68.6%.

## 16. Q2.12 If item-based CF achieves lower MAE but substantially lower coverage than user-based CF, can it automatically be considered the better algorithm?
**No.** MAE is computed only over pairs a method chose to answer. A method can lower it by declining hard cases. Compare on identical pairs, report coverage, and decide by what the application needs.

Evidence: here the lower test MAE goes with full coverage on both main methods (item 0.626 at 99.9%, user 0.627 at 99.1%), and the difference is negligible, so the premise does not arise for them. It does for the item fixed list: its test MAE is 0.633 against 0.667 for rated_topk, but it answers only 68.6% of requests (common-pair results are in the test CSV). The user-based fixed list has coverage 68.6% and MAE 0.702.

## 17. Item-based significance weighting
Common raters are counted per pair on training data. The Part 1 function is reused unchanged: DS = similarity x min(common / beta, 1), beta in {5, 10, 20, 40}. Sign is preserved; undefined stays undefined; lists are re-ranked and only positive weights are kept.

## 18. Results for beta = 5, 10, 20, 40 (validation, k = 10)
| mode | group | beta | coverage_percent | mae | rmse | common_pairs | common_rmse |
|---|---|---|---|---|---|---|---|
| fixed_list | frequent | none | 1.77 | 0.83 | 1.17 | 8 | 1.32 |
| fixed_list | frequent | 5 | 2.42 | 0.95 | 1.33 | 8 | 1.32 |
| fixed_list | frequent | 10 | 15.35 | 0.40 | 0.75 | 8 | 0.79 |
| fixed_list | frequent | 20 | 21.92 | 0.44 | 0.78 | 8 | 0.81 |
| fixed_list | frequent | 40 | 42.93 | 0.51 | 0.81 | 8 | 0.81 |
| fixed_list | infrequent | none | 31.47 | 1.00 | 1.39 | 44 | 1.34 |
| fixed_list | infrequent | 5 | 46.55 | 0.77 | 1.13 | 44 | 1.24 |
| fixed_list | infrequent | 10 | 65.95 | 0.73 | 1.14 | 44 | 1.06 |
| fixed_list | infrequent | 20 | 75.00 | 0.73 | 1.11 | 44 | 1.05 |
| fixed_list | infrequent | 40 | 76.72 | 0.71 | 1.11 | 44 | 1.05 |
| fixed_list | all | none | 2.81 | 0.90 | 1.26 | 52 | 1.34 |
| fixed_list | all | 5 | 3.97 | 0.88 | 1.25 | 52 | 1.26 |
| fixed_list | all | 10 | 17.12 | 0.45 | 0.81 | 52 | 1.02 |
| fixed_list | all | 20 | 23.78 | 0.47 | 0.83 | 52 | 1.02 |
| fixed_list | all | 40 | 44.11 | 0.52 | 0.83 | 52 | 1.02 |
| rated_topk | frequent | none | 100.00 | 0.69 | 0.89 | 6392 | 0.89 |
| rated_topk | frequent | 5 | 100.00 | 0.69 | 0.89 | 6392 | 0.89 |
| rated_topk | frequent | 10 | 100.00 | 0.68 | 0.87 | 6392 | 0.87 |
| rated_topk | frequent | 20 | 100.00 | 0.67 | 0.86 | 6392 | 0.86 |
| rated_topk | frequent | 40 | 100.00 | 0.66 | 0.85 | 6392 | 0.85 |
| rated_topk | infrequent | none | 100.00 | 0.72 | 0.93 | 232 | 0.93 |
| rated_topk | infrequent | 5 | 100.00 | 0.71 | 0.93 | 232 | 0.93 |
| rated_topk | infrequent | 10 | 100.00 | 0.70 | 0.92 | 232 | 0.92 |
| rated_topk | infrequent | 20 | 100.00 | 0.69 | 0.92 | 232 | 0.92 |
| rated_topk | infrequent | 40 | 100.00 | 0.69 | 0.92 | 232 | 0.92 |
| rated_topk | all | none | 100.00 | 0.69 | 0.89 | 6624 | 0.89 |
| rated_topk | all | 5 | 100.00 | 0.69 | 0.89 | 6624 | 0.89 |
| rated_topk | all | 10 | 100.00 | 0.68 | 0.88 | 6624 | 0.88 |
| rated_topk | all | 20 | 100.00 | 0.67 | 0.86 | 6624 | 0.86 |
| rated_topk | all | 40 | 100.00 | 0.66 | 0.85 | 6624 | 0.85 |

![item_discounting_beta_vs_mae.png](../figures/item_discounting_beta_vs_mae.png)

For rated_topk, MAE falls steadily with beta. Fixed-list values cover changing sets of pairs.

![item_discounting_beta_vs_coverage.png](../figures/item_discounting_beta_vs_coverage.png)

Discounting raises fixed-list coverage sharply, because better-supported neighbors are rated by more users.

## 19. Neighbor replacement
| popularity_group | beta | replaced_percent | median_common_before | median_common_after |
|---|---|---|---|---|
| frequent | 5 | 58.00 | 4.25 | 5.55 |
| frequent | 10 | 95.00 | 4.25 | 10.80 |
| frequent | 20 | 100.00 | 4.25 | 24.25 |
| frequent | 40 | 100.00 | 4.25 | 49.85 |
| infrequent | 5 | 67.00 | 3.45 | 5.35 |
| infrequent | 10 | 91.00 | 3.45 | 10.90 |
| infrequent | 20 | 96.00 | 3.45 | 14.40 |
| infrequent | 40 | 96.00 | 3.45 | 15.20 |

At beta = 40 almost the whole top-10 is replaced in both groups, and the median overlap of the retained neighbors rises. Infrequent items cannot reach the overlaps that frequent items do.

## 20. Frequent versus infrequent items
Reduction in error from discounting at k = 10 (rated_topk; positive is better):

| split | group | MAE reduction | RMSE reduction |
|---|---|---|---|
| validation | frequent | 0.039 | 0.045 |
| validation | infrequent | 0.029 | 0.001 |
| test | frequent | 0.038 | 0.044 |
| test | infrequent | 0.052 | 0.047 |

On validation, discounting helps frequent items more, mostly in RMSE. On test, the MAE reduction is larger for infrequent items. The splits disagree, so there is **no consistent evidence** that discounting is more effective for either group. In the fixed list, both groups gain coverage substantially. The infrequent group has far fewer observations, so its estimates are noisier.

![popular_vs_infrequent_comparison.png](../figures/popular_vs_infrequent_comparison.png)

Test results for the selected settings. Differences between groups also reflect different books and users, not only popularity.

## 21. Validation-selected best beta
Rule: average coverage and common-pair RMSE over the two popularity groups (so frequent books do not decide alone); among candidates with coverage at least 95% of the best, take the lowest RMSE. beta is chosen at k = 10, then k from {5, 10, 20, 40}.

- fixed_list: beta = 40, k = 40
- rated_topk: beta = 40, k = 20
- **Overall item-based choice: rated_topk, beta = 40, k = 20**

A pooled (not group-balanced) rule also picks beta = 40. beta = 40 is the edge of the grid. Among k = 10, 20, 40 the rated_topk errors differ by less than 0.01, so k is weakly determined.

| mode | k | group | coverage_percent | mae | rmse | common_rmse |
|---|---|---|---|---|---|---|
| fixed_list | 5 | frequent | 37.92 | 0.48 | 0.80 | 0.80 |
| fixed_list | 10 | frequent | 42.93 | 0.51 | 0.81 | 0.79 |
| fixed_list | 20 | frequent | 56.51 | 0.58 | 0.87 | 0.77 |
| fixed_list | 40 | frequent | 67.66 | 0.64 | 0.92 | 0.77 |
| fixed_list | 5 | infrequent | 64.66 | 0.71 | 1.14 | 1.14 |
| fixed_list | 10 | infrequent | 76.72 | 0.71 | 1.11 | 1.09 |
| fixed_list | 20 | infrequent | 88.79 | 0.73 | 1.05 | 1.03 |
| fixed_list | 40 | infrequent | 95.26 | 0.73 | 1.02 | 0.96 |
| fixed_list | 5 | all | 38.86 | 0.49 | 0.82 | 0.82 |
| fixed_list | 10 | all | 44.11 | 0.52 | 0.83 | 0.81 |
| fixed_list | 20 | all | 57.64 | 0.58 | 0.88 | 0.78 |
| fixed_list | 40 | all | 68.63 | 0.64 | 0.92 | 0.78 |
| rated_topk | 5 | frequent | 100.00 | 0.66 | 0.86 | 0.86 |
| rated_topk | 10 | frequent | 100.00 | 0.66 | 0.85 | 0.85 |
| rated_topk | 20 | frequent | 100.00 | 0.66 | 0.85 | 0.85 |
| rated_topk | 40 | frequent | 100.00 | 0.66 | 0.85 | 0.85 |
| rated_topk | 5 | infrequent | 100.00 | 0.70 | 0.97 | 0.97 |
| rated_topk | 10 | infrequent | 100.00 | 0.69 | 0.92 | 0.92 |
| rated_topk | 20 | infrequent | 100.00 | 0.68 | 0.91 | 0.91 |
| rated_topk | 40 | infrequent | 100.00 | 0.68 | 0.90 | 0.90 |
| rated_topk | 5 | all | 100.00 | 0.66 | 0.87 | 0.87 |
| rated_topk | 10 | all | 100.00 | 0.66 | 0.85 | 0.85 |
| rated_topk | 20 | all | 100.00 | 0.66 | 0.85 | 0.85 |
| rated_topk | 40 | all | 100.00 | 0.66 | 0.85 | 0.85 |

## 22. Final test results
Selected item configuration, all test pairs of the 20 books: **MAE 0.667, RMSE 0.864, coverage 99.99%** (8,288 of 8,289). Discounting at k = 10 compared with none is in `outputs/item_beta_test_results.csv`.

## 23. Section 2 consolidated comparison
**User rows use Part 1's 60 target users; item rows use the 20 target books. Only Section 11 is a like-for-like comparison.** "replaced %" is the share of the top-10 changed by discounting.

| neighborhood | measure | beta | k | val MAE | val RMSE | val cov % | test MAE | test RMSE | test cov % | replaced % |
|---|---|---|---|---|---|---|---|---|---|---|
| user, user_list | raw_cosine | none | 10 | 0.789 | 1.124 | 40.705 | 0.699 | 1.003 | 39.275 | 0.000 |
| user, user_list | raw_cosine | 20 | 10 | 0.819 | 1.073 | 60.078 | 0.776 | 1.049 | 61.304 | 99.500 |
| user, user_list | mean_centered_cosine | none | 10 | 0.731 | 1.012 | 33.855 | 0.700 | 0.971 | 31.739 | 0.000 |
| user, user_list | mean_centered_cosine | 40 | 10 | 0.720 | 0.975 | 57.045 | 0.714 | 0.961 | 61.884 | 92.500 |
| user, user_list | pearson | none | 10 | 0.743 | 1.011 | 42.172 | 0.706 | 0.944 | 41.159 | 0.000 |
| user, user_list | pearson | 40 | 10 | 0.744 | 0.982 | 57.436 | 0.714 | 0.955 | 62.029 | 95.667 |
| user, item_specific | raw_cosine | none | 10 | 0.727 | 0.912 | 100.000 | 0.696 | 0.892 | 100.000 | 0.000 |
| user, item_specific | raw_cosine | 5 | 10 | 0.731 | 0.923 | 100.000 | 0.697 | 0.896 | 100.000 | 4.000 |
| user, item_specific | mean_centered_cosine | none | 10 | 0.651 | 0.849 | 100.000 | 0.645 | 0.846 | 100.000 | 0.000 |
| user, item_specific | mean_centered_cosine | 40 | 10 | 0.623 | 0.808 | 100.000 | 0.622 | 0.815 | 100.000 | 92.500 |
| user, item_specific | pearson | none | 10 | 0.656 | 0.844 | 99.902 | 0.657 | 0.851 | 99.928 | 0.000 |
| user, item_specific | pearson | 40 | 10 | 0.631 | 0.813 | 99.902 | 0.625 | 0.815 | 99.928 | 95.667 |
| item, fixed_list | adjusted_cosine | none | 10 | 0.900 | 1.260 | 2.808 | 0.862 | 1.225 | 2.533 | 0.000 |
| item, fixed_list | adjusted_cosine | 40 | 10 | 0.518 | 0.834 | 44.112 | 0.531 | 0.857 | 44.131 | 98.000 |
| item, rated_topk | adjusted_cosine | none | 10 | 0.695 | 0.895 | 100.000 | 0.700 | 0.908 | 99.988 | 0.000 |
| item, rated_topk | adjusted_cosine | 40 | 10 | 0.656 | 0.851 | 100.000 | 0.661 | 0.864 | 99.988 | 98.000 |

**Neighbor stability:** see Section 15. **Computational cost** (this machine): item similarities 5.4 ms per target book; user similarity plus prediction 129 ms per user. The two implementations differ (the user code scans the training table for every user), so this is not a pure algorithmic comparison. Item similarities can be precomputed and reused across users; there are 10,000 books against 53,424 users.

**Strongest observed failures (test):**

| method | user | book | actual | predicted | abs error | contributors |
|---|---|---|---|---|---|---|
| user-based | 35072 | 9345 | 5 | 1.74 | 3.26 | 2 |
| user-based | 51152 | 3649 | 1 | 4.16 | 3.16 | 40 |
| user-based | 21580 | 205 | 1 | 4.00 | 3.00 | 40 |
| user-based errors >= 2 stars (%) |  |  |  |  | 1.52 |  |
| item-based | 11898 | 768 | 1 | 4.81 | 3.81 | 20 |
| item-based | 33196 | 14 | 1 | 4.57 | 3.57 | 20 |
| item-based | 43828 | 89 | 1 | 4.53 | 3.53 | 20 |
| item-based errors >= 2 stars (%) |  |  |  |  | 2.82 |  |

## 24. Recommendation
*Which combination of similarity measure, discount threshold and neighborhood size is most appropriate for this dataset, and why?*

**For accuracy: Pearson, beta = 40, k = 40, with per-book user neighborhoods.** Validation selected it among the user-based options, and it was slightly ahead of adjusted cosine on the paired validation pairs. The test set showed a tie, so the advantage is weak.

**For deployment cost: adjusted cosine, beta = 40, k = 20, rated_topk.** It matched the user-based method on test with similarities that can be precomputed. In both cases discounting matters because most raw top neighbors rest on very little overlap. Fixed lists are not recommended because of their coverage.

## 25. Findings, limitations and conclusion
- Undiscounted item neighbors are dominated by tiny overlaps; discounting changes nearly all of them.
- With per-user neighborhoods, discounting reduced item-based error; k mattered little beyond 10.
- User-based and item-based predictions rarely differ by a star or more.
- Item-based CF was not shown to be more accurate; it is cheaper to serve.

**Limitations:** 20 books, only popular-catalogue data; paired comparison on a sample; random rather than time split; no formal significance test beyond the naive bootstrap; the selection rule, thresholds and popularity percentiles are analyst choices; timings are indicative. The stability check covers 20 books and 60 users.

**Conclusion:** item-based CF is not automatically more reliable. Its advantage here is computational; its reliability depends on discounting and on enough rated neighbors.
