# Duplicate-guard calibration (NuminaMath-1.5, corpus filter on)

Run on 2026-12-01 in the Kaggle notebook `mostafab/duplicate-guard-calibration` (CPU; the repo copy is `duplicate_guard_calibration_kaggle.ipynb`). The training sets GSM8K train and MATH train were cut to a random 1,200 questions each (`np.random.default_rng(0)`), because embedding all 15k on CPU was too slow. AIME 2022–2024 and all test sets are complete.

## Decisions (what the code now does)

| setting | value | why |
|---|---|---|
| text test | **binary cosine (Ochiai) of word 1-2-gram sets, threshold 0.55** (`DUPLICATE_GUARD_TEXT_THRESHOLD`) | Catches 109/111 training pairs with TF-IDF ≥ 0.8. The 2 misses are the checkerboard pair (math_train #371), which is not a copy: TF-IDF is high only because both share the same `[asy]` board code. It also catches the reworded AIME 2024 I #1 "Aya" copy (TF-IDF 0.75, text key miss). Non-copy flags (TF-IDF < 0.5): 2,004 of ~123k top-50 pairs (1.6%). |
| dropped: "coverage" half of the old score | – | The same recall with 2–3× the false alarms (3,047 at 0.6, 4,404 at 0.55), mostly short MATH questions sharing generic words. |
| cosine rule | **off by default**; `DUPLICATE_GUARD_COSINE_THRESHOLDS = "test_set_max"` turns on the measured presets below | With Bert it caught **no copy the text test missed**. The 40 rows only it would block were all different problems, and it misses the Aya copy (cos 0.9888 < AIME max 0.9890). Bert cosines are compressed (median top-1 0.94–0.97), so a max taken over 60–1,319 test questions does not separate copies. MathLeap thresholds are measured on the test sets only (no MathLeap vectors for the training questions yet). |

**Known false-positive class:** very short problems ("Evaluate $(1+2i)6-3i$." vs "Evaluate $2+0+1+5$." scores 0.77). Their few features overlap almost completely. The guard then skips such a row and takes the next neighbour.

**A finding about the test sets:** MATH500 is *not* free of copies. Without a guard, 14 of its questions retrieve a TF-IDF ≥ 0.8 copy in their top 10 (26 questions at ≥ 0.6). Example #4: the cross-country graph problem, text 1.00, TF-IDF 0.92, in aops_forum. GSM8K test, AIME 2025 and AIME 2026 retrieve no copies in their top 10. Test benchmarks are not guarded by default; add `"math500"` to `DUPLICATE_GUARD_BENCHMARKS` to guard it.

## Text test: recall on training sets (Bert top-50 pairs) and flags on test sets (top-10 pairs)

Reference for *copy*: TF-IDF cosine (word 1-2-grams fit on the corpus, as in reports/numina_trainset_overlap.md).
- **≥ 0.8:** the same problem.
- **0.6–0.8:** mostly the same problem with numbers or one condition changed.
- **< 0.5:** a different problem.

Pairs are each question's top-50 filtered neighbours by Bert cosine, after the blocks retrieve() already applies.

`text` = the old score, max(ochiai, coverage); `ochiai` = the binary cosine now used.

| variant | T | train pairs ref≥0.8 caught | ref≥0.7 | ref≥0.6 | train flags with ref<0.5 | gsm8k_test q flagged | aime25 q flagged | math500 q flagged | aime26 q flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text | 0.5 | 109/111 (98.2%) | 156/158 (98.7%) | 210/215 (97.7%) | 6717 | 5/1319 | 5/30 | 212/500 | 0/30 |
| text | 0.55 | 109/111 (98.2%) | 156/158 (98.7%) | 208/215 (96.7%) | 4404 | 3/1319 | 4/30 | 158/500 | 0/30 |
| text | 0.6 | 109/111 (98.2%) | 155/158 (98.1%) | 207/215 (96.3%) | 3047 | 2/1319 | 3/30 | 131/500 | 0/30 |
| text | 0.7 | 109/111 (98.2%) | 153/158 (96.8%) | 198/215 (92.1%) | 1232 | 1/1319 | 2/30 | 88/500 | 0/30 |
| ochiai | 0.45 | 109/111 (98.2%) | 156/158 (98.7%) | 210/215 (97.7%) | 5165 | 3/1319 | 5/30 | 183/500 | 0/30 |
| ochiai | 0.5 | 109/111 (98.2%) | 156/158 (98.7%) | 207/215 (96.3%) | 3324 | 0/1319 | 5/30 | 144/500 | 0/30 |
| **ochiai** | **0.55** | **109/111 (98.2%)** | **156/158 (98.7%)** | **205/215 (95.3%)** | **2004** | **0/1319** | **3/30** | **114/500** | **0/30** |
| ochiai | 0.6 | 109/111 (98.2%) | 155/158 (98.1%) | 203/215 (94.4%) | 1143 | 0/1319 | 3/30 | 91/500 | 0/30 |
| ochiai | 0.65 | 109/111 (98.2%) | 154/158 (97.5%) | 199/215 (92.6%) | 607 | 0/1319 | 2/30 | 72/500 | 0/30 |
| ochiai | 0.7 | 109/111 (98.2%) | 152/158 (96.2%) | 192/215 (89.3%) | 315 | 0/1319 | 2/30 | 53/500 | 0/30 |
| ochiai | 0.8 | 99/111 (89.2%) | 129/158 (81.6%) | 145/215 (67.4%) | 68 | 0/1319 | 0/30 | 24/500 | 0/30 |
| coverage | 0.55 | 109/111 (98.2%) | 154/158 (97.5%) | 205/215 (95.3%) | 4121 | 3/1319 | 4/30 | 153/500 | 0/30 |
| coverage | 0.6 | 109/111 (98.2%) | 154/158 (97.5%) | 204/215 (94.9%) | 2905 | 2/1319 | 2/30 | 127/500 | 0/30 |

The run's output has the full grid (0.4–0.8 in steps of 0.05 for all three variants).

## Cosine: highest top-1 of the test sets once their copies are removed

Copies removed = pairs with TF-IDF ≥ 0.5 or old text score ≥ 0.5. These are the `"test_set_max"` presets.

| model | family (sets) | questions | max | p99.5 | p99 | p95 | median | questions whose raw top-1 is a copy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bert-MLM_arXiv-MP-class_zbMath | gsm8k (gsm8k_test) | 1319 | 0.9894 | 0.9856 | 0.9843 | 0.9770 | 0.9424 | 1 |
| Bert-MLM_arXiv-MP-class_zbMath | math (math500) | 500 | 0.9936 | 0.9919 | 0.9896 | 0.9851 | 0.9661 | 115 |
| Bert-MLM_arXiv-MP-class_zbMath | aime (aime25, aime26) | 60 | 0.9890 | 0.9886 | 0.9882 | 0.9840 | 0.9682 | 3 |
| MathLeap-Qwen-8B | gsm8k (gsm8k_test) | 1319 | 0.7644 | 0.6974 | 0.6774 | 0.6248 | 0.5193 | 3 |
| MathLeap-Qwen-8B | math (math500) | 497 | 0.9447 | 0.9366 | 0.9137 | 0.8262 | 0.6532 | 152 |
| MathLeap-Qwen-8B | aime (aime25, aime26) | 60 | 0.8513 | 0.8340 | 0.8168 | 0.7724 | 0.6698 | 2 |

### The cosine rule on the training sets (Bert): rows at or above the family max

| set | pairs ≥ max (top-50) | of which TF-IDF ≥ 0.6 | of which text ≥ 0.6 | of which neither (TF-IDF < 0.5, text < 0.5) |
|---|---:|---:|---:|---:|
| gsm8k_train | 7 | 0 | 0 | 5 |
| math_train | 64 | 36 | 41 | 13 |
| aime22 | 9 | 9 | 9 | 0 |
| aime23 | 27 | 9 | 10 | 17 |
| aime24 | 15 | 9 | 9 | 5 |

The 40 rows that only the cosine rule would block are different problems. For example, AIME 2023 #2 "subsets of {1..10} with exactly one pair of consecutive integers" is blocked against four other subset-counting problems, at cos 0.990–0.994.

## Simulated guard (Bert): the first 10 rows a guarded question retrieves

Copies left = retrieved rows with TF-IDF ≥ ref. *none* = only the existing blocks (corpus filter + text-key copies). This simulation used the old `text` score. The new ochiai 0.55 has the same ≥ 0.8 recall and fewer blocks.

| set | n | guard | rows blocked | copies left ref≥0.8 | ≥0.7 | ≥0.6 | questions with a copy ≥0.8 | ≥0.6 | questions with < 10 clean rows in top-50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| gsm8k_train | 1200 | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gsm8k_train | 1200 | text 0.6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| math_train | 1200 | none | 0 | 79 | 111 | 148 | 60 | 108 | 0 |
| math_train | 1200 | text 0.5 | 4274 | 2 | 2 | 4 | 1 | 3 | 22 |
| math_train | 1200 | text 0.6 | 1835 | 2 | 2 | 4 | 1 | 3 | 5 |
| math_train | 1200 | text 0.7 | 742 | 2 | 3 | 7 | 1 | 6 | 0 |
| aime22 | 30 | none | 0 | 9 | 9 | 9 | 9 | 9 | 0 |
| aime22 | 30 | text 0.6 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| aime23 | 30 | none | 0 | 11 | 14 | 16 | 11 | 16 | 0 |
| aime23 | 30 | text 0.6 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| aime24 | 30 | none | 0 | 10 | 13 | 14 | 10 | 14 | 0 |
| aime24 | 30 | text 0.5 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| aime24 | 30 | text 0.6 | 15 | 0 | 1 | 1 | 0 | 1 | 0 |
| math500 | 500 | none | 0 | 23 | 29 | 39 | 14 | 26 | 0 |
| math500 | 500 | text 0.6 | 651 | 0 | 0 | 0 | 0 | 0 | 1 |
| gsm8k_test | 1319 | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| aime25 | 30 | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| aime26 | 30 | none | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Notes on the simulation:
- **math_train:** the 2 rows at ≥ 0.8 that the guard leaves are the checkerboard non-copy, so in effect no copy is left.
- **aime24:** the one row left at text 0.6 is the Aya copy, which ochiai 0.55 catches.
- **Without a guard:** 60 of 1,200 MATH-train questions and 30 of 90 AIME 2022–24 questions retrieve a copy in their top 10. That is roughly every AIME question whose reworded copy the text key misses.

## Examples

**Flagged by the text score but not copies (TF-IDF < 0.5).** All are short MATH questions sharing generic words. With ochiai 0.55, about half of the old score's 0.55 flags disappear (4,404 → 2,004).
- math_train #232 "What is $2a+3b$, where $a=2-i$ and $b=-1+i$?" vs cn_k12 "If $a-b=5$, and $ab=24$, then $a^2+b^2=$ ?" (old text 0.64, ochiai 0.57)
- math_train #93 "If $(x+y)^2=25$ and $xy=6$, what is $x^2+y^2$?" vs cn_k12 "Given $x-y=5$ and $-xy=4$, the value of $x^2+y^2$ is: A … D" (old 0.85, ochiai 0.64). This is the same template with other numbers, so blocking it is arguably right.

**The only pairs TF-IDF calls copies (≥ 0.7) that the text test misses:**
- aime24 #0 (Aya walk) vs its aops_forum rewording: old text 0.60, ochiai 0.60, TF-IDF 0.75. Caught at 0.55.
- math_train #371 (8×8 checkerboard, ≥5 black squares) vs "probability a unit square does not touch the edge" in aops_forum and amc_aime: TF-IDF 0.89 only from the shared `[asy]` code. Not a copy.
