# Does NuminaMath-1.5 contain the candidate Layer-1 training sets?

Date: 2026-12-01. Notebook: `numina_trainset_overlap_kaggle.ipynb` (Kaggle `mostafab/numina-trainset-overlap`, CPU, run live; 17 min). Corpus: `AI-MO/NuminaMath-1.5` @ `1b05109f` (896,215 problems; data uploaded 2025-02-10, later commits edit only the README).

## Answer

| candidate training set | in NuminaMath-1.5? | where | hidden by the current corpus filter? |
|---|---|---|---|
| **GSM8K train** (7,473) | **Yes. 85.5% verbatim, 95.3% near-duplicate (TF-IDF ≥ 0.8)** | `orca_math` (Orca-Math contains GSM8K train) and `metamath` (rewrites) | **Yes, all of it.** 0 matches remain visible, even at TF-IDF ≥ 0.7. |
| **MATH train** (7,500) | **Yes, mostly as rewrites.** 6.7% verbatim, 64.9% same text with numbers changed, 59.7% TF-IDF ≥ 0.8 | `synthetic_math` (made from MATH train), `metamath`, plus the original AMC/AIME problems in `amc_aime` / `aops_forum` | **Partly.** 699 questions (9.3%) still have a visible match ≥ 0.8 (541 ≥ 0.9), in 942 visible rows: aops_forum 488, amc_aime 364, olympiads 60, cn_k12 23, cn_contest 6, inequalities 1 |
| MATH test minus MATH500 (4,500) | a little: 2.6% verbatim, 11.7% ≥ 0.8 | synthetic_math, aops_forum, amc_aime | partly: 202 (4.5%) visible ≥ 0.8, 293 visible rows |
| **AIME 2022** | **Yes, all 30 verbatim** | amc_aime 30 (+ aops_forum copies) | **No.** All 30 visible (39 rows). |
| **AIME 2023** | **Yes, all 30 verbatim** | amc_aime 30 + aops_forum 12 | **No.** All 30 visible (42 rows). |
| **AIME 2024** | **Yes, all 30 verbatim** | amc_aime 28 + aops_forum 13 | **No.** All 30 visible (41 rows). |
| **AIME 2025** | **No.** Best TF-IDF match 0.50, no key match. | – | – |
| AIME 2026 (test) | 1 of 30: problem 1 (Patrick/Tanya/Jose, answer 277) has an exact text copy | aops_forum 1 (visible) | No |
| MATH500 (test) | 12 verbatim (2.4%), 41 numbers-changed, 63 ≥ 0.8 | synthetic_math, aops_forum, amc_aime | the pipeline also blocks a target's own copies (ignore_numbers key); 25 still have a visible TF-IDF ≥ 0.8 neighbour |
| GSM8K test | No (0 matches ≥ 0.8) | – | – |

### What this means for Layer-1 training without leakage

- **GSM8K train as Layer-1 questions.** Safe while `CORPUS_FILTER_ENABLED` is on: every copy sits in synthetic sources the filter already hides. With the filter off, ~95% of questions would retrieve their own copy.
- **MATH train as Layer-1 questions.** The filter removes the synthetic rewrites, but for ~9% of questions the original AMC/AIME (or forum) version is still visible. The self-copy block helps only where the text key matches. Hide the 942 visible rows listed in `visible_rows_to_hide["math_train"]` of `numina_trainset_overlap.json` (TF-IDF ≥ 0.8 or a text-key match), or block per question at retrieval time.
- **AIME 2023 / 2024 (and 2022) as Layer-1 questions.** Every problem is in the corpus, verbatim, in `amc_aime`, and the current filter does **not** hide them. The pipeline's per-target block (rows with the question's own `ignore_numbers` key) catches the verbatim copies (37/39/34 key rows). It misses reformatted copies: TF-IDF finds 46/51/45 rows ≥ 0.8, so about 9–12 rows per year are the same problem with different formatting. For a strict setup, hide all 122 visible rows of the 2022–2024 sets (39 + 42 + 41) when training on them.
- **AIME 2025 as Layer-1 questions.** Not in the corpus, so there is nothing to filter.
- **AIME 2026 as the test set.** One problem (#1) has a verbatim copy in `aops_forum`. Block that row, or it can retrieve its own solution. The pipeline's per-target block (ignore_numbers key) already catches it, because it is an exact text match.

## Why, from the Numina documentation

- NuminaMath-CoT had sources `gsm8k` (7,345) and `math` (7,478) = the raw train sets; NuminaMath-1.5 dropped both source names, but the content survives through `orca_math` (Orca-Math includes GSM8K train), `metamath` (MetaMathQA rewrites of GSM8K/MATH train) and `synthetic_math` (the technical report: synthetic problems made "using the MATH dataset and the training split of AMC-AIME").
- `amc_aime` comes from the AoPS wiki; its decontamination (10-gram + embedding) was only against the MATH and GSM8K **test** sets, AIME 2024 and AMC12 2023 (for NuminaMath-CoT). The 1.5 data nevertheless contains all of AIME 2024.
- The 1.5 data was uploaded 2025-02-10, four days after AIME 2025 I; AIME 2025 is absent.

## Method

Text only (no embedding model):
- **exact**: same `normalized_text_key` (repo `src/corpus_filter.py`);
- **numbers changed**: same `ignore_numbers` key (the corpus filter's duplicate key);
- **TF-IDF**: cosine of word 1-2-gram TF-IDF vectors fit on the corpus (English stop words dropped, sublinear tf, min_df 2, max_df 0.5; 1,164,054 features). Top-20 neighbours per question were kept, plus each corpus row's best similarity to any question of each set.
- *Visible* = rows the current corpus filter keeps (not synthetic, not a duplicate).

Training sets: `openai/gsm8k` main train/test, `DigitalLearningGmbH/MATH-lighteval` train and test (test minus the 500 problems of `HuggingFaceH4/MATH-500`), AIME 2022–2024 from `AI-MO/aimo-validation-aime` (year from the AoPS URL), `MathArena/aime_2025`, `MathArena/aime_2026`.

The examples per similarity band (below) show TF-IDF ≥ 0.8 is the same problem (sometimes with one added clause), 0.6–0.8 is usually the same problem with numbers or one condition changed (MetaMath "unknown x" style, synthetic_math with new numbers), and below 0.5 is a different problem. AIME 2025/2026 best matches are 0.2–0.5 except AIME 2026 #1.

The Kaggle output also holds `numina_trainset_overlap.json` (per question: top-5 neighbour rows and similarities, exact/numbers-key rows; per set: `visible_rows_to_hide`). It was not downloaded.

## Full output

### Per training set

| set | n | exact | numbers changed | TF-IDF top-1 ≥0.9 | ≥0.8 | ≥0.7 | ≥0.6 | visible top-1 ≥0.9 | visible ≥0.8 | visible ≥0.7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm8k_train | 7473 | 6392 (85.5%) | 6400 (85.6%) | 6628 (88.7%) | 7124 (95.3%) | 7304 (97.7%) | 7346 (98.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| math_train | 7500 | 504 (6.7%) | 4869 (64.9%) | 2556 (34.1%) | 4476 (59.7%) | 5758 (76.8%) | 6536 (87.1%) | 541 (7.2%) | 699 (9.3%) | 939 (12.5%) |
| math_test_minus_math500 | 4500 | 116 (2.6%) | 397 (8.8%) | 248 (5.5%) | 528 (11.7%) | 882 (19.6%) | 1392 (30.9%) | 98 (2.2%) | 202 (4.5%) | 311 (6.9%) |
| aime2022 | 30 | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) |
| aime2023 | 30 | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) |
| aime2024 | 30 | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) | 30 (100.0%) |
| aime2025 | 30 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| math500 | 500 | 12 (2.4%) | 41 (8.2%) | 35 (7.0%) | 63 (12.6%) | 91 (18.2%) | 156 (31.2%) | 17 (3.4%) | 25 (5.0%) | 32 (6.4%) |
| gsm8k_test | 1319 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (0.1%) | 4 (0.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| aime2026 | 30 | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) | 1 (3.3%) |

### Where the matches are (corpus rows, by source)

Rows matched by any question of the set. *hidden* = already removed by the current corpus filter (synthetic or duplicate).

| set | exact-key rows | numbers-changed rows | TF-IDF ≥0.8 rows | of which visible (not hidden) | visible rows by source |
|---|---:|---:|---:|---:|---|
| gsm8k_train | 7651 | 7809 | 25999 | 0 | – |
| math_train | 611 | 27173 | 19999 | 942 | aops_forum 488, amc_aime 364, olympiads 60, cn_k12 23, cn_contest 6, inequalities 1 |
| math_test_minus_math500 | 142 | 3206 | 2090 | 293 | aops_forum 141, amc_aime 79, olympiads 48, cn_k12 18, cn_contest 7 |
| aime2022 | 37 | 37 | 46 | 39 | amc_aime 30, aops_forum 9 |
| aime2023 | 39 | 39 | 51 | 42 | amc_aime 30, aops_forum 12 |
| aime2024 | 34 | 34 | 45 | 41 | amc_aime 28, aops_forum 13 |
| aime2025 | 0 | 0 | 0 | 0 | – |
| math500 | 17 | 488 | 359 | 39 | aops_forum 17, amc_aime 15, olympiads 4, cn_k12 3 |
| gsm8k_test | 0 | 0 | 0 | 0 | – |
| aime2026 | 1 | 1 | 1 | 1 | aops_forum 1 |

### Source of the top-1 match (questions with TF-IDF top-1 ≥ 0.8)

| set | all rows: top-1 source | visible rows only: top-1 source |
|---|---|---|
| gsm8k_train | orca_math 6914, metamath 210 | – |
| math_train | synthetic_math 2958, metamath 932, aops_forum 336, amc_aime 215, olympiads 22, cn_k12 7, orca_math 4, cn_contest 2 | aops_forum 361, amc_aime 287, olympiads 35, cn_k12 14, cn_contest 2 |
| math_test_minus_math500 | synthetic_math 302, aops_forum 124, amc_aime 50, olympiads 22, metamath 19, cn_k12 6, orca_math 3, cn_contest 2 | aops_forum 115, amc_aime 54, olympiads 25, cn_k12 6, cn_contest 2 |
| aime2022 | amc_aime 26, aops_forum 4 | amc_aime 29, aops_forum 1 |
| aime2023 | amc_aime 22, aops_forum 8 | amc_aime 26, aops_forum 4 |
| aime2024 | amc_aime 28, aops_forum 2 | amc_aime 27, aops_forum 3 |
| aime2025 | – | – |
| math500 | synthetic_math 35, aops_forum 11, amc_aime 8, metamath 4, olympiads 3, cn_k12 2 | aops_forum 12, amc_aime 8, olympiads 3, cn_k12 2 |
| gsm8k_test | – | – |
| aime2026 | aops_forum 1 | aops_forum 1 |

### Calibration examples (top-1 over all rows; texts cut at 170 characters)

GSM8K train:
- 1.000 [orca_math, hidden] Bert has a garden shop… — identical text.
- 0.848 [orca_math, hidden] Stan can type 50 words per minute… the corpus row replaces "15 ounces of water" with "a certain amount of water" (reverse question).
- 0.791 [metamath, hidden] Jerome is taking a 150-mile bicycle trip… MetaMath "unknown x" rewrite.
- 0.604 [orca_math, hidden] Brittany uses 1/4 ounce of shampoo… reverse question of the same problem.
- 0.552 [orca_math, hidden] A jug is filled with 5 liters… same start, extra conditions.

MATH train:
- 1.000 [amc_aime] A subset of the integers 1,2,…,100 has the property that none of its members is 3 times another… — the original AMC problem.
- 0.943 / 0.897 / 0.810 [metamath, hidden] the same problem reworded or with one number replaced by X.
- 0.779 / 0.751 [synthetic_math, hidden] the same question with new numbers (base-4 representation, GCF).
- 0.637 / 0.558 / 0.547 [synthetic_math, hidden] the same template, changed exponents or numbers.

AIME 2024:
- 1.000 [aops_forum] the tetrahedron problem with AB=CD=√41; 1.000 [amc_aime] the log₂ system — identical text.

### AIME sets, per question

AIME 2023: all 30 have a top-1 of 1.000 (amc_aime for 26, aops_forum for 4 visible), with 1–2 exact-key rows each.
AIME 2024: all 30 have a top-1 of 1.000 (amc_aime for 27, aops_forum for 3 visible), with 1–2 exact-key rows each.
AIME 2025: best top-1 0.497 (problem 17, aops_forum); every other problem is 0.17–0.41; no key matches.
AIME 2026: problem 1 has a top-1 of 1.000 (aops_forum, 1 exact-key row); the rest are 0.19–0.51 with no key matches.
