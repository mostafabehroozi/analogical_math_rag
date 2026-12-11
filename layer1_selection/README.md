# Per-model Layer-1 targets (30% shared, 70% far apart)

Four Layer-1 models (`gpt-6-luna`, `claude-haiku-5-5`, `gemma-4-30b`, `gpt-oss-120b`) each run 6,000 target questions,
1,200 per benchmark:

| benchmark | its 1,200 per model come from |
|---|---|
| GSM8K | `gsm8k_train` |
| MATH500 | `math_train` |
| AIME 2026, OlympiadBench (text-only), Minerva Math | NuminaMath-1.5, split by source |

## How the numbers are made

1. **Source shares.** For each AIME 2026 / OlympiadBench / Minerva question, the source of its top-1 NuminaMath-1.5 row
   by MathLeap-Qwen-8B cosine, in the filtered corpus (corpus filter on, copies of the question blocked, as `retrieve()`).
2. **Quotas.** Each benchmark's 1,200 split by its shares (largest remainder), summed per source (3,600 in all).
3. **30 / 70.** 30% of every source's total is a core all four models run; 70% is each model's own (largest remainder,
   so the core is exactly 1,080 of 3,600). Per model: 1,080 + 2,520. Distinct rows over the four models: 11,160.
4. **Selection** (`selection_core.select_core_and_models`): greedy farthest-point (max-min, Gonzalez) over ONE set of
   picks, distance = 1 - cosine. The core first; then the models in turns, one row each, inside their per-source quotas.
   A model's candidate distance is `min(inner, outer / OUTER_WEIGHT)`: inner = to the core and its own picks, outer = to
   the other models' picks. `OUTER_WEIGHT = 1` makes it one max-min over every pick, so each model's rows are far from
   each other, from the other models' rows and across all sources.
5. **Near-copies: one rule, exact over all pairs** (`COPY_RULE`, `CopyFinder`). Two questions are copies when they
   have the same duplicate key (the corpus filter's text key, numbers ignored), or text similarity (the duplicate
   guard's word features) >= 0.55 with MathLeap cosine >= 0.80, or text >= 0.85 with cosine >= 0.60. Measured on
   `math_train`: text alone flags 34,688 pairs, mostly different problems sharing LaTeX (cosine 0.3-0.4); a copy with
   other numbers ("a train travels 360 miles..." / "a plane travels 1200 miles...") has text 0.91 at cosine 0.77.
   Every row whose cosine passes the lower bound gets the exact text test, so no pair is missed for lying outside a
   top-k list.
6. **Pool.** The hard-question notebook's rules (corpus filter, valid problem and solution, a non-empty solution text (the target's ground truth), gradable final answer,
   multiple choice only from amc_aime, >= 40 characters), no near-copy of ANY test or Layer-1 training question, and
   minus each source's 1% most isolated rows (`isolation_mask`), which a farthest search would otherwise pick first.
   During the selection every pick rules out its own near-copies for all four models (`conflicts`), so no two picks
   are copies; this loses far fewer rows than keeping one row per copy group, whose chains join unrelated problems.
7. `gsm8k_train` / `math_train`: the same 30 / 70 selection inside each set (360 core + 840 per model), one row per
   text, no near-copy of a TEST question, none of the other set's picks, and the same pick-time rule.
8. **Leakage check** (stops the run): over every pick of every model together (NuminaMath, gsm8k_train, math_train),
   no two picks are near-copies, none copies a test question, and no NuminaMath pick copies any Layer-1 training
   question, picked or not. So a model's three parts never hold the same problem, and the four models share only the
   core.

## No leakage while Layer 1 runs

The targets are clean; retrieval must be too. NuminaMath holds copies of most `gsm8k_train` / `math_train` questions
(and a target's reworded copies), and a retrieved copy hands the model its answer. The duplicate guard
(`src/duplicate_guard.py`) blocks a target's copies during retrieval for the benchmarks in
`DUPLICATE_GUARD_BENCHMARKS`. Its default covers `gsm8k_train` and `math_train` but NOT `numina_hard`, whose
reworded copies the corpus filter's exact text key misses. For these runs list all three:

```python
CONFIG["DUPLICATE_GUARD_BENCHMARKS"] = ["numina_hard", "gsm8k_train", "math_train"]
```

`DUPLICATE_GUARD_KEEP_FRACTION` (3%) still lets a few targets see their copy on purpose, as a test question sometimes
does (AIME 2026 #1); set it to 0 for no copy at all.

## Using the files (one model)

```python
BASE = "https://huggingface.co/datasets/mostafabehroozi/numinamath-2025/resolve/4d0dfbb1bdf262ea96de5b6a015b995a739dac60/layer1_targets/"
MODEL = "gpt-6-luna"
TAG = "mathleap_core30_seed42"
CONFIG["TARGET_BENCHMARKS"] = ["numina_hard", "gsm8k_train", "math_train"]
CONFIG["HARD_QUESTIONS_INDICES_PATH"] = "/kaggle/working/data/" + f"layer1_{MODEL}_numina15_n3600_{TAG}.json"  # download it
CONFIG["BENCHMARK_SAMPLE"] = {
    "gsm8k_train": BASE + f"layer1_{MODEL}_gsm8k_train_n1200_{TAG}.json",
    "math_train": BASE + f"layer1_{MODEL}_math_train_n1200_{TAG}.json",
}
CONFIG["DUPLICATE_GUARD_BENCHMARKS"] = ["numina_hard", "gsm8k_train", "math_train"]
```

`BENCHMARK_SAMPLE` takes a local path or a Hugging Face `resolve` URL (downloaded and cached); the selection file
(`TARGET_SELECTION_PATH`) records where the list came from and a hash of its ids.

## Files

* `selection_core.py`: the pure logic (quotas, max-min selection, outliers, the copy rule); `test_selection_core.py`
  (`python test_selection_core.py`, or pytest; `src_stub.py` lends it the repo's text features).
* `build_embed_nb.py` -> `embed_new_benchmarks_kaggle.ipynb`: MathLeap and Bert vectors of `minerva_math` and
  `olympiadbench` (the repo's embedding notebook cut to them; MathLeap split over both T4s; checked against the corpus
  file and the saved AIME 2026 vectors). Saved as notebook output; nothing uploaded.
* `build_select_nb.py` -> `select_layer1_targets_kaggle.ipynb`: the selection (GPU T4, its input = the embedding run's
  output). Writes, per model, `layer1_<model>_numina15_n3600_*.json` (NuminaMath-1.5 row indices,
  `HARD_QUESTIONS_INDICES_PATH` format), `layer1_<model>_gsm8k_train_n1200_*.json` and `..._math_train_n1200_*.json`
  (row positions in the split as `src/benchmark_data.py` loads it), and `selection_report.json`.
