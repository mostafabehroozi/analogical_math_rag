"""Build a model's Layer-1 run notebook (Kaggle CLI controller) from the bench16-trainsets controller notebook.

    python layer1_selection/build_layer1_run_nb.py "<downloaded bench16-trainsets-cli.ipynb>" <run> <output.ipynb>

<run> is a key of RUNS: luna, haiku, gemma, gptoss. Each run takes its model's lists (layer1_targets/ on Hugging Face)
and the trainsets experiment with two-shot candidates added (Layer-1 grouping: pairs of the 3 nearest retrieved
samples). The generator (adaptation, solver, simplification) is the run's model; the evaluator stays GPT-6 Luna in
every run. Haiku, Gemma and GPT-OSS also run every question of the paper's test sets (TEST_PARTS) in the same run,
8 workers; the duplicate guard covers every target, and only the training targets keep 3% of their copies.

Two-shot CCS (on by default): the pairs are also solved TWO_SHOT_CCS_N more times at the zero-shot temperature and
judged (LAYER1_GROUPING_CCS_N), so each log holds the main question's zero-shot CCS, Q|R1, Q|R2 and the two-shot
(R1+R2) CCS in "main_question_ccs" (README: "Dataset construction"). That is another experiment, so it gets its own
run ID and experiment name. The task clones GitHub, so that code must be pushed first; the task checks it.
    python layer1_selection/build_layer1_run_nb.py <template> <run> <output.ipynb> --without-two-shot-ccs
rebuilds the earlier notebooks (no two-shot CCS, the earlier names).
"""
import json
import re
import sys

HF_REV = "4d0dfbb1bdf262ea96de5b6a015b995a739dac60"   # layer1_targets v3 (every NuminaMath target has a solution)
LIST_MODELS = ["gpt-6-luna", "claude-haiku-5-5", "gemma-4-30b", "gpt-oss-120b"]   # the names in the list files
TAG = "mathleap_core30_seed42"
EVALUATOR = "openai/gpt-6-luna"
TRAIN_PARTS = ["numina15", "gsm8k_train", "math_train"]
# The paper's test sets, every question (loaded by src/benchmark_data.py, saved vectors in BENCHMARK_EMBEDDINGS_REV).
TEST_PARTS = ["aime22", "aime23", "aime24", "aime25", "aime26", "math500", "gsm8k", "minerva_math", "olympiadbench"]
ALL_PARTS = TRAIN_PARTS + TEST_PARTS
PART_QUESTIONS = {"numina15": 3600, "gsm8k_train": 1200, "math_train": 1200,
                  "aime22": 30, "aime23": 30, "aime24": 30, "aime25": 30, "aime26": 30,
                  "math500": 500, "gsm8k": 1319, "minerva_math": 272, "olympiadbench": 674}
TRAIN_KEEP_FRACTION = 0.03   # training targets that keep their copies on purpose; test questions never do
# numinamath-2025 commit whose benchmark_embeddings/ hold every benchmark above (Minerva / OlympiadBench added)
BENCHMARK_EMBEDDINGS_REV = "bca408b7b5bb7aa5b7da9f3fa1cc4fb77c8e7895"
OLD_BENCHMARK_EMBEDDINGS_REV = "d8e28a4b5bcad5b7dfac78f3bb13f90901f9dd03"
# Extra solves of every two-shot pair for its CCS; = LAYER1_ZERO_SHOT_CANDIDATES_N (3), so both CCS share a denominator.
TWO_SHOT_CCS_N = 3


def _names(short, parts, suffix="", two_shot_ccs=False):
    """Task name, run ID and experiment name of a run (suffix: see "name_suffix" in RUNS)."""
    task, run_id, experiment = _base_names(short, parts, suffix)
    if two_shot_ccs:   # another experiment: never the run ID of a run without it
        run_id = run_id.replace("-2Stop3-", f"-2Stop3-CCS{TWO_SHOT_CCS_N}-", 1)
        experiment = experiment.replace("-2shot3-", f"-2shot3-ccs{TWO_SHOT_CCS_N}-", 1)
        assert f"CCS{TWO_SHOT_CCS_N}" in run_id and f"ccs{TWO_SHOT_CCS_N}" in experiment
    return task, run_id, experiment


def _base_names(short, parts, suffix=""):
    if parts == ["numina15"]:   # the first run (GPT-6 Luna, NuminaMath only) keeps its names
        return (f"bench-16-layer1-numina-{short.split('-')[-1]}",
                f"Layer1_Numina3600_ZS3-1S3-2Stop3-R3-Mir5_{short}_mathleap",
                f"numina15hard3600_Zshot3-1shot3-2shot3-ret3-mir5_{short}_mathleap")
    if parts == TRAIN_PARTS:   # the training-only run of the first notebooks
        return (f"bench-16-layer1-{short}",
                f"Layer1_Numina3600-GSM1200-MATH1200_ZS3-1S3-2Stop3-R3-Mir5_{short}_eval-gpt-6-luna_mathleap",
                f"numina3600-gsm1200-math1200_Zshot3-1shot3-2shot3-ret3-mir5_{short}_eval-gpt-6-luna_mathleap")
    assert parts == ALL_PARTS, parts
    return (f"bench-16-layer1-{short}",
            f"Layer1_Numina3600-GSM1200-MATH1200-TestSets2915_ZS3-1S3-2Stop3-R3-Mir5_{short}_eval-gpt-6-luna_mathleap{suffix}",
            f"numina3600-gsm1200-math1200-testsets2915_Zshot3-1shot3-2shot3-ret3-mir5_{short}_eval-gpt-6-luna_mathleap{suffix}")


# effort: the Kaggle reasoning effort of the generator ("none" = no reasoning, "default" = send nothing, or a level).
# Tested on Kaggle Benchmarks 2026-12-14 (reports/kaggle_thinking_off_test.md): "none" turns thinking off for Haiku,
# Gemma and Luna; gpt-oss-120b cannot turn it off ("none" still reasons, more than "low"), so it uses "low".
# name_suffix: Haiku and Gemma first ran with "default" (thinking on) under the names without a suffix; thinking off
# is another experiment, so it gets its own run ID and experiment name (one run never mixes the two settings).
RUNS = {
    "luna": {"label": "GPT-6 Luna", "list_model": "gpt-6-luna", "generator": "openai/gpt-6-luna", "short": "gpt-6-luna",
             "parts": ["numina15"], "effort": "none", "workers": 5},
    "haiku": {"label": "Claude Haiku 5.5", "list_model": "claude-haiku-5-5", "generator": "anthropic/claude-haiku-5-5",
              "short": "claude-haiku-5-5", "parts": ALL_PARTS, "effort": "none", "workers": 8,
              "name_suffix": "_think-off"},
    "gemma": {"label": "Gemma 4 31B", "list_model": "gemma-4-30b", "generator": "google/gemma-4-31b",
              "short": "gemma-4-31b", "parts": ALL_PARTS, "effort": "none", "workers": 8,
              "name_suffix": "_think-off"},
    "gptoss": {"label": "GPT-OSS 120B", "list_model": "gpt-oss-120b", "generator": "openai/gpt-oss-120b",
               "short": "gpt-oss-120b", "parts": ALL_PARTS, "effort": "low", "workers": 8},
}


def sub(value, old, new, count=1):
    assert value.count(old) >= 1, old[:100]
    return value.replace(old, new, count) if count else value.replace(old, new)


def build(src_path, run_key, out_path, two_shot_ccs=True):
    run = RUNS[run_key]
    gen, parts = run["generator"], run["parts"]
    task_name, run_id, experiment = _names(run["short"], parts, run.get("name_suffix", ""), two_shot_ccs)
    n_questions = sum(PART_QUESTIONS[p] for p in parts)
    WORKERS = run["workers"]
    tests = [p for p in parts if p in TEST_PARTS]
    own_evaluator = gen == EVALUATOR
    nb = json.loads(open(src_path, encoding="utf-8").read())
    cells = nb["cells"]

    def text(i):
        return "".join(cells[i]["source"])

    def put(i, value):
        cells[i]["source"] = value.splitlines(keepends=True)

    parts_words = {"numina15": "its 3,600 NuminaMath-1.5 targets (`numina_hard`)",
                   "gsm8k_train": "its 1,200 `gsm8k_train` questions", "math_train": "its 1,200 `math_train` questions"}
    what = ", ".join(parts_words[p] for p in parts if p in parts_words)
    if tests:
        what += (", and every question of the test sets: AIME 2022-2026 (30 each), MATH500 (500), GSM8K test (1,319), "
                 "Minerva Math (272) and OlympiadBench text-only (674)")
    roles = (f"every role on {gen}" if own_evaluator else
             f"generator (adaptation, solver, simplification) **{gen}**, evaluator **{EVALUATOR}** (unchanged)")

    guard_words = ("duplicate guard on for every target: 3% of the `numina_hard`, `gsm8k_train` and `math_train` "
                   "targets keep their copies on purpose, test questions never." if tests else
                   "duplicate guard on for `numina_hard`, `gsm8k_train` and `math_train` (3% of the targets keep their "
                   "copies on purpose).")

    ccs_words = (f" **Two-shot CCS:** every pair is solved {TWO_SHOT_CCS_N} more times at the zero-shot temperature "
                 f"(0.7) and judged, so each log's `main_question_ccs` holds the zero-shot CCS, Q|R1, Q|R2 and the "
                 f"two-shot (R1+R2) CCS. The task clones GitHub: push that code first (the task stops if it is missing)."
                 if two_shot_ccs else "")

    # ---- header markdown -------------------------------------------------------------------------------------
    put(0, f"""# Layer 1 through the Kaggle CLI: {run['label']} (remote task, started from this notebook)

A **normal** notebook (not a Benchmark Task), CPU, *Internet on*. It only controls the run; the work happens in a
separate Kaggle Benchmarks task (`{task_name}`) that keeps running after you close this notebook.

**What it runs:** Layer 1 for **{run['label']}** on {what} = **{n_questions:,} questions**: the per-model lists made by
`layer1_selection/` (MathLeap-Qwen-8B source shares of AIME 2026, OlympiadBench and Minerva for NuminaMath; 30% of every
part is a core shared by the four models, 70% far apart; no target is a near-copy of another, of a test question or of a
Layer-1 training question). Models: {roles}.
{WORKERS} distributed workers, run ID `{run_id}`, experiment `{experiment}`: the trainsets experiment (zero-shot 3,
one-shot 3, retrieval 3, mirror 5) **plus two-shot candidates**: Layer-1 grouping on, pairs of the 3 nearest retrieved
samples (C(3,2) = 3 two-shot candidates).{ccs_words} Corpus filter on; {guard_words}

Cell 3 downloads **every** list (pinned to Hugging Face commit `{HF_REV[:8]}`): for each of the four models its
NuminaMath-1.5 list (3,600) and its `gsm8k_train` / `math_train` lists (1,200 each), plus `selection_report.json`.
`RUN_MODEL` and `RUN_PARTS` in cell 3 choose what this run uses (`{run['list_model']}`: {', '.join(parts)}).

**Before you run it**
1. Cell 1: paste the Kaggle API key (`KAGGLE_API_TOKEN`) and your Hugging Face write token (`HF_TOKEN`), and choose
   `WORKER_ID` (0-{WORKERS - 1}). Run cells 1 and 2: they check the key and show the budget.
2. Run cell 3 (the whole `bench16_task.py`; edit it if you want), then cell 4: it writes your worker number and
   Hugging Face token into the file and checks it.
3. Cell 5 starts the run (`START_RUN = True` in cell 1). Start each of the {WORKERS} workers once (worker 0-{WORKERS - 1}),
   each from its own start, never the same worker twice at once. You can then close the notebook.
4. Later: set `START_RUN = False`, run cells 1-4 (they start nothing), then cell 6 = status and budget, cell 7 =
   newest log lines, cell 8 = the complete log saved to a file, cell 9 = download the run's files.
""")

    # ---- cell 1 settings: worker range ------------------------------------------------------------------------
    s = re.sub(r"^WORKER_ID = \d+\s+# .*$",
               f"WORKER_ID = 0            # the distributed worker this task runs (0-{WORKERS - 1}); never the same one in two places at once",
               text(7), count=1, flags=re.M)
    assert f"(0-{WORKERS - 1})" in s
    put(7, s)

    # ---- the task file -----------------------------------------------------------------------------------------
    t = text(11)
    t = t.replace("bench-16-trainsets", task_name)
    t = sub(t, 'description="bench-16 training-set worker; results go to Hugging Face"',
            f'description="Layer 1 ({run["label"]}, two-shot added) worker; results go to Hugging Face"')
    t = re.sub(r"^WORKER_ID = \d+", "WORKER_ID = 0", t, count=1, flags=re.M)
    # the run's model: the task is started for it (kaggle b t run -m ...)
    t = sub(t, 'TARGET_MODEL = "openai/gpt-6-luna"', f'TARGET_MODEL = "{gen}"')
    t = "\n".join(l.replace("openai/gpt-6-luna", gen) if l.startswith("#   kaggle b t") else l for l in t.split("\n"))

    old_hq = t[t.index("    # added by Claude: download the NuminaMath-1.5 hard-question list"):
               t.index("    # added by Claude: saved embeddings of the benchmark questions")]
    files_py = ",\n".join(
        f'        "{m}": {{part: f"layer1_{m}_{{part}}_n{{n}}_{TAG}.json" for part, n in (("numina15", 3600), ("gsm8k_train", 1200), ("math_train", 1200))}}'
        for m in LIST_MODELS)
    new_hq = f'''    # added by Claude: the per-model Layer-1 target lists (layer1_selection/), pinned to one Hugging Face commit.
    # For each model: its NuminaMath-1.5 targets (row indices, the HARD_QUESTIONS_INDICES_PATH format) and its
    # gsm8k_train / math_train row ids (BENCHMARK_SAMPLE files). All are downloaded; RUN_MODEL and RUN_PARTS choose.
    RUN_MODEL = "{run['list_model']}"     # whose lists this run uses: {', '.join(LIST_MODELS)}
    RUN_PARTS = {json.dumps(parts)}     # training: numina15 (3,600), gsm8k_train (1,200), math_train (1,200); test sets: every question
    LAYER1_TARGETS_REVISION = "{HF_REV}"
    LAYER1_TARGETS_BASE = f"https://huggingface.co/datasets/mostafabehroozi/numinamath-2025/resolve/{{LAYER1_TARGETS_REVISION}}/layer1_targets"
    LAYER1_TARGETS_DIR = "/kaggle/working/data/layer1_targets"
    LAYER1_TARGET_FILES = {{
{files_py},
    }}
    os.makedirs(LAYER1_TARGETS_DIR, exist_ok=True)
    LAYER1_TARGET_URLS = {{}}
    for _model, _parts in LAYER1_TARGET_FILES.items():
        for _part, _name in _parts.items():
            LAYER1_TARGET_URLS[(_model, _part)] = f"{{LAYER1_TARGETS_BASE}}/{{_name}}"
    LAYER1_TARGET_URLS[("report", "selection_report")] = f"{{LAYER1_TARGETS_BASE}}/selection_report.json"
    for (_model, _part), _url in LAYER1_TARGET_URLS.items():
        _path = os.path.join(LAYER1_TARGETS_DIR, _url.rsplit("/", 1)[1])
        _response = requests.get(_url, timeout=120, headers=HF_HEADERS)
        _response.raise_for_status()
        with open(_path, "wb") as f:
            f.write(_response.content)
        if _model != "report":
            _ids = json.loads(_response.content)
            assert isinstance(_ids, list) and len(_ids) == len(set(_ids)) == (3600 if _part == "numina15" else 1200), _url
        print(f"{{_model:17s}} {{_part:17s}} {{_url}}")
    LAYER1_TARGET_PATHS = {{m: {{p: os.path.join(LAYER1_TARGETS_DIR, n) for p, n in parts.items()}}
                           for m, parts in LAYER1_TARGET_FILES.items()}}
    print("Layer-1 target lists downloaded to:", LAYER1_TARGETS_DIR, "| this run:", RUN_MODEL, RUN_PARTS)

'''
    t = t.replace(old_hq, new_hq, 1)
    t = sub(t, "    import os\n    import requests\n", "    import json\n    import os\n    import requests\n")

    OLD_HQ_PATH = ('CONFIG["HARD_QUESTIONS_INDICES_PATH"] = "/kaggle/working/data/hard_questions_n2000_farthest_src-amc_aime20-'
                   'cn_contest10-aops_forum10-olympiads_ref7-number_theory3-cn_k1235-other15_seed42_20261119_023944.json"')
    line = next(l for l in t.splitlines() if l.strip().startswith(OLD_HQ_PATH))
    t = t.replace(line, '    CONFIG["HARD_QUESTIONS_INDICES_PATH"] = LAYER1_TARGET_PATHS[RUN_MODEL]["numina15"]  # changed by Claude: this model\'s 3,600 NuminaMath-1.5 targets (cell 3)', 1)
    line = next(l for l in t.splitlines() if "CONFIG['HARD_QUESTIONS_INDICES_PATH'] = \"/kaggle/working/data/hard_questions_n2000" in l)
    t = t.replace(line, '    CONFIG[\'HARD_QUESTIONS_INDICES_PATH\'] = LAYER1_TARGET_PATHS[RUN_MODEL]["numina15"]  # changed by Claude (cell 3)', 1)

    t = sub(t, '''    CONFIG["TARGET_BENCHMARK"] = "numina_hard"
    CONFIG["TARGET_BENCHMARKS"] = ["gsm8k_train", "math_train"]
    #CONFIG["BENCHMARK_SAMPLE"] = {}   # AIME years: all 30 each (the default)
    CONFIG["BENCHMARK_SAMPLE_SEED"] = 42   # same seed = exactly the same 1,500 + 1,500 questions every time''',
    '''    CONFIG["TARGET_BENCHMARK"] = "numina_hard"
    # changed by Claude: the targets come from RUN_PARTS (cell 3): numina15 = numina_hard from this model's list;
    # gsm8k_train / math_train = exactly the rows of this model's lists (BENCHMARK_SAMPLE takes a row-id file);
    # any other part is a test set, run whole.
    _PART_BENCHMARK = {"numina15": "numina_hard", "gsm8k_train": "gsm8k_train", "math_train": "math_train"}
    CONFIG["TARGET_BENCHMARKS"] = [_PART_BENCHMARK.get(p, p) for p in RUN_PARTS]
    CONFIG["BENCHMARK_SAMPLE"] = {p: LAYER1_TARGET_PATHS[RUN_MODEL][p] for p in RUN_PARTS if p in ("gsm8k_train", "math_train")}  # test sets: every question
    if CONFIG["BENCHMARK_SAMPLE"]:
        from src.benchmark_data import benchmark_sample_size
        try:   # the cloned code must read row-id files (the BENCHMARK_SAMPLE loader change in src/benchmark_data.py)
            benchmark_sample_size([0], 1)
        except ValueError as _error:
            raise RuntimeError("This code version cannot read row-id files in BENCHMARK_SAMPLE; push the loader "
                               "change first, or keep RUN_PARTS = ['numina15'].") from _error
    CONFIG["BENCHMARK_SAMPLE_SEED"] = 42
    # added by Claude: the duplicate guard blocks a target's (reworded) copies during retrieval for every target
    # (its default leaves numina_hard and the test sets out). 3% of each training part keeps its copies on purpose;
    # a guarded benchmark DUPLICATE_GUARD_KEEP_FRACTION does not name (every test set) keeps none.
    CONFIG["DUPLICATE_GUARD_BENCHMARKS"] = list(CONFIG["TARGET_BENCHMARKS"])
    CONFIG["DUPLICATE_GUARD_KEEP_FRACTION"] = {"numina_hard": 0.03, "gsm8k_train": 0.03, "math_train": 0.03}''')
    assert TRAIN_KEEP_FRACTION == 0.03, "update the keep share written just above"
    if not tests:   # a training-only run keeps its original guard settings (they are part of the run's manifest)
        t = sub(t, '''    # added by Claude: the duplicate guard blocks a target's (reworded) copies during retrieval for every target
    # (its default leaves numina_hard and the test sets out). 3% of each training part keeps its copies on purpose;
    # a guarded benchmark DUPLICATE_GUARD_KEEP_FRACTION does not name (every test set) keeps none.
    CONFIG["DUPLICATE_GUARD_BENCHMARKS"] = list(CONFIG["TARGET_BENCHMARKS"])
    CONFIG["DUPLICATE_GUARD_KEEP_FRACTION"] = {"numina_hard": 0.03, "gsm8k_train": 0.03, "math_train": 0.03}''',
                '''    # added by Claude: the duplicate guard blocks a target's (reworded) copies during retrieval for all three kinds of
    # Layer-1 targets; its default leaves numina_hard out. DUPLICATE_GUARD_KEEP_FRACTION (3%) is left as it is.
    CONFIG["DUPLICATE_GUARD_BENCHMARKS"] = ["numina_hard", "gsm8k_train", "math_train"]''')

    # the saved vectors of every benchmark (Minerva / OlympiadBench were added in BENCHMARK_EMBEDDINGS_REV)
    t = sub(t, f"numinamath-2025/resolve/{OLD_BENCHMARK_EMBEDDINGS_REV}/benchmark_embeddings/",
            f"numinamath-2025/resolve/{BENCHMARK_EMBEDDINGS_REV}/benchmark_embeddings/")
    t = sub(t, "    # added by Claude: saved embeddings of the benchmark questions (numina_hard, math500, gsm8k, aime25, aime26) for the chosen model.",
            "    # added by Claude: saved embeddings of the benchmark questions (every training and test set of this run) for the chosen model.")

    t = sub(t, 'CONFIG["DISTRIBUTED_RUN_ID"] = "TrainSets_GSM_MATH_ZS3-1S3-R3-Mir5_gpt-6-luna_numina15"',
            f'CONFIG["DISTRIBUTED_RUN_ID"] = "{run_id}"')
    t = sub(t, 'CONFIG["DISTRIBUTED_WORKER_COUNT"] = 20', f'CONFIG["DISTRIBUTED_WORKER_COUNT"] = {WORKERS}')

    old_move = ('            "/kaggle/working/hard_questions_n2000_farthest_src-amc_aime20-cn_contest10-aops_forum10-olympiads_ref7-'
                'number_theory3-cn_k1235-other15_seed42_20261119_023944.json",')
    for l in [l for l in t.splitlines() if l.startswith(old_move)]:
        t = t.replace(l + "\n", "", 1)

    anchor = "    # --- 3. Load Target Queries (Benchmarks) ---"
    t = sub(t, anchor, '''    # added by Claude: numina_hard targets are corpus rows, and their vectors are those rows of the corpus embedding
    # file (the same model and recipe). The saved benchmark folder holds only the old 2,000-row set, so without this
    # every other target would load MathLeap-Qwen-8B on CPU (~77 s a question). Every other benchmark has saved vectors.
    if exemplar_data and hasattr(embedding_model, "vectors") and "numina_hard" in CONFIG["TARGET_BENCHMARKS"]:
        from src.query_embeddings import text_key
        _hq_rows = load_json(CONFIG["HARD_QUESTIONS_INDICES_PATH"]) or []
        _added = 0
        for _row in _hq_rows:
            _key = text_key(str(exemplar_questions[_row]))
            if _key not in embedding_model.vectors:
                embedding_model.vectors[_key] = np.asarray(exemplar_embeddings[_row], dtype=np.float32)
                _added += 1
        print(f"numina_hard: {_added} of {len(_hq_rows)} target vectors taken from the corpus embedding file", flush=True)

''' + anchor)

    # ---- the experiment: the run's model generates, GPT-6 Luna evaluates; two-shot candidates on ----------------
    t = sub(t, '"experiment_name": "allbenchmarks_Zshot3-1shot3-ret3-mir5_gpt-6-luna_numina15_2",',
            f'"experiment_name": "{experiment}",')
    t = sub(t, '''        "KAGGLE_MODEL_NAME_ADAPTATION": "openai/gpt-6-luna",
        "KAGGLE_MODEL_NAME_FINAL_SOLVER": "openai/gpt-6-luna",
        "KAGGLE_MODEL_NAME_EVALUATOR": "openai/gpt-6-luna",
        "KAGGLE_MODEL_NAME_SIMPLIFICATION": "openai/gpt-6-luna",''',
            f'''        # generator = {gen}; the evaluator stays {EVALUATOR}
        "KAGGLE_MODEL_NAME_ADAPTATION": "{gen}",
        "KAGGLE_MODEL_NAME_FINAL_SOLVER": "{gen}",
        "KAGGLE_MODEL_NAME_EVALUATOR": "{EVALUATOR}",
        "KAGGLE_MODEL_NAME_SIMPLIFICATION": "{gen}",''')
    by_model = {EVALUATOR: "none"}
    by_model[gen] = run["effort"]
    t = sub(t, '''        "KAGGLE_REASONING_EFFORT_BY_MODEL": {
            "openai/gpt-6-luna": "none",
        },''', '        "KAGGLE_REASONING_EFFORT_BY_MODEL": {\n' + "".join(
        f'            "{m}": "{e}",\n' for m, e in by_model.items()) + '        },')
    t = sub(t, '''        # Layer 1 grouping: pairs of the 3 nearest retrieved samples (C(3,2) = 3)
        "APPLY_LAYER1_GROUPING": False,''', '''        # Layer 1 grouping = the two-shot candidates: pairs of the 3 nearest retrieved samples (C(3,2) = 3).
        # changed by Claude: on (was False).
        "APPLY_LAYER1_GROUPING": True,''')
    if two_shot_ccs:
        t = sub(t, '''        "LAYER1_GROUPING_MIRROR_EVALUATION": True,
''', f'''        "LAYER1_GROUPING_MIRROR_EVALUATION": True,
        # added by Claude: the two-shot CCS: every pair solved {TWO_SHOT_CCS_N} more times at the zero-shot
        # temperature (0.7) and judged; = LAYER1_ZERO_SHOT_CANDIDATES_N, so both CCS share a denominator.
        "LAYER1_GROUPING_CCS_N": {TWO_SHOT_CCS_N},
''')
        # Older code ignores the setting and would fill this run ID with logs that have no two-shot CCS.
        t = sub(t, "    sh('git clone https://github.com/mostafabehroozi/analogical_math_rag.git')\n",
                "    sh('git clone https://github.com/mostafabehroozi/analogical_math_rag.git')\n"
                "    # added by Claude: this run needs the two-shot CCS code (LAYER1_GROUPING_CCS_N)\n"
                "    if 'LAYER1_GROUPING_CCS_N' not in open('/kaggle/working/analogical_math_rag/src/layer1_grouping.py', "
                "encoding='utf-8').read():\n"
                "        raise RuntimeError('The cloned code has no two-shot CCS (LAYER1_GROUPING_CCS_N): push it to GitHub first.')\n")
    t = sub(t, "    print(len(q), \"questions\")",
            "    print(len(q), \"questions\")\n    _part_questions = " + json.dumps(PART_QUESTIONS)
            + "\n    assert len(q) == sum(_part_questions[p] for p in RUN_PARTS), len(q)")
    assert "bench-16-trainsets" not in t and "hard_questions_n2000" not in t
    put(11, t)

    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    while cells and cells[-1]["cell_type"] == "code" and not "".join(cells[-1]["source"]).strip():
        cells.pop()
    nb["metadata"].setdefault("kaggle", {}).update({"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False})
    open(out_path, "w", encoding="utf-8").write(json.dumps(nb, indent=1, ensure_ascii=False))
    return {"task": task_name, "run_id": run_id, "experiment": experiment, "questions": n_questions}


if __name__ == "__main__":
    flags = sys.argv[4:]
    assert set(flags) <= {"--without-two-shot-ccs"}, flags
    print(build(sys.argv[1], sys.argv[2], sys.argv[3], two_shot_ccs="--without-two-shot-ccs" not in flags))
