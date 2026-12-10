"""Build the Layer-1 run notebook (Kaggle CLI controller) from the bench16-trainsets controller notebook.

    python layer1_selection/build_layer1_run_nb.py "<downloaded bench16-trainsets-cli.ipynb>" <output.ipynb>

The first run: GPT-6 Luna on its 3,600 NuminaMath-1.5 targets (layer1_targets/ on Hugging Face), the trainsets
experiment with two-shot candidates added (Layer-1 grouping: pairs of the 3 nearest retrieved samples), 5 workers.
"""
import json
import re
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
nb = json.loads(open(SRC, encoding="utf-8").read())
cells = nb["cells"]

HF_REV = "b3a2045e9cee524d4f5270b3b7f30ab436c0adff"   # layer1_targets v2 (one exact near-copy rule)
MODELS = ["gpt-6-luna", "claude-haiku-5-5", "gemma-4-30b", "gpt-oss-120b"]
TAG = "mathleap_core30_seed42"
TASK_NAME = "bench-16-layer1-numina-luna"
RUN_ID = "Layer1_Numina3600_ZS3-1S3-2Stop3-R3-Mir5_gpt-6-luna_mathleap"
EXPERIMENT = "numina15hard3600_Zshot3-1shot3-2shot3-ret3-mir5_gpt-6-luna_mathleap"
WORKERS = 5


def text(i):
    return "".join(cells[i]["source"])


def put(i, value):
    cells[i]["source"] = value.splitlines(keepends=True)


def sub(value, old, new, count=1):
    assert value.count(old) >= 1, old[:100]
    return value.replace(old, new, count) if count else value.replace(old, new)


# ---- header markdown -----------------------------------------------------------------------------------------
put(0, f"""# Layer 1 on NuminaMath-1.5 hard questions through the Kaggle CLI: GPT-6 Luna (remote task, started from this notebook)

A **normal** notebook (not a Benchmark Task), CPU, *Internet on*. It only controls the run; the work happens in a
separate Kaggle Benchmarks task (`{TASK_NAME}`) that keeps running after you close this notebook.

**What it runs:** Layer 1 for **GPT-6 Luna** on its **3,600 NuminaMath-1.5 targets** (`numina_hard`), the per-model
lists made by `layer1_selection/` (MathLeap-Qwen-8B source shares of AIME 2026, OlympiadBench and Minerva; 30% core
shared by the four models, 70% far apart; no target is a near-copy of a test or Layer-1 training question).
{WORKERS} distributed workers, run ID `{RUN_ID}`, experiment `{EXPERIMENT}`: the trainsets experiment (zero-shot 3,
one-shot 3, retrieval 3, mirror 5) **plus two-shot candidates**: Layer-1 grouping on, pairs of the 3 nearest retrieved
samples (C(3,2) = 3 two-shot candidates). Corpus filter on; duplicate guard on for `numina_hard`, `gsm8k_train` and
`math_train` (3% of the targets keep their copies on purpose).

Cell 3 downloads **every** list (pinned to Hugging Face commit `{HF_REV[:8]}`): for each of the four models its
NuminaMath-1.5 list (3,600) and its `gsm8k_train` / `math_train` lists (1,200 each), plus `selection_report.json`.
`RUN_PARTS` in cell 3 chooses what this run uses (only `numina15` now).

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

# ---- cell 1 settings: worker range ----------------------------------------------------------------------------
s = text(7)
s = re.sub(r"^WORKER_ID = \d+\s+# .*$",
           f"WORKER_ID = 0            # the distributed worker this task runs (0-{WORKERS - 1}); never the same one in two places at once",
           s, count=1, flags=re.M)
assert f"(0-{WORKERS - 1})" in s
put(7, s)

# ---- the task file ---------------------------------------------------------------------------------------------
t = text(11)
t = t.replace("bench-16-trainsets", TASK_NAME)
t = sub(t, 'description="bench-16 training-set worker; results go to Hugging Face"',
        f'description="Layer 1 on NuminaMath-1.5 hard questions (GPT-6 Luna, two-shot added) worker; results go to Hugging Face"')
t = re.sub(r"^WORKER_ID = \d+", "WORKER_ID = 0", t, count=1, flags=re.M)

old_hq = t[t.index("    # added by Claude: download the NuminaMath-1.5 hard-question list"):t.index("    # added by Claude: saved embeddings of the benchmark questions")]
files_py = ",\n".join(
    f'        "{m}": {{part: f"layer1_{m}_{{part}}_n{{n}}_{TAG}.json" for part, n in (("numina15", 3600), ("gsm8k_train", 1200), ("math_train", 1200))}}'
    for m in MODELS)
new_hq = f'''    # added by Claude: the per-model Layer-1 target lists (layer1_selection/), pinned to one Hugging Face commit.
    # For each model: its NuminaMath-1.5 targets (row indices, the HARD_QUESTIONS_INDICES_PATH format) and its
    # gsm8k_train / math_train row ids (BENCHMARK_SAMPLE files). All are downloaded; RUN_MODEL and RUN_PARTS choose.
    RUN_MODEL = "gpt-6-luna"     # whose lists this run uses: gpt-6-luna, claude-haiku-5-5, gemma-4-30b, gpt-oss-120b
    RUN_PARTS = ["numina15"]     # this run: NuminaMath-1.5 only; later also "gsm8k_train", "math_train"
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

# CONFIG: targets, guard, distributed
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
    # gsm8k_train / math_train = exactly the rows of this model's lists (BENCHMARK_SAMPLE takes a row-id file).
    _PART_BENCHMARK = {"numina15": "numina_hard", "gsm8k_train": "gsm8k_train", "math_train": "math_train"}
    CONFIG["TARGET_BENCHMARKS"] = [_PART_BENCHMARK[p] for p in RUN_PARTS]
    CONFIG["BENCHMARK_SAMPLE"] = {p: LAYER1_TARGET_PATHS[RUN_MODEL][p] for p in RUN_PARTS if p != "numina15"}
    if CONFIG["BENCHMARK_SAMPLE"]:
        from src.benchmark_data import benchmark_sample_size
        try:   # the cloned code must read row-id files (the BENCHMARK_SAMPLE loader change in src/benchmark_data.py)
            benchmark_sample_size([0], 1)
        except ValueError as _error:
            raise RuntimeError("This code version cannot read row-id files in BENCHMARK_SAMPLE; push the loader "
                               "change first, or keep RUN_PARTS = ['numina15'].") from _error
    CONFIG["BENCHMARK_SAMPLE_SEED"] = 42
    # added by Claude: the duplicate guard blocks a target's (reworded) copies during retrieval for all three kinds of
    # Layer-1 targets; its default leaves numina_hard out. DUPLICATE_GUARD_KEEP_FRACTION (3%) is left as it is.
    CONFIG["DUPLICATE_GUARD_BENCHMARKS"] = ["numina_hard", "gsm8k_train", "math_train"]''')

t = sub(t, 'CONFIG["DISTRIBUTED_RUN_ID"] = "TrainSets_GSM_MATH_ZS3-1S3-R3-Mir5_gpt-6-luna_numina15"',
        f'CONFIG["DISTRIBUTED_RUN_ID"] = "{RUN_ID}"')
t = sub(t, 'CONFIG["DISTRIBUTED_WORKER_COUNT"] = 20', f'CONFIG["DISTRIBUTED_WORKER_COUNT"] = {WORKERS}')

# the old 2,000-question file is no longer downloaded: drop it from both move lists
old_move = ('            "/kaggle/working/hard_questions_n2000_farthest_src-amc_aime20-cn_contest10-aops_forum10-olympiads_ref7-'
            'number_theory3-cn_k1235-other15_seed42_20261119_023944.json",')
for l in [l for l in t.splitlines() if l.startswith(old_move)]:
    t = t.replace(l + "\n", "", 1)

# numina_hard targets are corpus rows: their vectors come from the corpus embedding file (no 8B model on CPU)
anchor = "    # --- 3. Load Target Queries (Benchmarks) ---"
t = sub(t, anchor, '''    # added by Claude: numina_hard targets are corpus rows, and their vectors are those rows of the corpus embedding
    # file (the same model and recipe). The saved benchmark folder holds only the old 2,000-row set, so without this
    # every other target would load MathLeap-Qwen-8B on CPU (~77 s a question).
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

# the experiment: trainsets + two-shot candidates (Layer-1 grouping on), the only change
t = sub(t, '"experiment_name": "allbenchmarks_Zshot3-1shot3-ret3-mir5_gpt-6-luna_numina15_2",',
        f'"experiment_name": "{EXPERIMENT}",')
t = sub(t, '''        # Layer 1 grouping: pairs of the 3 nearest retrieved samples (C(3,2) = 3)
        "APPLY_LAYER1_GROUPING": False,''', '''        # Layer 1 grouping = the two-shot candidates: pairs of the 3 nearest retrieved samples (C(3,2) = 3).
        # changed by Claude: on (was False): the only change to the trainsets experiment.
        "APPLY_LAYER1_GROUPING": True,''')
t = sub(t, "    print(len(q), \"questions\")", "    print(len(q), \"questions\")\n    assert len(q) == 3600 * (\"numina15\" in RUN_PARTS) + 1200 * len([p for p in RUN_PARTS if p != \"numina15\"]), len(q)")
assert "bench-16-trainsets" not in t and "hard_questions_n2000" not in t
put(11, t)

for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
# drop the trailing empty cells
while cells and cells[-1]["cell_type"] == "code" and not "".join(cells[-1]["source"]).strip():
    cells.pop()
nb["metadata"].setdefault("kaggle", {}).update({"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False})
open(OUT, "w", encoding="utf-8").write(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", OUT, len(cells), "cells")
