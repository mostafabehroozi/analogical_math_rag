"""Build select_layer1_targets_kaggle.ipynb: per-model Layer-1 targets (NuminaMath-1.5, gsm8k_train, math_train).

The notebook embeds selection_core.py verbatim (tested locally: test_selection_core.py), so Kaggle runs the same code.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = (HERE / "selection_core.py").read_text(encoding="utf-8")

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Layer-1 targets per model: 30% shared, 70% far apart (MathLeap-Qwen-8B)

Makes the Layer-1 target lists for **four models** (GPT-6 Luna, Claude Haiku 5.5, Gemma 4 30B, GPT-OSS 120B): 6,000
questions per model, 1,200 for each of five benchmarks.

| benchmark | its 1,200 per model come from |
|---|---|
| GSM8K | `gsm8k_train` (7,473) |
| MATH500 | `math_train` (7,500) |
| AIME 2026, OlympiadBench (text-only), Minerva Math | NuminaMath-1.5, split by source (below) |

**Source shares.** For every AIME 2026 / OlympiadBench / Minerva question, its top-1 NuminaMath-1.5 row by MathLeap-Qwen-8B
cosine in the **filtered** corpus (the pipeline's corpus filter: synthetic and duplicate rows hidden, copies of the
question blocked, exactly as `retrieve()` does). A benchmark's 1,200 are split by those shares (largest remainder); the
three splits are added per source.

**30 / 70.** 30% of every source's total is a core all four models run (same rows); the other 70% is each model's own.
Greedy farthest-point (max-min) selection over ONE set of picks: every new row is the allowed one farthest (1 - cosine) from
everything picked so far (the core and all four models, every source); the core first, then the models in turns, inside
their per-source quotas. So a model's rows are far from each other (inner), from the other models' rows (outer) and across
all sources (overall). `gsm8k_train` and `math_train` get the same 30/70 selection inside each set.

**Near-copies: one rule, exact over all pairs** (`sc.COPY_RULE`): the same duplicate key (numbers ignored), or text
similarity >= 0.55 with MathLeap cosine >= 0.80, or text >= 0.85 with cosine >= 0.60. Text alone fires on different
problems that share LaTeX; cosine alone cannot tell a copy from a related problem.

**Rows that can be picked** (NuminaMath-1.5): the hard-question notebook's rules (corpus filter, valid problem and
solution, a non-empty solution text (the target's ground truth), math word problem with a final answer, multiple
choice only from amc_aime, >= 40 characters), no near-copy of
ANY test or Layer-1 training question, minus each source's 1% most isolated rows (outliers a farthest search would grab
first). `gsm8k_train` / `math_train`: one row per text, no near-copy of a test question, nor of the other set's picks.
Every pick rules out its own near-copies for all four models, so no two picks are copies.

**Leakage check** (it stops the run): over every pick of every model together, no two picks are near-copies, no pick is
a near-copy of a test question, and no NuminaMath pick is a near-copy of any training question.

**Inputs**: attach the output of `embed-new-benchmarks` (Minerva / OlympiadBench vectors). **Run**: *GPU T4 x2*, *Internet on*.
**Output** (`/kaggle/working/layer1_targets/`): per model a NuminaMath-1.5 index list (the `HARD_QUESTIONS_INDICES_PATH`
format) and `gsm8k_train` / `math_train` row-id lists, plus `selection_report.json`.
""")

code('''
# Settings
MODELS = ["gpt-6-luna", "claude-haiku-5-5", "gemma-4-30b", "gpt-oss-120b"]
PER_BENCHMARK = 1200
SHARED_FRACTION = 0.30
SHARE_BENCHMARKS = ["aime26", "olympiadbench", "minerva_math"]   # their 1,200 come from NuminaMath-1.5
TRAIN_SETS = ["gsm8k_train", "math_train"]                        # GSM8K's and MATH500's 1,200 come from these
EMBEDDING_MODEL = "MathLeap-Qwen-8B"
OUTER_WEIGHT = 1.0            # 1 = one max-min over every pick (inner and outer count the same)
ISOLATION_QUANTILE = 0.01     # each source's most isolated 1% cannot be picked
ISOLATION_K = 10
SEED = 42

# Eligibility (as numinamath15_hard_questions_kaggle.ipynb)
MIN_PROBLEM_CHARS = 40
MCQ_SOURCES = {"amc_aime"}
NO_ANSWER = {"", "proof", "notfound", "none", "nan"}
# No copy / near-copy of a test or Layer-1 training question may be picked.
GUARD_BENCHMARKS = ["math500", "gsm8k", "aime25", "aime26", "minerva_math", "olympiadbench",
                    "gsm8k_train", "math_train", "aime22", "aime23", "aime24"]
TEST_BENCHMARKS = ["math500", "gsm8k", "aime25", "aime26", "minerva_math", "olympiadbench"]
# A near-copy is sc.COPY_RULE, one rule everywhere, exact over all pairs: the same duplicate key (numbers ignored), or
# text similarity >= 0.55 with MathLeap cosine >= 0.80, or text >= 0.85 with cosine >= 0.60.

REPO_URL = "https://github.com/mostafabehroozi/analogical_math_rag.git"
REPO_BRANCH = "bge-m3-question-embeddings"
OUT = "/kaggle/working/layer1_targets"
''')

code('''
# Repository code, and the selector (layer1_selection/selection_core.py, embedded verbatim)
import datetime, glob, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

CODE_DIR = "/tmp/analogical_math_rag"
shutil.rmtree(CODE_DIR, ignore_errors=True)
subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, CODE_DIR], check=True)
CODE_COMMIT = subprocess.run(["git", "-C", CODE_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
sys.path.insert(0, CODE_DIR)
os.chdir(CODE_DIR)
SELECTOR_SOURCE = %s
os.makedirs("/tmp/layer1_selection", exist_ok=True)
open("/tmp/layer1_selection/selection_core.py", "w", encoding="utf-8").write(SELECTOR_SOURCE)
sys.path.insert(0, "/tmp/layer1_selection")
import selection_core as sc

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
STARTED_AT = datetime.datetime.now(datetime.timezone.utc).isoformat()
DEV = torch.device("cuda:0")
print("code commit:", CODE_COMMIT, "| selector sha1:", hashlib.sha1(SELECTOR_SOURCE.encode()).hexdigest()[:12],
      "| GPUs:", torch.cuda.device_count())
''' % json.dumps(CORE))

code('''
# NuminaMath-1.5 at the embedded revision, its row order, the corpus filter and the eligible rows
from config import CONFIG
from src.corpus_filter import EXEMPLAR_CORPUS_PRESETS, apply_exemplar_corpus, build_corpus_filter, embedding_preset
from src.utils import load_exemplar_corpus
from src.query_embeddings import benchmark_question_texts, text_key
from src.duplicate_guard import text_similarity

CONFIG["EXEMPLAR_CORPUS"] = "NuminaMath-1.5"
CONFIG["EXEMPLAR_EMBEDDING_MODEL"] = EMBEDDING_MODEL
CONFIG["CORPUS_FILTER_ENABLED"] = True
apply_exemplar_corpus(CONFIG)
PRESET = EXEMPLAR_CORPUS_PRESETS["NuminaMath-1.5"]
t0 = time.time()
dataset = load_exemplar_corpus(CONFIG)
assert dataset is not None and len(dataset) == PRESET["rows"], "NuminaMath-1.5 did not load whole"
meta = dataset.select_columns(["problem", "source", "question_type", "problem_is_valid", "solution_is_valid",
                               "answer"]).to_pandas()
rows_file = hf_hub_download(PRESET["embedding_source"]["repo_id"], "embeddings/NuminaMath-1.5_rows.parquet",
                            repo_type="dataset", revision=PRESET["embedding_source"]["revision"])
sha1 = meta["problem"].map(lambda t: hashlib.sha1((t if isinstance(t, str) else "").encode("utf-8")).hexdigest())
assert (pd.read_parquet(rows_file, columns=["problem_sha1"])["problem_sha1"].to_numpy() == sha1.to_numpy()).all(), \\
    "row order differs from the embedded rows"
corpus_filter = build_corpus_filter(dataset, CONFIG)
src = meta["source"].astype(str).str.strip().str.lower().to_numpy()
usable = ~corpus_filter.excluded

answer = meta["answer"].fillna("").astype(str).str.strip().str.lower()
qtype = meta["question_type"].fillna("").astype(str)
valid = ((meta["problem_is_valid"] == "Yes") & (meta["solution_is_valid"] == "Yes")).to_numpy()
gradable = (((qtype == "math-word-problem") | ((qtype == "MCQ") & pd.Series(src).isin(MCQ_SOURCES)))
            & ~answer.isin(NO_ANSWER)).to_numpy()
long_enough = (meta["problem"].fillna("").str.strip().str.len() >= MIN_PROBLEM_CHARS).to_numpy()
# A numina_hard target's ground truth is its solution: Layer 1 (its grouping, the distributed manifest) refuses an
# empty one, so a row without a solution text can never be a target.
has_solution = np.array([bool(s_ and str(s_).strip()) for s_ in dataset["solution"]], dtype=bool)

GUARD_TEXTS = benchmark_question_texts(GUARD_BENCHMARKS)
key_copy = np.zeros(len(meta), dtype=bool)
KEY_COPIES = {}
for name, questions in GUARD_TEXTS.items():
    hits = [corpus_filter.copies_of(q) for q in questions]
    rows = np.unique(np.concatenate(hits)) if hits else np.zeros(0, dtype=np.int64)
    key_copy[rows] = True
    KEY_COPIES[name] = {"questions": len(questions), "with_key_copies": int(sum(h.size > 0 for h in hits)),
                        "corpus_rows": int(rows.size)}
eligible = usable & valid & gradable & long_enough & has_solution & ~key_copy
print(f"loaded in {time.time() - t0:.0f}s; usable {usable.sum():,}, eligible {eligible.sum():,}")
print(json.dumps(KEY_COPIES))
''')

code('''
# The MathLeap corpus matrix: usable rows only, unit length, float16 on cuda:0 (about 4.7 GB)
files = embedding_preset(CONFIG)
source = files["embedding_source"]
t0 = time.time()
emb_path = hf_hub_download(source["repo_id"], source["filename"], repo_type=source["repo_type"],
                           revision=source["revision"], local_dir="/tmp/corpus_embeddings")
assert os.path.getsize(emb_path) == source["bytes"], "corpus embedding file size differs"
EMB = np.load(emb_path, mmap_mode="r")
assert EMB.shape == (len(meta), 4096), EMB.shape
USABLE_ROWS = np.flatnonzero(usable)
C = torch.empty((len(USABLE_ROWS), EMB.shape[1]), dtype=torch.float16, device=DEV)
for i in range(0, len(USABLE_ROWS), 32768):
    part = torch.from_numpy(np.asarray(EMB[USABLE_ROWS[i:i + 32768]], dtype=np.float32)).to(DEV)
    C[i:i + 32768] = (part / part.norm(dim=1, keepdim=True).clamp_min(1e-12)).half()
del EMB
os.remove(emb_path)
POS = {int(r): i for i, r in enumerate(USABLE_ROWS)}  # corpus row -> position in C
print(f"corpus matrix {tuple(C.shape)} on {DEV} in {time.time() - t0:.0f}s")
''')

code('''
# Question vectors: the saved MathLeap folder (pinned) for every benchmark it has, the attached run for the two new ones
from src.corpus_filter import EMBEDDING_MODEL_PRESETS
saved = EMBEDDING_MODEL_PRESETS[EMBEDDING_MODEL]["benchmark_embeddings_source"]
new_dirs = glob.glob(f"/kaggle/input/**/benchmark_embeddings/{EMBEDDING_MODEL}", recursive=True)
assert new_dirs, "attach the output of the embed-new-benchmarks notebook (Add input > Your work)"
NEW_DIR = new_dirs[0]
QV, QSOURCE = {}, {}
for name in sorted(set(GUARD_BENCHMARKS) | set(SHARE_BENCHMARKS) | set(TRAIN_SETS)):
    if os.path.exists(os.path.join(NEW_DIR, f"{name}.npy")) and name in ("minerva_math", "olympiadbench"):
        vec_path, text_path = os.path.join(NEW_DIR, f"{name}.npy"), os.path.join(NEW_DIR, f"{name}_texts.json")
        QSOURCE[name] = f"attached run: {NEW_DIR}"
    else:
        get = lambda f: hf_hub_download(saved["repo_id"], f"{saved['folder']}/{f}", repo_type="dataset",
                                        revision=saved["revision"])
        vec_path, text_path = get(f"{name}.npy"), get(f"{name}_texts.json")
        QSOURCE[name] = f"{saved['repo_id']}@{saved['revision']}/{saved['folder']}"
    texts = json.load(open(text_path, encoding="utf-8"))
    expected = GUARD_TEXTS[name] if name in GUARD_TEXTS else benchmark_question_texts([name])[name]
    assert texts == expected, f"{name}: saved texts differ from the loader's questions"
    v = np.load(vec_path).astype(np.float32)
    assert v.shape == (len(texts), 4096) and np.isfinite(v).all(), (name, v.shape)
    QV[name] = v / np.linalg.norm(v, axis=1, keepdims=True)
print({k: v.shape[0] for k, v in QV.items()})
print(json.dumps(QSOURCE, indent=1))


def topk_usable(vectors, k, block_texts=None, chunk=256):
    """Top-k usable corpus rows (corpus row ids, cosines) per query; copies of each query's own text blocked."""
    rows_out, sims_out = [], []
    for i in range(0, len(vectors), chunk):
        q = torch.from_numpy(vectors[i:i + chunk]).to(DEV).half()
        s = (q @ C.T).float()
        if block_texts is not None:
            for j, text in enumerate(block_texts[i:i + chunk]):
                pos = [POS[int(r)] for r in corpus_filter.copies_of(text) if int(r) in POS]
                if pos:
                    s[j, pos] = -float("inf")
        top = torch.topk(s, k, dim=1)
        rows_out.append(USABLE_ROWS[top.indices.cpu().numpy()])
        sims_out.append(top.values.cpu().numpy())
    return np.concatenate(rows_out), np.concatenate(sims_out)
''')

code('''
# Source shares: each benchmark's top-1 source in the filtered corpus (top-5 / top-10 shares reported too)
SHARES, SHARE_DETAIL = {}, {}
for name in SHARE_BENCHMARKS + ["aime25", "math500", "gsm8k"]:   # the last three only to compare with the old report
    rows, sims = topk_usable(QV[name], 10, GUARD_TEXTS[name])
    top1 = src[rows[:, 0]]
    detail = {"n": len(top1), "top1": sc.source_shares(top1), "top5": sc.source_shares(src[rows[:, :5]].ravel()),
              "top10": sc.source_shares(src[rows].ravel()),
              "top1_cosine_mean": float(sims[:, 0].mean()), "top1_cosine_median": float(np.median(sims[:, 0]))}
    SHARE_DETAIL[name] = detail
    if name in SHARE_BENCHMARKS:
        SHARES[name] = detail["top1"]
    print(f"{name} (n={len(top1)}): top-1 " + ", ".join(f"{s} {p:.1%}" for s, p in detail["top1"].items()))
# reports/benchmark_neighbour_sources.md (MathLeap, filtered): AIME 2026 top-1 aops_forum 37%, olympiads 33%, amc_aime 13%
a26 = SHARE_DETAIL["aime26"]["top1"]
print("AIME 2026 vs the earlier report:", {s: round(a26.get(s, 0), 3) for s in ("aops_forum", "olympiads", "amc_aime")})
''')

code('''
# Quotas: 1,200 per benchmark split by its shares, summed per source, then 30% core / 70% per model
QUOTAS = sc.benchmark_quotas(SHARES, PER_BENCHMARK)
TOTALS = sc.source_totals(QUOTAS)
CORE_Q, OWN_Q = sc.split_shared(TOTALS, SHARED_FRACTION)
table = pd.DataFrame({**{b: pd.Series(q) for b, q in QUOTAS.items()}, "total": pd.Series(TOTALS),
                      "core": pd.Series(CORE_Q), "own per model": pd.Series(OWN_Q)}).fillna(0).astype(int)
table["rows needed"] = table["core"] + len(MODELS) * table["own per model"]
print(table.sort_values("total", ascending=False).to_string())
print("per model:", sum(CORE_Q.values()) + sum(OWN_Q.values()), "| core:", sum(CORE_Q.values()),
      "| distinct rows:", int(table["rows needed"].sum()))
''')

code('''
# The near-copy rule's inputs: every text's feature set (the duplicate guard's) and duplicate key, cached by text
from src.corpus_filter import DUPLICATE_KEY_FUNCTIONS
from src.duplicate_guard import text_features
dup_key = DUPLICATE_KEY_FUNCTIONS[corpus_filter.settings["duplicate_match"]]
FEATURES = {}
def features_of(text):
    k = text_key(text)
    if k not in FEATURES:
        FEATURES[k] = text_features(text)
    return FEATURES[k]
QF = {name: [features_of(q) for q in GUARD_TEXTS[name]] for name in GUARD_TEXTS}
QK = {name: [dup_key(q) for q in GUARD_TEXTS[name]] for name in GUARD_TEXTS}
TEST_KEYS = {k for b in TEST_BENCHMARKS for k in QK[b]}
print("rule:", sc.COPY_RULE)
''')

code('''
# NuminaMath-1.5: no eligible row may be a near-copy of ANY test or Layer-1 training question (exact, every row)
t0 = time.time()
ELIG_ROWS = np.flatnonzero(eligible)
finder_e = sc.CopyFinder(C[torch.as_tensor([POS[int(r)] for r in ELIG_ROWS], device=DEV)],
                         [features_of(meta["problem"][int(r)]) for r in ELIG_ROWS],
                         [dup_key(meta["problem"][int(r)]) for r in ELIG_ROWS], device="cuda:0")
print(f"finder over {len(finder_e):,} eligible rows in {time.time() - t0:.0f}s")
near_copy = np.zeros(len(meta), dtype=bool)
NEAR_COPIES = {}
for name in GUARD_BENCHMARKS:
    hits = finder_e.copies_of_many(QV[name], QF[name], QK[name])
    rows = np.unique(np.concatenate([ELIG_ROWS[h] for h in hits if len(h)] or [np.zeros(0, dtype=np.int64)]))
    near_copy[rows] = True
    NEAR_COPIES[name] = {"questions_with_copies": int(sum(len(h) > 0 for h in hits)), "rows": int(rows.size)}
del finder_e
torch.cuda.empty_cache()
print(f"near-copies in {time.time() - t0:.0f}s:", json.dumps(NEAR_COPIES), "| eligible rows removed:",
      int((eligible & near_copy).sum()))
candidates_mask = eligible & ~near_copy & np.isin(src, list(TOTALS))
''')

code('''
# The pool: no outliers; and every pick rules out its own near-copies for every model (exact), so no two picks are copies
CAND_ROWS = np.flatnonzero(candidates_mask)
XC = C[torch.as_tensor([POS[int(r)] for r in CAND_ROWS], device=DEV)]
groups = src[CAND_ROWS]
cand_feats = [features_of(meta["problem"][int(r)]) for r in CAND_ROWS]
cand_keys = [dup_key(meta["problem"][int(r)]) for r in CAND_ROWS]
finder_c = sc.CopyFinder(XC, cand_feats, cand_keys, device="cuda:0")
t0 = time.time()
keep, density = sc.isolation_mask(XC, groups, ISOLATION_QUANTILE, k=ISOLATION_K, seed=SEED, device="cuda:0")
POOL = {s: int(((groups == s) & keep).sum()) for s in TOTALS}
print(f"isolation in {time.time() - t0:.0f}s; removed {int((~keep).sum())} of {len(keep)}")
CAPACITY = sc.check_capacity(POOL, CORE_Q, OWN_Q, len(MODELS))
print(json.dumps(CAPACITY, indent=1))
''')

code('''
# NuminaMath-1.5 selection: core, then the four models in turns (greedy max-min on cuda:0); a pick's copies drop out
RULED_OUT = {"numina15": 0}
def numina_conflicts(idx, cos):
    found = finder_c.copies(features=cand_feats[idx], key=cand_keys[idx], cosines=cos)
    RULED_OUT["numina15"] += max(0, len(found) - 1)
    return found
t0 = time.time()
core_pos, parts_pos = sc.select_core_and_models(XC, groups, CORE_Q, OWN_Q, len(MODELS), seed=SEED, device="cuda:0",
                                                outer_weight=OUTER_WEIGHT, allowed=keep, progress_every=2000,
                                                conflicts=numina_conflicts)
NUMINA_CORE = [int(CAND_ROWS[p]) for p in core_pos]
NUMINA_OWN = {m: [int(CAND_ROWS[p]) for p in part] for m, part in zip(MODELS, parts_pos)}
print(f"selected in {time.time() - t0:.0f}s: core {len(NUMINA_CORE)}, own", {m: len(v) for m, v in NUMINA_OWN.items()},
      "| copies ruled out by picks:", RULED_OUT["numina15"])
''')

code('''
# gsm8k_train and math_train: the same 30 / 70 max-min selection inside each set. The pool: one row per text, no
# near-copy of a TEST question (exact), no near-copy of the other set's picks, no outliers; a pick rules out its copies.
TRAIN = {}
for name in TRAIN_SETS:
    texts = GUARD_TEXTS[name]
    first = {}
    for i, t in enumerate(texts):
        first.setdefault(text_key(t.strip()), i)
    ids = np.array(sorted(first.values()))
    xt = torch.from_numpy(QV[name][ids]).to(DEV)
    feats_t = [QF[name][i] for i in ids]
    keys_t = [QK[name][i] for i in ids]
    finder_t = sc.CopyFinder(xt, feats_t, keys_t, device="cuda:0")
    test_copy = np.zeros(len(ids), dtype=bool)
    for b in TEST_BENCHMARKS:
        for hit in finder_t.copies_of_many(QV[b], QF[b], QK[b]):
            test_copy[hit] = True
    cross = np.zeros(len(ids), dtype=bool)
    for prev, t in TRAIN.items():
        rows = t["core"] + [r for part in t["own"].values() for r in part]
        for hit in finder_t.copies_of_many(QV[prev][rows], [QF[prev][r] for r in rows], [QK[prev][r] for r in rows]):
            cross[hit] = True
    g = np.array(["all"] * len(ids), dtype=object)
    keep_t, _ = sc.isolation_mask(xt, g, ISOLATION_QUANTILE, k=ISOLATION_K, seed=SEED, device="cuda:0")
    allowed_t = ~test_copy & ~cross & keep_t
    core_n = int(round(SHARED_FRACTION * PER_BENCHMARK))
    sc.check_capacity({"all": int(allowed_t.sum())}, {"all": core_n}, {"all": PER_BENCHMARK - core_n}, len(MODELS))
    RULED_OUT[name] = 0
    def train_conflicts(idx, cos, finder_t=finder_t, feats_t=feats_t, keys_t=keys_t, name=name):
        found = finder_t.copies(features=feats_t[idx], key=keys_t[idx], cosines=cos)
        RULED_OUT[name] += max(0, len(found) - 1)
        return found
    c, parts = sc.select_core_and_models(xt, g, {"all": core_n}, {"all": PER_BENCHMARK - core_n}, len(MODELS),
                                         seed=SEED, device="cuda:0", outer_weight=OUTER_WEIGHT, allowed=allowed_t,
                                         conflicts=train_conflicts)
    TRAIN[name] = {"rows": len(texts), "distinct": len(ids), "test_copies_removed": int(test_copy.sum()),
                   "copies_of_other_train_set_removed": int((cross & ~test_copy).sum()),
                   "isolated_removed": int((~keep_t).sum()), "pool": int(allowed_t.sum()),
                   "copies_ruled_out_by_picks": RULED_OUT[name],
                   "core": [int(ids[p]) for p in c], "own": {m: [int(ids[p]) for p in part] for m, part in zip(MODELS, parts)},
                   "vectors": xt, "ids": ids}
    print(name, {k: v for k, v in TRAIN[name].items() if k not in ("core", "own", "vectors", "ids")},
          "core", len(TRAIN[name]["core"]), "own", {m: len(v) for m, v in TRAIN[name]["own"].items()})
''')

code('''
# Leakage check over EVERY pick of every model (NuminaMath-1.5, gsm8k_train, math_train together), exact under the rule:
# no two picks are near-copies, no pick is a near-copy of a test question, and no NuminaMath pick is a near-copy of ANY
# Layer-1 training question (picked or not). It stops the run.
picks = [("numina15", r) for r in sorted(set(NUMINA_CORE).union(*map(set, NUMINA_OWN.values())))]
pick_text = [meta["problem"][r] for _, r in picks]
pick_vecs = [C[torch.as_tensor([POS[r] for _, r in picks], device=DEV)].float().cpu().numpy()]
n_numina = len(picks)
for name, t in TRAIN.items():
    rows = sorted(set(t["core"]).union(*map(set, t["own"].values())))
    picks += [(name, r) for r in rows]
    pick_text += [GUARD_TEXTS[name][r] for r in rows]
    pick_vecs.append(QV[name][rows])
PX = np.concatenate(pick_vecs)
t0 = time.time()
finder_p = sc.CopyFinder(PX, [features_of(x) for x in pick_text], [dup_key(x) for x in pick_text], device="cuda:0")
pair_hits = [(picks[i], picks[j]) for i, j in finder_p.copy_pairs_inside()]
test_hits = [(b, picks[p]) for b in TEST_BENCHMARKS
             for h in finder_p.copies_of_many(QV[b], QF[b], QK[b]) for p in h]
finder_n = sc.CopyFinder(PX[:n_numina], [features_of(x) for x in pick_text[:n_numina]],
                         [dup_key(x) for x in pick_text[:n_numina]], device="cuda:0")
train_hits = [(name, picks[p]) for name in GUARD_BENCHMARKS if name not in TEST_BENCHMARKS
              for h in finder_n.copies_of_many(QV[name], QF[name], QK[name]) for p in h]
LEAKAGE = {"rule": sc.COPY_RULE, "picks_checked": len(picks), "copy_pairs_among_picks": pair_hits,
           "picks_copying_a_test_question": test_hits, "numina_picks_copying_a_training_question": train_hits}
print(f"leakage check in {time.time() - t0:.0f}s:", {k: (len(v) if isinstance(v, list) else v) for k, v in LEAKAGE.items()})
assert not pair_hits and not test_hits and not train_hits, "a pick is a near-copy of another pick, a test or a training question"
''')

code('''
# Checks and how spread out the picks are (cosine to the nearest other pick; lower = more spread), vs random
def nn_corpus(rows, others=None):
    p = [POS[r] for r in rows]
    o = None if others is None else [POS[r] for r in others]
    return sc.nearest_neighbour_cosine(C, p, o, device="cuda:0")

rng = np.random.default_rng(SEED)
def random_like(rows):
    """Random eligible rows with the same source counts."""
    out = []
    for s, n in pd.Series(src[rows]).value_counts().items():
        pool = CAND_ROWS[(groups == s) & keep]
        out += list(rng.choice(pool, n, replace=False))
    return [int(r) for r in out]

CHECKS = {"numina": {}, "train": {}}
core_set = set(NUMINA_CORE)
for m in MODELS:
    rows = NUMINA_CORE + NUMINA_OWN[m]
    assert len(rows) == len(set(rows)) == sum(TOTALS.values()), m
    assert usable[rows].all() and eligible[rows].all() and not near_copy[rows].any(), m
    assert has_solution[rows].all(), f"{m}: a NuminaMath target has no solution (Layer 1 refuses an empty ground truth)"
    counts = pd.Series(src[rows]).value_counts().to_dict()
    assert counts == {s: n for s, n in TOTALS.items() if n}, (m, counts)
    for other in MODELS:
        if other != m:
            assert set(rows) & set(NUMINA_CORE + NUMINA_OWN[other]) == core_set, (m, other)
    others = [r for o in MODELS if o != m for r in NUMINA_OWN[o]]
    rand = random_like(rows)
    CHECKS["numina"][m] = {
        "inner_nn_cosine_mean": float(nn_corpus(rows).mean()), "random_inner_nn_cosine_mean": float(nn_corpus(rand).mean()),
        "own_to_other_models_nn_cosine_mean": float(nn_corpus(NUMINA_OWN[m], others).mean()),
        "source_counts": counts}
all_rows = NUMINA_CORE + [r for m in MODELS for r in NUMINA_OWN[m]]
CHECKS["numina"]["all_picks"] = {"distinct": len(set(all_rows)), "nn_cosine_mean": float(nn_corpus(all_rows).mean()),
                                 "random_nn_cosine_mean": float(nn_corpus(random_like(all_rows)).mean())}
from src.benchmark_data import load_huggingface_benchmark
for name, t in TRAIN.items():
    _, train_truths = load_huggingface_benchmark(name)
    where = {int(i): k for k, i in enumerate(t["ids"])}
    for m in MODELS:
        assert all(str(train_truths[r]).strip() for r in t["core"] + t["own"][m]), f"{name}: an empty ground truth"
        rows = t["core"] + t["own"][m]
        assert len(rows) == len(set(rows)) == PER_BENCHMARK
    rand = list(rng.choice(len(t["ids"]), PER_BENCHMARK, replace=False))
    sel = [where[i] for i in t["core"] + t["own"][MODELS[0]]]
    CHECKS["train"][name] = {
        "inner_nn_cosine_mean": float(sc.nearest_neighbour_cosine(t["vectors"], sel, device="cuda:0").mean()),
        "random_inner_nn_cosine_mean": float(sc.nearest_neighbour_cosine(t["vectors"], rand, device="cuda:0").mean())}
print(json.dumps(CHECKS, indent=1))
''')

code('''
# Files: per model a NuminaMath-1.5 index list (HARD_QUESTIONS_INDICES_PATH format) and gsm8k_train / math_train row ids
TAG = f"mathleap_core{int(SHARED_FRACTION * 100)}_seed{SEED}"
FILES = {}
for k, m in enumerate(MODELS):
    order = np.random.default_rng([SEED, k]).permutation(len(NUMINA_CORE) + len(NUMINA_OWN[m]))
    rows = NUMINA_CORE + NUMINA_OWN[m]
    lists = {"numina15": [rows[i] for i in order]}
    for name, t in TRAIN.items():
        both = t["core"] + t["own"][m]
        lists[name] = [both[i] for i in np.random.default_rng([SEED, k, len(name)]).permutation(len(both))]
    for part, ids in lists.items():
        fname = f"layer1_{m}_{part}_n{len(ids)}_{TAG}.json"
        with open(os.path.join(OUT, fname), "w") as f:
            json.dump([int(i) for i in ids], f)
        FILES.setdefault(m, {})[part] = fname
REPORT = {
    "status": "complete", "started_at": STARTED_AT,
    "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "files": FILES,
    "formats": {"numina15": "JSON list[int] of AI-MO/NuminaMath-1.5 row indices at revision " + PRESET["revision"]
                            + " (HARD_QUESTIONS_INDICES_PATH)",
                "gsm8k_train / math_train": "JSON list[int] of row positions in the split as src/benchmark_data.py loads it"},
    "code": {"repo": REPO_URL, "branch": REPO_BRANCH, "commit": CODE_COMMIT,
             "selector_sha1": hashlib.sha1(SELECTOR_SOURCE.encode()).hexdigest()},
    "settings": {"models": MODELS, "per_benchmark": PER_BENCHMARK, "shared_fraction": SHARED_FRACTION,
                 "share_benchmarks": SHARE_BENCHMARKS, "train_sets": TRAIN_SETS, "embedding_model": EMBEDDING_MODEL,
                 "outer_weight": OUTER_WEIGHT, "isolation_quantile": ISOLATION_QUANTILE, "isolation_k": ISOLATION_K,
                 "seed": SEED, "min_problem_chars": MIN_PROBLEM_CHARS, "mcq_sources": sorted(MCQ_SOURCES),
                 "guard_benchmarks": GUARD_BENCHMARKS, "test_benchmarks": TEST_BENCHMARKS,
                 "copy_rule": sc.COPY_RULE, "corpus_filter": corpus_filter.signature},
    "question_vectors": QSOURCE, "corpus_embeddings": {k: source[k] for k in ("repo_id", "revision", "filename", "sha256")},
    "eligibility": {"rows": int(len(meta)), "usable": int(usable.sum()), "eligible": int(eligible.sum()),
                    "no_solution_rows": int((~has_solution).sum()),
                    "key_copies": KEY_COPIES, "near_copy_rows": NEAR_COPIES,
                    "candidates_in_quota_sources": int(candidates_mask.sum()), "isolated_removed": int((~keep).sum()),
                    "copies_ruled_out_by_picks": RULED_OUT,
                    "pool_per_source": POOL},
    "shares": SHARE_DETAIL, "quotas_per_benchmark": QUOTAS, "source_totals": TOTALS,
    "core_per_source": CORE_Q, "own_per_source_per_model": OWN_Q, "capacity": CAPACITY,
    "numina_core": NUMINA_CORE, "numina_own": NUMINA_OWN,
    "train": {n: {k: v for k, v in t.items() if k not in ("vectors", "ids")} for n, t in TRAIN.items()},
    "checks": CHECKS, "leakage_check": LEAKAGE,
}
with open(os.path.join(OUT, "selection_report.json"), "w") as f:
    json.dump(REPORT, f, indent=1, default=str)
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(os.path.join(OUT, f)))
''')

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "select_layer1_targets_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
