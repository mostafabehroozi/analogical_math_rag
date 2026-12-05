# %% [markdown]
# # BAAI/bge-m3 science embeddings (question statements only): one notebook for every Kaggle account
#
# Everything goes into **your** Hugging Face dataset **`mostafabehroozi/non-math_ds`** (the same place as before),
# in its own folders (`embeddings/bge-m3/`, `benchmark_embeddings/bge-m3/`).
#
# | Order | Job | Text that is embedded |
# |---|---|---|
# | 1 | GPQA + MMLU-Pro benchmarks | the question statement only (no options, no instruction) |
# | 2 | `nvidia/Nemotron-Science-v1` (226,334 rows, the corpus for GPQA) | the question statement only (no reasoning, no answer) |
# | 3 | `nvidia/OpenScienceReasoning-2` (1,600,812 rows, the corpus for MMLU-Pro) | the question statement only (no reasoning, no answer) |
#
# The corpus questions are the cleaned questions of `corpus/<C>_rows.parquet` (instruction-template paragraphs removed;
# every question is checked against the table's sha1). bge-m3 dense recipe: CLS token, L2-normalised, up to 8,192
# tokens (the model's limit; a longer question would be cut there and is flagged per row, none is expected).
#
# ## How to use it
# 1. **You, once:** paste your Hugging Face token into `MY_HF_TOKEN` in the first code cell, then give this notebook
#    to your collaborators.
# 2. **Everyone:** Kaggle → *Create → New Notebook → File → Import Notebook* (this file; it comes with *GPU T4 x2* and
#    Internet on) → *Save Version → Save*. When it ends (after ~12 h), *Save Version → Save* again. Nothing else.
#
# ## How the work is shared (automatic)
# * Every job is cut into fixed **shares** (12 / 40). A running notebook takes one **free** share, embeds its
#   chunks, then takes the next free one.
# * Taking a share is an atomic commit on Hugging Face: if two notebooks start in the same second, only one gets it
#   and the other picks another share.
# * While it works, a notebook **renews its hold every 10 minutes**. If it crashes or is stopped, the renewals stop and
#   the share is **free again after 45 minutes**; the next notebook continues it from the last uploaded chunk.
# * Every finished chunk is uploaded (at least every 10 minutes), so a crash loses at most the chunk in progress.
# * When all chunks of a job are there, the next free notebook merges them into one file. GPU and TPU (*TPU v5e-8*,
#   after Kaggle's identity check) are both detected and used automatically.
#
# **Checks before anything is uploaded**: the model must reproduce its model card's example, give the same vectors in a
# batch and one by one, and agree (cosine ≥ 0.999) with chunks other notebooks already uploaded.
#
# Files (`M` = `bge-m3`, `C` = corpus):
# ```
# embeddings/M/embedding_C_with_M.npy           float16 [rows, 1024] unit vectors, row i = row i of corpus/C_rows.parquet
# embeddings/M/C_M_manifest.json                recipe, checks, which hardware made which chunks
# embeddings/M/C_parts/part_XXXXX.npy/.json     chunks until the merge (the .json says who made it and how)
# benchmark_embeddings/M/                       mmlu_pro_question.npy, gpqa_question.npy (+ rows files, manifest)
# claims/M/...                                  which notebook holds which share right now (renewed every 10 min)
# status/workers/<notebook>.json                one live progress file per running notebook
# ```

# %%
# Settings: nothing needs to be changed
import os
import time
from pathlib import Path

SESSION_T0 = time.time()
import sys


class _Tee:
    """Everything this notebook prints also goes to LOG_FILE, which is uploaded to Hugging Face (logs/<notebook>.txt)
    with every progress update, so a run's log can be read from anywhere."""

    def __init__(self, stream, path):
        self.stream, self.fh = stream, open(path, "a", encoding="utf-8", errors="replace")

    def write(self, text):
        self.stream.write(text)
        self.fh.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


LOG_FILE = "/kaggle/working/worker_log.txt" if os.path.isdir("/kaggle/working") else "worker_log.txt"
if not isinstance(sys.stdout, _Tee):
    sys.stdout, sys.stderr = _Tee(sys.stdout, LOG_FILE), _Tee(sys.stderr, LOG_FILE)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # long texts: no memory fragmentation
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

MY_HF_TOKEN = ""       # <- paste YOUR Hugging Face token here once (it needs write access to the dataset)
WORKER_LABEL = ""      # optional: a name for the progress board, e.g. "sara"
TARGET_REPO = "mostafabehroozi/non-math_ds"

MODEL = {"name": "bge-m3", "hf": "BAAI/bge-m3",  # 2026-12-05: XLM-RoBERTa encoder, 568M, dense 1024-d; own folder on HF
         "revision": "5617a9f61b028005a4858fdac845db406aefb181",
         "replicate": True,   # small enough for one copy per T4 (and per TPU chip): all devices work in parallel
         # the model card's dense example (BGEM3FlagModel, max_length 8192): queries x passages
         "card_texts": ["What is BGE M3?", "Defination of BM25",
                        "BGE M3 is an embedding model supporting dense retrieval, lexical matching and multi-vector "
                        "interaction.",
                        "BM25 is a bag-of-words retrieval function that ranks a set of documents based on the query "
                        "terms appearing in each document"],
         "card_scores": [[0.6265, 0.3477], [0.3499, 0.678]]}
CORPORA = {
    "Nemotron-Science-v1": {"hf": "nvidia/Nemotron-Science-v1", "revision": "82e1af468197076b4f0f392c239274eac032adc7",
                            "format": "messages_jsonl", "files": {"MCQ": "data/MCQ.jsonl", "RQA": "data/RQA.jsonl"},
                            "benchmark": "gpqa"},
    "OpenScienceReasoning-2": {"hf": "nvidia/OpenScienceReasoning-2",
                               "revision": "174b02c9cdf231f220765b2a1d5ece4550921894", "format": "parquet",
                               "file": "train/OpenScienceReasoning-2.parquet", "benchmark": "mmlu_pro"},
}
JOBS = [  # (view, corpus, shares) in order of priority; "question" = the question statement only
    ("question", "Nemotron-Science-v1", 12),       # 23 chunks of 10,000 rows -> ~2 per share
    ("question", "OpenScienceReasoning-2", 40),    # 161 chunks -> ~4 per share
]
MMLU_PRO = {"hf": "TIGER-Lab/MMLU-Pro", "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be", "split": "test"}
GPQA = {"hf": "Idavidrein/gpqa", "revision": "83022cefff930aea54f654c0b282e74b9eeda5c6",
        "files": {"extended": "gpqa_extended.csv", "main": "gpqa_main.csv", "diamond": "gpqa_diamond.csv"}}
# bge-m3 needs no instruction on either side: benchmark and corpus questions are embedded as they are

MAX_SEQ_LENGTH = 8192       # bge-m3's limit (8,194 positions): every question is embedded whole up to it
FULL_SEQ_LENGTH = 8192      # the same for the benchmarks
CHUNK_ROWS = {"question": 10_000}
STORE_DTYPE = "float16"
RECIPE_VERSION = 1
LEASE_MINUTES = 45          # a share not renewed for this long (crashed / stopped notebook) is free again
HEARTBEAT_MINUTES = 10      # a working notebook renews its share this often
PART_COMMIT_MINUTES = 10    # finished chunks are uploaded at least this often
WAIT_FOR_OTHERS_HOURS = {"gpu": 0.8, "tpu": 0.8, "cpu": 8.0}  # when all that is left is held by other notebooks
AGREEMENT_MIN_COS = 0.999
AGREEMENT_ROWS = 48
AGREEMENT_MAX_TOKENS = 2048  # agreement rows are picked among the shorter ones (cheap)
SESSION_HOURS = {"gpu": 12.0, "tpu": 9.0, "cpu": 12.0}  # Kaggle's limits; new work stops ~40 min before them

GPU_TOKENS_PER_BATCH = 32768  # padded tokens per forward pass (per T4 copy)
GPU_MAX_BATCH = 512
TPU_MESH = (2, 4)            # (data, model): batch split in 2, every weight matrix split over 4 chips
TPU_TOKENS_PER_BATCH = 65536
TPU_SEQ_BUCKETS = (32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)
TPU_ATTN_BLOCK = 512         # attention in blocks of this many queries (an 8k-token text fits in memory)
TPU_MATMUL = "auto"          # "auto" = the fastest of bf16 / high (3-pass bf16) / f32 that agrees with the GPU chunks
if MODEL.get("replicate"):   # small model (568M): a whole copy on every TPU chip, each chip embeds its own texts
    TPU_MESH, TPU_TOKENS_PER_BATCH = (8, 1), 131072   # 8 chips x 16k padded tokens each per step

# Tests only (CPU session): tiny model, a few rows, everything written under _test/<TEST_ID>/ in the same repo
TEST_ROWS = None             # e.g. 24
TEST_ENGINE = None           # "torch" or "jax"
TEST_ID = None               # e.g. "q1"
TEST_MAX_CHUNKS = None       # stop after this many chunks

ROOT = ""
ROW_LIMIT = None
WORK_DIR = Path("/tmp/bge_embed")   # outside /kaggle/working: big files must not become notebook output
if TEST_ROWS:
    ROW_LIMIT, ROOT = TEST_ROWS, f"_test/{TEST_ID}/"
    CHUNK_ROWS = {"question": max(1, TEST_ROWS // 2)}
    MAX_SEQ_LENGTH = FULL_SEQ_LENGTH = AGREEMENT_MAX_TOKENS = 2048
    AGREEMENT_ROWS = 12
    TPU_TOKENS_PER_BATCH, TPU_ATTN_BLOCK, PART_COMMIT_MINUTES = 4096, 64, 0
    WAIT_FOR_OTHERS_HOURS = {"gpu": 0.2, "tpu": 0.2, "cpu": 0.2}
    LEASE_MINUTES, HEARTBEAT_MINUTES = 4, 1
    JOBS = [(v, c, 2) for v, c, _ in JOBS]
    if TEST_ENGINE == "jax":  # eight virtual CPU devices, so the TPU sharding code runs as on a v5e-8
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
M = MODEL["name"]
WORK_DIR.mkdir(parents=True, exist_ok=True)

# %%
# Hardware, Hugging Face access, session name
import datetime
import importlib.util
import json
import random
import re
import secrets
import shutil
import subprocess
import sys

import huggingface_hub
from packaging.version import Version

if Version(huggingface_hub.__version__) < Version("0.24"):  # old images: atomic commits need a newer client
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
    raise SystemExit("huggingface_hub was updated: run the notebook again (Run All).")
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, HfFileSystem, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def detect_hardware():
    if TEST_ROWS:
        return {"kind": "cpu", "engine": TEST_ENGINE, "name": f"cpu-{TEST_ENGINE or 'none'}"}
    if importlib.util.find_spec("torch"):
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            gpu = re.sub(r"(Tesla|NVIDIA|\s)", "", torch.cuda.get_device_name(0))
            return {"kind": "gpu", "engine": "torch", "name": f"gpu-{n}x{gpu}".lower(), "devices": n}
    tpu = os.environ.get("TPU_ACCELERATOR_TYPE") or os.environ.get("TPU_NAME")
    if tpu or os.path.exists("/dev/accel0") or os.path.exists("/dev/vfio/0"):
        return {"kind": "tpu", "engine": "jax", "name": f"tpu-{tpu or 'vm'}".lower()}
    return {"kind": "cpu", "engine": None, "name": "cpu"}


HW = detect_hardware()
TIME_BUDGET_HOURS = SESSION_HOURS[HW["kind"]] - 0.7
_label = re.sub(r"[^a-z0-9]+", "-", (WORKER_LABEL or "kaggle").lower()).strip("-")[:24] or "kaggle"
WORKER = re.sub(r"-+", "-", f"{_label}-{HW['name']}-{utc_now():%m%d%H%M}-{secrets.token_hex(2)}")  # never "__"
print(f"session {WORKER} | hardware {HW} | stops new work after {TIME_BUDGET_HOURS:.1f} h")
if HW["kind"] == "cpu" and not TEST_ROWS:
    print("No GPU/TPU: this session can only merge finished corpora. For embedding work choose "
          "Settings -> Accelerator -> GPU T4 x2 or TPU v5e-8.")

HF_TOKEN = MY_HF_TOKEN.strip() or None
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("No Hugging Face token: paste it into MY_HF_TOKEN in the first code cell.")
os.environ["HF_TOKEN"] = HF_TOKEN
api = HfApi(token=HF_TOKEN)
print("Hugging Face user:", api.whoami()["name"])


def retry(fn, what, attempts=6):
    for k in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if k == attempts - 1:
                raise
            print(f"  {what} failed ({type(exc).__name__}: {str(exc)[:160]}); retry in {30 * (k + 1)} s", flush=True)
            time.sleep(30 * (k + 1))


class Hub:
    """The target repo (paths relative to `root`): list, download, and commits, optionally atomic."""

    def __init__(self, root=""):
        self.root = root

    def head(self):
        return retry(lambda: api.repo_info(TARGET_REPO, repo_type="dataset").sha, "repo head")

    def list(self, prefix, revision=None):
        def run():
            try:
                return list(api.list_repo_tree(TARGET_REPO, path_in_repo=(self.root + prefix).rstrip("/"),
                                               recursive=True, repo_type="dataset", revision=revision))
            except EntryNotFoundError:
                return []

        n = len(self.root)
        return {f.path[n:]: f.size for f in retry(run, f"list {prefix}") if getattr(f, "size", None) is not None}

    def download(self, path, dest=None):
        return retry(lambda: hf_hub_download(TARGET_REPO, self.root + path, repo_type="dataset", token=HF_TOKEN,
                                             local_dir=str(dest or WORK_DIR / "dl")), f"download {path}")

    def read_json(self, path):
        return json.loads(Path(self.download(path)).read_text(encoding="utf-8"))

    def commit(self, ops, message, parent=None):
        """ops: ("add", path, local file or bytes) / ("delete", path). With `parent` the commit lands only if the repo
        is still at that revision (nobody committed meanwhile); returns False if it is not."""
        global LOG_SENT_AT
        urgent = any(w in message for w in ("started", "finished", "CRASHED", "stopped"))
        if any(op[0] == "add" and op[1].startswith("status/workers/") for op in ops) and (urgent or time.time() - LOG_SENT_AT > LOG_UPLOAD_MINUTES * 60):
            ops = list(ops) + [log_op()]   # progress updates also upload the newest part of the log
            LOG_SENT_AT = time.time()

        def run():
            real = [CommitOperationAdd(path_in_repo=self.root + op[1],
                                       path_or_fileobj=op[2] if isinstance(op[2], bytes) else str(op[2]))
                    if op[0] == "add" else CommitOperationDelete(path_in_repo=self.root + op[1]) for op in ops]
            try:
                api.create_commit(TARGET_REPO, operations=real, commit_message=message, repo_type="dataset",
                                  parent_commit=parent)
                return True
            except HfHubHTTPError as exc:
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if parent and code in (409, 412):
                    return False
                raise

        return retry(run, f"commit '{message}'")

    def delete_folder(self, path, message):
        retry(lambda: api.delete_folder(self.root + path, repo_id=TARGET_REPO, repo_type="dataset",
                                        commit_message=message), f"delete {path}")


hub = Hub(ROOT)   # where this session writes (a test folder in tests)
pub = Hub("")     # the real corpus tables (read only)
api.repo_info(TARGET_REPO, repo_type="dataset")
WORKER_STATUS = {"worker": WORKER, "hardware": HW["name"], "started_at": utc_now().isoformat(), "model": M,
                 "chunks": 0, "tasks": [], "chunk_minutes": {}, "tokens_per_second": None}


LOG_UPLOAD_MINUTES, LOG_SENT_AT = 30, 0.0


def log_op(max_bytes=200_000):
    """The newest part of this notebook's log, for logs/<notebook>.txt on Hugging Face."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        data = Path(LOG_FILE).read_bytes()[-max_bytes:]
    except Exception as exc:
        data = f"(log not readable: {exc!r})".encode()
    return ("add", f"logs/{WORKER}.txt", data)


def _crash_hook(kind, value, tb, _old=sys.excepthook):
    _old(kind, value, tb)   # prints the traceback (into the log too)
    try:
        WORKER_STATUS.update(finished_at=utc_now().isoformat(), crashed=f"{kind.__name__}: {value}"[:500])
        hub.commit([status_op()], f"{WORKER}: CRASHED ({kind.__name__})")
    except Exception:
        pass


sys.excepthook = _crash_hook


def status_op():
    WORKER_STATUS["last_seen"] = utc_now().isoformat()
    WORKER_STATUS["session_hours"] = round((time.time() - SESSION_T0) / 3600, 2)
    return ("add", f"status/workers/{WORKER}.json", json.dumps(WORKER_STATUS.copy(), indent=1).encode())


hub.commit([status_op()], f"{WORKER}: session started")
print("Write access confirmed:", TARGET_REPO + (f" (test folder {ROOT})" if ROOT else ""))
for spec in CORPORA.values():
    assert api.dataset_info(spec["hf"], revision=spec["revision"]).sha == spec["revision"]
for p in ("/tmp", "/kaggle/working"):
    if os.path.exists(p):
        print(f"disk free at {p}: {shutil.disk_usage(p).free / 1e9:.0f} GB")

# %%
# Names on Hugging Face, the corpus row tables, and what is still to do
import collections
import hashlib
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FS = HfFileSystem(token=HF_TOKEN)
TAG = {"question": ""}
EMB = f"embeddings/{M}"
BENCH = f"benchmark_embeddings/{M}"


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def job_id(view, corpus):
    return f"{view}/{corpus}"


def merged_name(view, corpus):
    return f"{EMB}/embedding_{corpus}{TAG[view]}_with_{M}.npy"


def manifest_name(view, corpus):
    return f"{EMB}/{corpus}{TAG[view]}_{M}_manifest.json"


def parts_dir(view, corpus):
    return f"{EMB}/{corpus}{TAG[view]}_parts"


def part_name(view, corpus, c):
    return f"{parts_dir(view, corpus)}/part_{c:05d}.npy"


# Row tables (shared by all models): row i = dataset row idx, sha1 of the cleaned question
ROWS, ROWS_DIGEST, CLEANING, N_ROWS = {}, {}, {}, {}
for corpus in CORPORA:
    ROWS[corpus] = pd.read_parquet(pub.download(f"corpus/{corpus}_rows.parquet"))
    CLEANING[corpus] = pub.read_json(f"corpus/{corpus}_cleaning.json")
    N_ROWS[corpus] = min(len(ROWS[corpus]), ROW_LIMIT or len(ROWS[corpus]))
    ROWS_DIGEST[corpus] = hashlib.sha256("\n".join(ROWS[corpus]["text_sha1"][:N_ROWS[corpus]]).encode()).hexdigest()
print({c: f"{n} rows" for c, n in N_ROWS.items()})


def n_chunks(view, corpus):
    return math.ceil(N_ROWS[corpus] / CHUNK_ROWS[view])


def bench_done(bench):
    key = f"{BENCH}/manifest.json"
    return key in bench and hub.read_json(key).get("max_seq_length") == FULL_SEQ_LENGTH


def job_shares(view, corpus):
    return next(n for v, c, n in JOBS if (v, c) == (view, corpus))


def share_chunks(view, corpus, k):
    """The fixed chunk range of share k (shares cut the job's chunks into equal consecutive pieces)."""
    n, shares = n_chunks(view, corpus), job_shares(view, corpus)
    return range(k * n // shares, (k + 1) * n // shares)


def task_kind(task):  # "benchmarks", "share" or "merge"
    last = task.rsplit("/", 1)[-1]
    return "share" if last.startswith("share_") else last


def task_job(task):  # (view, corpus, share number or None)
    view, corpus, last = task.split("/")
    return view, corpus, (int(last[6:]) if last.startswith("share_") else None)


def task_list(emb, bench_ok):
    """Everything still to do, as (priority group, task): benchmarks and merges first, then shares in JOBS order."""
    out = [] if bench_ok else [(0, "benchmarks")]
    for g, (view, corpus, shares) in enumerate(JOBS):
        if merged_name(view, corpus) in emb and manifest_name(view, corpus) in emb:
            continue
        open_shares = [k for k in range(shares)
                       if any(part_name(view, corpus, c) not in emb for c in share_chunks(view, corpus, k))]
        if not open_shares:
            out.append((0, f"{view}/{corpus}/merge"))
        out += [(1 + g, f"{view}/{corpus}/share_{k:03d}") for k in open_shares]
    return out


def claim_name(task, expires):
    return f"claims/{M}/{task}__{int(expires)}__{WORKER}.json"


def read_claims(revision=None):
    """{task: [(path, expires, worker)]} from the claim file names (no downloads)."""
    out, pre = collections.defaultdict(list), f"claims/{M}/"
    for p in hub.list(f"claims/{M}", revision):
        if p.startswith(pre) and p.endswith(".json") and p.count("__") >= 2:
            task, exp, worker = p[len(pre):-5].rsplit("__", 2)
            out[task].append((p, int(exp), worker))
    return out


# %%
# Corpus rows: the question statement (template-free, checked against the row table's sha1)
OPTION_LINE = re.compile(r"^\s*\(?[A-Ja-j]\s*[\)\.:]\s", re.MULTILINE)


def clean_text(text, heads, tails):
    """The question cleaning of the row tables: drop instruction-template first/last paragraphs."""
    ps = (text or "").strip().split("\n\n")
    while len(ps) > 1 and ps[0].strip() in heads:
        ps.pop(0)
    while len(ps) > 1 and ps[-1].strip() in tails:
        ps.pop()
    return "\n\n".join(ps).strip() or (text or "").strip()


class ParquetRows:
    """Rows [s, e) of a remote parquet file, streamed (only the needed row group and columns are read)."""

    def __init__(self, path):
        self.path, self.it = path, None
        self._open()

    def _open(self):
        self.pf = pq.ParquetFile(FS.open(self.path, "rb", block_size=16 << 20), pre_buffer=False,
                                 buffer_size=16 << 20)
        sizes = [self.pf.metadata.row_group(g).num_rows for g in range(self.pf.num_row_groups)]
        self.starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.it = None

    def read(self, s, e, cols):
        def run():
            try:
                return self._read(s, e, tuple(cols))
            except Exception:
                self._open()
                raise
        return retry(run, f"read rows {s}-{e}")

    def _read(self, s, e, cols):
        out = {c: [] for c in cols}
        while s < e:
            g = int(np.searchsorted(self.starts, s, side="right") - 1)
            if self.it is None or self.key != (g, cols) or self.pos > s:
                self.key, self.pos = (g, cols), int(self.starts[g])
                self.it = self.pf.iter_batches(batch_size=1000, row_groups=[g], columns=list(cols))
                self.buf = next(self.it)
            while self.pos + self.buf.num_rows <= s:
                self.pos += self.buf.num_rows
                self.buf = next(self.it)
            a, b = s - self.pos, min(self.buf.num_rows, e - self.pos)
            part = self.buf.slice(a, b - a)
            for c in cols:
                out[c] += part.column(c).to_pylist()
            s = self.pos + b
        return out


class JsonlRows:
    """Lines of the Nemotron jsonl files; downloaded once (2.6 GB) and indexed by byte offset. Tests stream."""

    def __init__(self, spec):
        self.spec, self.files, self.offsets, self.cache = spec, {}, {}, {}

    def _prepare(self, split):
        if split in self.offsets or split in self.cache:
            return
        file = self.spec["files"][split]
        if ROW_LIMIT:  # tests: the first rows only, streamed
            lines = []
            with FS.open(f"datasets/{self.spec['hf']}@{self.spec['revision']}/{file}", "rb", block_size=4 << 20) as fh:
                for line in fh:
                    lines.append(line)
                    if len(lines) >= ROW_LIMIT:
                        break
            self.cache[split] = lines
            return
        local = retry(lambda: hf_hub_download(self.spec["hf"], file, repo_type="dataset", revision=self.spec["revision"],
                                              local_dir=str(WORK_DIR / "src"), token=HF_TOKEN), f"download {file}")
        offs = [0]
        with open(local, "rb") as fh:
            for line in fh:
                offs.append(offs[-1] + len(line))
        self.files[split], self.offsets[split] = local, np.asarray(offs, np.int64)
        print(f"   {file}: {len(offs) - 1} lines indexed", flush=True)

    def line(self, split, i):
        self._prepare(split)
        if split in self.cache:
            return self.cache[split][i]
        with open(self.files[split], "rb") as fh:
            fh.seek(int(self.offsets[split][i]))
            return fh.read(int(self.offsets[split][i + 1] - self.offsets[split][i]))


class CorpusSource:
    def __init__(self, corpus):
        self.corpus, self.spec = corpus, CORPORA[corpus]
        self.heads = CLEANING[corpus]["removed_first_paragraphs"]
        self.tails = CLEANING[corpus]["removed_last_paragraphs"]
        if self.spec["format"] == "parquet":
            self.pq = ParquetRows(f"datasets/{self.spec['hf']}@{self.spec['revision']}/{self.spec['file']}")
        else:
            self.jl = JsonlRows(self.spec)

    def questions(self, s, e):
        """The cleaned question statements of rows s..e-1 (each must match the row table's sha1)."""
        table = ROWS[self.corpus]
        if self.spec["format"] == "parquet":
            raw = self.pq.read(s, e, ["input"])["input"]
        else:
            raw = []
            for i in range(s, e):
                split, k = table["split"].iat[i], int(table["split_idx"].iat[i])
                row = json.loads(self.jl.line(split, k))
                if row.get("uuid") != table["uuid"].iat[i]:
                    raise RuntimeError(f"{self.corpus} row {i}: uuid differs from the row table")
                msgs = row["messages"]
                msgs = json.loads(msgs) if isinstance(msgs, str) else msgs
                raw.append(next(m["content"] for m in msgs if m["role"] == "user"))
        out = []
        for i, q in zip(range(s, e), raw):
            q = clean_text(q, self.heads, self.tails)
            if sha1(q) != table["text_sha1"].iat[i]:
                raise RuntimeError(f"{self.corpus} row {i}: question differs from corpus/{self.corpus}_rows.parquet")
            out.append(q)
        return out


SOURCES = {}


def source(corpus):
    if corpus not in SOURCES:
        SOURCES[corpus] = CorpusSource(corpus)
    return SOURCES[corpus]


def view_texts(view, corpus, s, e, tok=None):
    """Texts of rows s..e-1 (the question statement: the only view of this notebook)."""
    assert view == "question", view
    return source(corpus).questions(s, e)


# %%
# Benchmark texts: the question statements of MMLU-Pro test and GPQA extended (with main/diamond flags)
LETTERS = "ABCDEFGHIJKLMNOP"


def benchmark_texts():
    from datasets import load_dataset
    texts, rows, sources = {}, {}, {}
    mm = load_dataset(MMLU_PRO["hf"], split=MMLU_PRO["split"], revision=MMLU_PRO["revision"])
    if ROW_LIMIT:
        mm = mm.select(range(min(len(mm), 30)))
    meta = [{"question_id": int(i), "category": c, "src": s, "answer": a}
            for i, c, s, a in zip(mm["question_id"], mm["category"], mm["src"], mm["answer"])]
    texts["mmlu_pro_question"] = [q.strip() for q in mm["question"]]
    rows["mmlu_pro_question"] = meta
    src = {"source": f"{MMLU_PRO['hf']}@{MMLU_PRO['revision']} ({MMLU_PRO['split']})", "publish_texts": True}
    sources["mmlu_pro_question"] = {**src, "text": "question only (no options, no instruction)"}
    gp = {k: pd.read_csv(hf_hub_download(GPQA["hf"], f, repo_type="dataset", revision=GPQA["revision"], token=HF_TOKEN))
          for k, f in GPQA["files"].items()}
    ids = {k: set(d["Record ID"]) for k, d in gp.items()}
    ext = gp["extended"].head(30) if ROW_LIMIT else gp["extended"]
    stem, meta = [], []
    for _, r in ext.iterrows():
        perm = np.random.default_rng(int(sha1(str(r["Record ID"]))[:8], 16)).permutation(4)
        stem.append(str(r["Question"]).strip())
        meta.append({"record_id": r["Record ID"], "in_main": r["Record ID"] in ids["main"],
                     "in_diamond": r["Record ID"] in ids["diamond"], "domain": r["High-level domain"],
                     "subdomain": r["Subdomain"], "option_order": [int(i) for i in perm],
                     "answer": LETTERS[int(np.where(perm == 0)[0][0])]})
    texts["gpqa_question"] = stem
    rows["gpqa_question"] = meta
    src = {"source": f"{GPQA['hf']}@{GPQA['revision']} gpqa_extended.csv (main/diamond flags per row)",
           "publish_texts": False}
    sources["gpqa_question"] = {**src, "text": "Question only (no options, no instruction); option_order/answer "
                                               "as in the earlier models' rows files"}
    return texts, rows, sources

# %%
# GPU engine (PyTorch): the model card recipe (CLS token, L2-normalised); one float16 copy per T4, one thread each
import gc
import queue
import threading

MODEL_FILES = ["config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "sentencepiece.bpe.model"]   # bge-m3 has no safetensors on its main branch


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"  # CLS pooling reads the first token; padding goes at the end
    return tok


def full_token_lengths(tok, texts):
    """Token counts without any cut (special tokens included)."""
    return [len(x) for x in tok(list(texts), truncation=False, verbose=False)["input_ids"]]


def token_lengths(tok, texts, max_len):
    return [min(n, max_len) for n in full_token_lengths(tok, texts)]


class TorchEngine:
    kind = "torch"

    def __init__(self):
        import torch
        import transformers
        self.torch, self.transformers = torch, transformers
        self.model = self.tok = None
        self.tokens_done = 0
        self.busy = {}
        self.big = threading.RLock()  # a single row that only fits alone runs with nothing else on its GPU

    def load(self):
        torch, transformers = self.torch, self.transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModel
        t0 = time.time()
        path = retry(lambda: snapshot_download(MODEL["hf"], revision=MODEL["revision"], token=HF_TOKEN,
                                               allow_patterns=MODEL_FILES), "model download")
        print(f"{M}: model files in {time.time() - t0:.0f}s")
        tok, cfg = load_tokenizer(path), AutoConfig.from_pretrained(path)
        assert cfg.model_type == "xlm-roberta", cfg.model_type
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 1:  # one whole copy per GPU, one worker thread each
            devices, dtype = [f"cuda:{i}" for i in range(n_gpu)], torch.float16
        elif TEST_ROWS:
            devices, dtype = ["cpu"], torch.float32
        else:
            raise RuntimeError("This notebook needs a GPU: Settings -> Accelerator -> GPU T4 x2 (or TPU v5e-8).")
        # the weights are read here (pytorch_model.bin), not by from_pretrained: newer transformers may drop .bin
        state = torch.load(Path(path, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        state = {(k[len("roberta."):] if k.startswith("roberta.") else k): v for k, v in state.items()}
        self.replicas = []
        for dev in devices:
            model = AutoModel.from_config(cfg, attn_implementation="sdpa", add_pooling_layer=False)
            missing, unexpected = model.load_state_dict(state, strict=False)
            unexpected = [k for k in unexpected if not k.startswith("pooler.") and not k.endswith("position_ids")]
            if missing or unexpected:
                raise RuntimeError(f"weights do not fit the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
            self.replicas.append((model.to(device=dev, dtype=dtype).eval(), torch.device(dev)))
        del state
        gc.collect()
        self.workers = len(self.replicas)
        self.model, self.in_dev = self.replicas[0]
        self.tok, self.dim = tok, cfg.hidden_size
        self.detail = {"engine": "torch", "compute_dtype": str(dtype).replace("torch.", ""), "devices": max(n_gpu, 1),
                       "copies": len(self.replicas), "torch": torch.__version__,
                       "transformers": transformers.__version__}
        for i in range(n_gpu):
            free, total = torch.cuda.mem_get_info(i)
            print(f"   cuda:{i}: {(total - free) / 2**30:.1f} GiB used, {free / 2**30:.1f} GiB free")
        if not TEST_ROWS:  # free the disk (the GPUs hold the weights)
            cache = Path(path).parents[1]
            if cache.name.startswith("models--"):
                shutil.rmtree(cache, ignore_errors=True)

    def _forward(self, enc, r=0):
        import torch.nn.functional as F
        model, dev = self.replicas[r]
        t0 = time.time()
        try:
            with self.torch.inference_mode():
                h = model(**enc.to(dev)).last_hidden_state[:, 0]   # the CLS token
                return F.normalize(h.float(), p=2, dim=1).cpu().numpy()  # .cpu() waits for the GPU
        finally:
            self.busy[r] = self.busy.get(r, 0.0) + time.time() - t0

    def busy_report(self, seconds):
        """Share of the last `seconds` each GPU copy spent computing, e.g. "GPU busy 96% / 94%" (then resets)."""
        if not getattr(self, "replicas", None) or seconds <= 0:
            return ""
        parts = [f"{100 * min(1.0, self.busy.get(r, 0.0) / seconds):.0f}%" for r in range(len(self.replicas))]
        self.busy = {}
        return " | GPU busy " + " / ".join(parts)

    def _forward_safe(self, enc, r=0):
        torch = self.torch
        try:
            return self._forward(enc, r)
        except torch.cuda.OutOfMemoryError:
            pass  # split outside the except block, so the failed batch's tensors are freed first
        n = enc["input_ids"].shape[0]
        gc.collect()
        torch.cuda.empty_cache()
        if n == 1:
            with self.big:
                gc.collect()
                torch.cuda.empty_cache()
                return self._forward(enc, r)  # raises if one row alone does not fit
        h = n // 2
        BE = self.transformers.BatchEncoding
        return np.concatenate([self._forward_safe(BE({k: v[:h] for k, v in enc.items()}), r),
                               self._forward_safe(BE({k: v[h:] for k, v in enc.items()}), r)])

    def encode(self, texts, max_len=None, workers=None):
        """float32 [len(texts), dim] in input order: length-sorted token-budget batches shared by worker threads
        (one per GPU copy). Threads start at once and take batches while the rest is still being tokenized."""
        max_len = max_len or MAX_SEQ_LENGTH
        lengths = token_lengths(self.tok, texts, max_len)
        order = np.argsort(-np.asarray(lengths), kind="stable")
        out, errors, done = np.zeros((len(texts), self.dim), np.float32), [], object()
        n_threads = workers or self.workers
        jobs = queue.Queue(maxsize=8 * n_threads)

        def run(r):
            try:
                while True:
                    item = jobs.get()
                    if item is done:
                        return
                    idx, enc = item
                    out[idx] = self._forward_safe(enc, r)
            except BaseException as exc:
                errors.append(exc)
                while jobs.get() is not done:  # keep draining so the producer never blocks
                    pass

        threads = [threading.Thread(target=run, args=(t % len(self.replicas),), daemon=True) for t in range(n_threads)]
        for t in threads:
            t.start()

        def put(idx):
            enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                           return_tensors="pt")
            jobs.put((idx, enc))

        cur, cur_max = [], 0
        for i in order:  # longest first
            new_max = max(cur_max, lengths[i])
            if cur and (new_max * (len(cur) + 1) > GPU_TOKENS_PER_BATCH or len(cur) >= GPU_MAX_BATCH):
                put(cur)
                cur, new_max = [], lengths[i]
            cur.append(int(i))
            cur_max = new_max
        if cur:
            put(cur)
        for _ in threads:
            jobs.put(done)
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        self.tokens_done += int(sum(lengths))
        return out

# %%
# TPU engine (JAX): XLM-RoBERTa written out (the same layers as transformers' XLMRobertaModel), on the 8 TPU chips


class JaxEngine:
    kind = "jax"
    MODES = ("bf16", "high", "f32")   # matmul precision: bfloat16 / 3-pass bfloat16 / full float32

    def __init__(self):
        for pkg, pip_name in (("jax", "jax[tpu]" if HW["kind"] == "tpu" else "jax"), ("transformers", "transformers")):
            if not importlib.util.find_spec(pkg):
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
        if not importlib.util.find_spec("torch"):  # only to read pytorch_model.bin (CPU build)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url",
                            "https://download.pytorch.org/whl/cpu"], check=True)
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        self.jax, self.jnp, self.P, self.NS = jax, jnp, P, NamedSharding
        devices = jax.devices()
        if HW["kind"] == "tpu" and jax.default_backend() != "tpu":
            raise RuntimeError(f"TPU expected, JAX sees {jax.default_backend()}")
        data = TPU_MESH[0] if len(devices) % TPU_MESH[0] == 0 else 1
        self.mesh = Mesh(np.array(devices).reshape(data, len(devices) // data), ("data", "model"))
        self.n_data = data
        print(f"JAX {jax.__version__} on {len(devices)} {devices[0].platform} devices, mesh {dict(self.mesh.shape)}")
        self.params = self.tok = None
        self.tokens_done = 0
        self.tokens_per_batch = TPU_TOKENS_PER_BATCH
        self.matmul = "high" if TPU_MATMUL == "auto" else TPU_MATMUL
        assert self.matmul in self.MODES, self.matmul
        self._fns = {}

    def load(self):
        import torch
        jax, P = self.jax, self.P
        from huggingface_hub import snapshot_download
        t0 = time.time()
        path = retry(lambda: snapshot_download(MODEL["hf"], revision=MODEL["revision"], token=HF_TOKEN,
                                               allow_patterns=MODEL_FILES), "model download")
        print(f"{M}: model files in {time.time() - t0:.0f}s")
        cfg = json.loads(Path(path, "config.json").read_text())
        assert cfg["model_type"] == "xlm-roberta" and cfg.get("position_embedding_type", "absolute") == "absolute" \
            and cfg["hidden_act"] == "gelu", "unsupported XLM-RoBERTa variant"
        self.cfg = {"D": cfg["hidden_size"], "L": cfg["num_hidden_layers"], "H": cfg["num_attention_heads"],
                    "eps": cfg["layer_norm_eps"], "pad": cfg["pad_token_id"]}
        state = torch.load(Path(path, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        nl = self.cfg["L"]
        layer_keys = {"attention.self.query.weight": "q", "attention.self.query.bias": "q_b",
                      "attention.self.key.weight": "k", "attention.self.key.bias": "k_b",
                      "attention.self.value.weight": "v", "attention.self.value.bias": "v_b",
                      "attention.output.dense.weight": "o", "attention.output.dense.bias": "o_b",
                      "attention.output.LayerNorm.weight": "ln1_w", "attention.output.LayerNorm.bias": "ln1_b",
                      "intermediate.dense.weight": "up", "intermediate.dense.bias": "up_b",
                      "output.dense.weight": "down", "output.dense.bias": "down_b",
                      "output.LayerNorm.weight": "ln2_w", "output.LayerNorm.bias": "ln2_b"}
        top_keys = {"embeddings.word_embeddings.weight": "word", "embeddings.position_embeddings.weight": "pos",
                    "embeddings.token_type_embeddings.weight": "type", "embeddings.LayerNorm.weight": "emb_ln_w",
                    "embeddings.LayerNorm.bias": "emb_ln_b"}
        layers, top = {}, {}
        for key, tensor in state.items():
            key = key[len("roberta."):] if key.startswith("roberta.") else key
            arr = tensor.float().numpy()
            m = re.match(r"encoder\.layer\.(\d+)\.(.+)$", key)
            if m and m.group(2) in layer_keys:
                k = layer_keys[m.group(2)]
                if k not in layers:
                    layers[k] = np.empty((nl,) + arr.shape, np.float32)
                layers[k][int(m.group(1))] = arr
            elif key in top_keys:
                top[top_keys[key]] = arr
        del state
        assert set(layers) == set(layer_keys.values()), sorted(layers)
        assert set(top) == set(top_keys.values()), sorted(top)
        col, row = P(None, "model", None), P(None, None, "model")  # [layer, out, in]: split out / split in
        specs = {"q": col, "k": col, "v": col, "up": col, "o": row, "down": row,
                 "q_b": P(None, "model"), "k_b": P(None, "model"), "v_b": P(None, "model"), "up_b": P(None, "model")}
        put = lambda a, spec: jax.device_put(a, self.NS(self.mesh, spec))
        self.params = {"layers": {k: put(v, specs.get(k, P())) for k, v in layers.items()},
                       **{k: put(v, P()) for k, v in top.items()}}
        del layers, top
        gc.collect()
        self.dim, self.tok, self._fns = self.cfg["D"], load_tokenizer(path), {}
        if not TEST_ROWS:
            cache = Path(path).parents[1]
            if cache.name.startswith("models--"):
                shutil.rmtree(cache, ignore_errors=True)
        print(f"{M}: weights on the devices in {time.time() - t0:.0f}s")

    @property
    def detail(self):
        return {"engine": "jax", "matmul": self.matmul, "mesh": dict(self.mesh.shape), "jax": self.jax.__version__,
                "devices": f"{len(self.jax.devices())}x{self.jax.devices()[0].device_kind}"}

    def _build(self, matmul):
        jax, jnp = self.jax, self.jnp
        P, NS, mesh = self.P, self.NS, self.mesh
        c = self.cfg
        H, D, eps, pad = c["H"], c["D"], c["eps"], c["pad"]
        hd = D // H
        f32, bf16 = jnp.float32, jnp.bfloat16
        PREC = {"bf16": jax.lax.Precision.DEFAULT, "high": jax.lax.Precision.HIGH,
                "f32": jax.lax.Precision.HIGHEST}[matmul]

        def mm(x, w, b):  # x [..., in] · w [out, in] (torch Linear layout) + b, float32 result
            nd = (((x.ndim - 1,), (1,)), ((), ()))
            if matmul == "bf16":
                out = jax.lax.dot_general(x.astype(bf16), w.astype(bf16), nd, preferred_element_type=f32)
            else:
                out = jax.lax.dot_general(x, w, nd, precision=PREC, preferred_element_type=f32)
            return out + b

        def norm(x, w, b):  # LayerNorm
            mu = jnp.mean(x, axis=-1, keepdims=True)
            var = jnp.mean(jnp.square(x - mu), axis=-1, keepdims=True)
            return (x - mu) * jax.lax.rsqrt(var + eps) * w + b

        def keep(x):
            return jax.lax.with_sharding_constraint(x, NS(mesh, P("data", *([None] * (x.ndim - 1)))))

        def attend(q, k, v, mask):
            """Bidirectional attention over right-padded rows (padding keys masked); queries in blocks of
            TPU_ATTN_BLOCK, so the score matrix of an 8k-token text never exists at once."""
            B, L = q.shape[:2]
            keep_k = (mask > 0)[:, None, None, :]

            def block(qb):
                s = jnp.einsum("bqhd,bkhd->bhqk", qb, k, precision=PREC) * (hd ** -0.5)
                s = jnp.where(keep_k, s, -1e30)
                return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, axis=-1), v, precision=PREC)

            blk = TPU_ATTN_BLOCK
            if L <= blk:
                return block(q)
            nb = L // blk
            qs = q.reshape(B, nb, blk, H, hd).transpose(1, 0, 2, 3, 4)
            out = jax.lax.map(block, qs)
            return out.transpose(1, 0, 2, 3, 4).reshape(B, L, H, hd)

        def layer(x, w, mask):
            B, L, _ = x.shape
            q = mm(x, w["q"], w["q_b"]).reshape(B, L, H, hd)
            k = mm(x, w["k"], w["k_b"]).reshape(B, L, H, hd)
            v = mm(x, w["v"], w["v_b"]).reshape(B, L, H, hd)
            x = norm(x + mm(attend(q, k, v, mask).reshape(B, L, D), w["o"], w["o_b"]), w["ln1_w"], w["ln1_b"])
            h = jax.nn.gelu(mm(x, w["up"], w["up_b"]), approximate=False)
            return keep(norm(x + mm(h, w["down"], w["down_b"]), w["ln2_w"], w["ln2_b"]))

        def embed(params, ids, mask):
            pos = jnp.cumsum(mask, axis=1) * mask + pad   # XLM-RoBERTa's position ids (padding -> pad id)
            x = params["word"][ids] + params["pos"][pos] + params["type"][0]
            x = keep(norm(x.astype(f32), params["emb_ln_w"], params["emb_ln_b"]))
            x, _ = jax.lax.scan(lambda x, w: (layer(x, w, mask), None), x, params["layers"])
            v = x[:, 0]  # the CLS token, L2-normalised
            return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

        return jax.jit(embed)

    def encode(self, texts, max_len=None, workers=None):
        while True:
            try:
                return self._encode(texts, max_len)
            except Exception as exc:  # out of device memory at this batch size: halve it (new programs compile)
                if "RESOURCE_EXHAUSTED" not in str(exc) or self.tokens_per_batch <= 2048:
                    raise
                self.tokens_per_batch //= 2
                print(f"   TPU out of memory: tokens per batch -> {self.tokens_per_batch}", flush=True)

    def _encode(self, texts, max_len):
        jax, P, NS = self.jax, self.P, self.NS
        max_len = max_len or MAX_SEQ_LENGTH
        ids = self.tok(list(texts), truncation=True, max_length=max_len)["input_ids"]
        lengths = np.array([len(x) for x in ids])
        order = np.argsort(-lengths, kind="stable")
        buckets = [b for b in TPU_SEQ_BUCKETS if b < max_len] + [max_len]
        if self.matmul not in self._fns:
            self._fns[self.matmul] = self._build(self.matmul)
        fn, pad = self._fns[self.matmul], self.tok.pad_token_id
        sh = NS(self.mesh, P("data", None))
        pending, i = [], 0
        while i < len(order):
            L = next(b for b in buckets if b >= lengths[order[i]])
            if L > TPU_ATTN_BLOCK and L % TPU_ATTN_BLOCK:
                L = -(-L // TPU_ATTN_BLOCK) * TPU_ATTN_BLOCK
            B = max(self.n_data, (self.tokens_per_batch // L) // self.n_data * self.n_data)
            rest = len(order) - i
            if rest < B:  # a short call (checks, one-by-one rows, a chunk's tail): a power-of-two batch
                B = max(self.n_data, 1 << max(0, rest - 1).bit_length())
            idx = order[i:i + B]
            i += len(idx)
            arr = np.full((B, L), pad, np.int32)
            mask = np.zeros((B, L), np.int32)
            for r, j in enumerate(idx):  # right padding
                arr[r, :lengths[j]] = ids[j]
                mask[r, :lengths[j]] = 1
            pending.append((idx, fn(self.params, jax.device_put(arr, sh), jax.device_put(mask, sh))))
        out = np.zeros((len(texts), self.dim), np.float32)
        for idx, res in pending:
            out[idx] = np.asarray(res)[: len(idx)]
        self.tokens_done += int(lengths.sum())
        return out


def cos_rows(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return (a * b).sum(1)


ENGINE = {"torch": TorchEngine, "jax": JaxEngine, None: lambda: None}[HW["engine"]]()
if ENGINE:
    ENGINE.load()

# %%
# Checks before this session's vectors are kept


class CheckFailed(RuntimeError):
    pass


def part_engine(view, corpus, c, emb):
    """Which engine made an uploaded part ("torch" for old parts without a sidecar: GPU T4 x2)."""
    side = part_name(view, corpus, c).replace(".npy", ".json")
    return hub.read_json(side).get("engine", "torch") if side in emb else "torch"


def agreement_refs(emb):
    """Up to two uploaded parts per job to compare with (GPU-made first)."""
    refs = []
    for view, corpus, _ in JOBS:
        made = [c for c in range(n_chunks(view, corpus)) if part_name(view, corpus, c) in emb]
        random.Random(0).shuffle(made)
        made = sorted(made[:12], key=lambda c: part_engine(view, corpus, c, emb) != "torch")[:2]
        refs += [(view, corpus, c) for c in made]
    return refs


def agreement_check(emb):
    refs = agreement_refs(emb)
    if not refs:
        return None
    stored, texts, lens_all = [], [], []
    for view, corpus, c in refs:
        a = np.load(hub.download(part_name(view, corpus, c)))
        s = c * CHUNK_ROWS[view]
        e = s + len(a)
        t = view_texts(view, corpus, s, e)
        lens = np.array(token_lengths(ENGINE.tok, t, MAX_SEQ_LENGTH))
        ok = np.where(lens <= AGREEMENT_MAX_TOKENS)[0]
        ok = ok if len(ok) else np.argsort(lens)[:4]
        pick = np.sort(np.random.default_rng(c).choice(ok, size=min(max(1, AGREEMENT_ROWS // len(refs)), len(ok)),
                                                       replace=False))
        stored.append(a[pick].astype(np.float32))
        texts += [t[int(r)] for r in pick]
        lens_all += [int(lens[int(r)]) for r in pick]
    stored = np.concatenate(stored)
    max_len = MAX_SEQ_LENGTH
    result = {"reference_parts": [f"{v}/{c}/{k}" for v, c, k in refs], "rows": len(texts), "max_tokens": max(lens_all)}

    def run():
        cos = cos_rows(ENGINE.encode(texts, max_len=max_len), stored)
        return float(cos.min()), float(cos.mean())

    if isinstance(ENGINE, JaxEngine) and TPU_MATMUL == "auto":  # the fastest that agrees
        for mode in JaxEngine.MODES:
            ENGINE.matmul = mode
            result[f"min_cos_{mode}"], _ = run()
            if result[f"min_cos_{mode}"] >= AGREEMENT_MIN_COS:
                break
        result["matmul"] = ENGINE.matmul
    result["min_cos"], result["mean_cos"] = run()
    return result


def verify():
    """Card example, agreement with uploaded chunks, batch/padding invariance. Raises CheckFailed."""
    t0, out = time.time(), {}
    e = ENGINE.encode(MODEL["card_texts"])
    scores = e[:2] @ e[2:].T
    out["card_example_scores"] = scores.round(4).tolist()
    out["card_example_max_abs_diff"] = float(np.abs(scores - np.array(MODEL["card_scores"])).max())
    if out["card_example_max_abs_diff"] >= 0.01:
        raise CheckFailed(f"card example differs: {out}")
    emb = hub.list(EMB)
    agreement = agreement_check(emb)
    if agreement:
        out["agreement"] = agreement
        if agreement["min_cos"] < AGREEMENT_MIN_COS:
            raise CheckFailed(f"this session disagrees with uploaded chunks: {agreement}")
    view, corpus, _ = JOBS[0]
    sample = view_texts(view, corpus, 0, min(8, N_ROWS[corpus]))
    sample = [t for t in sample if len(ENGINE.tok(t)["input_ids"]) <= AGREEMENT_MAX_TOKENS][:6] or ["a", "b c"]
    together = ENGINE.encode(sample, max_len=FULL_SEQ_LENGTH)
    alone = np.concatenate([ENGINE.encode([t], max_len=FULL_SEQ_LENGTH, workers=1) for t in sample])
    out["padding_invariance_cosine_min"] = float(cos_rows(together, alone).min())
    if out["padding_invariance_cosine_min"] <= 0.995:
        raise CheckFailed(f"batched vectors differ from one-by-one vectors: {out}")
    out["seconds"] = round(time.time() - t0, 1)
    print(f"{M}: checks passed", json.dumps(out))
    return out


CHECKS = None
if ENGINE:
    try:
        CHECKS = verify()
    except CheckFailed as exc:
        print(f"CHECKS FAILED - this session will not embed anything: {exc}")
        WORKER_STATUS["checks_failed"] = str(exc)[:500]
        ENGINE = None

# %%
# Tasks: benchmarks, chunks (uploaded in groups every few minutes), merge
from concurrent.futures import ThreadPoolExecutor

from numpy.lib.format import open_memmap

SDT = np.dtype(STORE_DTYPE)
UPLOADS = ThreadPoolExecutor(1)
PENDING, READY = [], []          # upload futures; finished chunks not yet handed to the uploader
CHUNK_SECONDS = collections.defaultdict(list)
LAST_FLUSH = [time.time()]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def chunk_hours(view):
    if CHUNK_SECONDS[view]:
        return 1.2 * max(CHUNK_SECONDS[view][-3:]) / 3600
    return {"question": {"gpu": 0.4, "tpu": 0.2}}[view].get(HW["kind"], 0.3)


def hours_left():
    return TIME_BUDGET_HOURS - (time.time() - SESSION_T0) / 3600


def can_do(task):
    kind = task_kind(task)
    if kind == "merge":
        return hours_left() >= 1.5
    if not ENGINE:
        return False
    if kind == "benchmarks":
        return hours_left() >= 1.5
    return hours_left() >= chunk_hours(task_job(task)[0])


def claim_body():
    return json.dumps({"worker": WORKER, "hardware": HW["name"], "at": utc_now().isoformat()}).encode()


class Lease:
    """This notebook's hold on one task: a claim file whose name carries its expiry, renewed every HEARTBEAT_MINUTES
    by a background thread. If the notebook dies, the renewals stop and the task is free LEASE_MINUTES later."""

    def __init__(self, task, path):
        self.task, self.path, self.lost = task, path, False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()

    def _beat(self):
        while not self._stop.wait(HEARTBEAT_MINUTES * 60):
            try:
                self.renew()
            except Exception as exc:
                print(f"  renewing {self.task} failed ({type(exc).__name__}); trying again later", flush=True)

    def renew(self):
        now = time.time()
        claims = read_claims().get(self.task, [])
        if any(w != WORKER and exp > now for _, exp, w in claims):
            self.lost = True  # renewals failed for too long and another notebook took the share over
            return
        new = claim_name(self.task, now + LEASE_MINUTES * 60)
        ops = [("add", new, claim_body())] + [("delete", p) for p, _, w in claims if w == WORKER and p != new]
        hub.commit(ops + [status_op()], f"{WORKER}: still working on {self.task}")
        self.path = new

    def release(self):
        self._stop.set()
        self._thread.join(timeout=300)
        try:
            ops = [("delete", p) for p, _, w in read_claims().get(self.task, []) if w == WORKER]
            if ops:
                hub.commit(ops + [status_op()], f"{WORKER}: leaves {self.task}")
        except Exception as exc:
            print("  could not release", self.task, repr(exc)[:160])


def claim_task():
    """Atomically take one free task: the most urgent job first, a random free share of it (notebooks starting in the
    same second spread out, and the commit lands only if nobody else committed in between). Returns a Lease,
    [] when everything left is held by other notebooks, None when nothing is left."""
    for attempt in range(20):
        head = hub.head()
        emb, bench = hub.list(EMB, head), hub.list(BENCH, head)
        claims, now = read_claims(head), time.time()
        held = {t for t, cs in claims.items() if any(exp > now for _, exp, _ in cs)}
        todo = task_list(emb, bench_done(bench))
        free = [(g, t) for g, t in todo if t not in held and can_do(t)]
        if not free:
            return [] if any(t in held for _, t in todo) else None
        group = min(g for g, _ in free)
        task = random.choice([t for g, t in free if g == group])
        path = claim_name(task, now + LEASE_MINUTES * 60)
        ops = [("add", path, claim_body())] + [("delete", p) for p, exp, _ in claims.get(task, []) if exp <= now]
        if hub.commit(ops, f"{WORKER}: takes {task}", parent=head):
            print(f"took {task}", flush=True)
            return Lease(task, path)
        time.sleep(random.uniform(2, 8) * (1 + attempt / 4))  # another notebook committed first: look again
    raise RuntimeError("could not take a task in 20 tries (the repo changes too fast)")


def commit_parts(batch):
    ops = []
    for view, corpus, c, path, side in batch:
        ops += [("add", part_name(view, corpus, c), path),
                ("add", part_name(view, corpus, c).replace(".npy", ".json"), json.dumps(side).encode())]
    hub.commit(ops + [status_op()],
               f"{M}: {len(batch)} part(s) {', '.join(f'{b[1]}{TAG[b[0]]} {b[2]}' for b in batch)} ({HW['name']})")
    for b in batch:
        b[3].unlink()


def check_uploads():
    for f in PENDING:
        if f.done() and f.exception():
            raise f.exception()


def flush(force=False):
    check_uploads()
    if READY and (force or time.time() - LAST_FLUSH[0] >= PART_COMMIT_MINUTES * 60):
        PENDING.append(UPLOADS.submit(commit_parts, list(READY)))
        READY.clear()
        LAST_FLUSH[0] = time.time()


def wait_uploads():
    flush(force=True)
    for f in PENDING:
        f.result()
    PENDING.clear()


def parts_meta(view, corpus):
    return {"model": M, "model_id": MODEL["hf"], "model_revision": MODEL["revision"], "kind": "cls",
            "view": view, "text": "question statement only (cleaned, as in corpus/<C>_rows.parquet)",
            "max_seq_length": MAX_SEQ_LENGTH, "store_dtype": STORE_DTYPE, "dim": ENGINE.dim,
            "chunk_rows": CHUNK_ROWS[view], "corpus": corpus, "rows": N_ROWS[corpus],
            "rows_digest": ROWS_DIGEST[corpus], "recipe_version": RECIPE_VERSION}


PARTS_META_KEYS = ("model_revision", "max_seq_length", "store_dtype", "dim", "chunk_rows", "rows", "rows_digest",
                   "recipe_version")
_META_OK = set()


def ensure_parts_meta(view, corpus):
    if (view, corpus) in _META_OK:
        return
    path = f"{parts_dir(view, corpus)}/parts_meta.json"
    want = parts_meta(view, corpus)
    if path in hub.list(parts_dir(view, corpus)):
        old = hub.read_json(path)
        diff = {k: (old.get(k), want[k]) for k in PARTS_META_KEYS if old.get(k) != want[k]}
        if diff:
            raise RuntimeError(f"Parts of {corpus} ({view}) were made with other settings: {diff}")
    else:
        hub.commit([("add", path, json.dumps(want, indent=1).encode())], f"{M} {corpus}{TAG[view]}: part settings")
    _META_OK.add((view, corpus))


def run_part(view, corpus, c):
    t0, tok0 = time.time(), ENGINE.tokens_done
    s, e = c * CHUNK_ROWS[view], min(N_ROWS[corpus], (c + 1) * CHUNK_ROWS[view])
    texts = view_texts(view, corpus, s, e)
    lens = full_token_lengths(ENGINE.tok, texts)
    t_read = time.time() - t0
    max_len = MAX_SEQ_LENGTH
    a = ENGINE.encode(texts, max_len=max_len)
    norms = np.linalg.norm(a, axis=1)
    if not (np.isfinite(a).all() and np.abs(norms - 1).max() < 1e-2):
        raise RuntimeError(f"{corpus}{TAG[view]} chunk {c}: NaN/inf or non-unit rows")
    spot = [int(np.argmin(lens)), e - s - 1]  # one short row, the last row: one by one
    fresh = np.concatenate([ENGINE.encode([texts[k]], max_len=max_len, workers=1) for k in spot])
    if cos_rows(fresh, a[spot]).min() < 0.995:
        raise RuntimeError(f"{corpus}{TAG[view]} chunk {c}: batched rows differ from a one-by-one re-encoding")
    sec = time.time() - t0
    CHUNK_SECONDS[view].append(sec)
    tps = (ENGINE.tokens_done - tok0) / max(sec - t_read, 1e-6)
    WORKER_STATUS["chunks"] += 1
    WORKER_STATUS["chunk_minutes"][view] = round(sec / 60, 1)
    WORKER_STATUS["tokens_per_second"] = round(tps)
    side = {"worker": WORKER, "hardware": HW["name"], **ENGINE.detail, "seconds": round(sec, 1),
            "tokens_per_second": round(tps), "rows": e - s, "created_at": utc_now().isoformat(),
            "agreement": (CHECKS or {}).get("agreement")}
    side.update(tokens=[int(x) for x in lens],  # whole question; rows over MAX_SEQ_LENGTH were cut there
                truncated=[int(i) for i in np.where(np.asarray(lens) > MAX_SEQ_LENGTH)[0]])
    path = WORK_DIR / f"{corpus}{TAG[view]}_part_{c:05d}.npy"
    np.save(path, a.astype(SDT))
    READY.append((view, corpus, c, path, side))
    busy = ENGINE.busy_report(sec) if hasattr(ENGINE, "busy_report") else ""
    print(f"{corpus}{TAG[view]} chunk {c} rows {s}-{e} | {tps:.0f} tok/s, {sec / 60:.1f} min "
          f"(reading {t_read:.0f}s){busy} | session {(time.time() - SESSION_T0) / 3600:.2f} h", flush=True)
    flush()


def run_benchmarks():
    if bench_done(hub.list(BENCH)):
        return
    t0 = time.time()
    texts_by_name, rows_by_name, sources = benchmark_texts()
    out_dir = WORK_DIR / "benchmarks"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    unique = sorted({t for texts in texts_by_name.values() for t in texts})
    vec = dict(zip(unique, ENGINE.encode(unique, max_len=FULL_SEQ_LENGTH)))
    lens = dict(zip(unique, full_token_lengths(ENGINE.tok, unique)))
    manifest = {"model": M, "model_id": MODEL["hf"], "model_revision": MODEL["revision"], "kind": "cls",
                "max_seq_length": FULL_SEQ_LENGTH, "dim": ENGINE.dim, "normalized": True,
                "recipe": "bge-m3 dense: CLS token of the last layer, L2-normalised; no instruction",
                "tokens_max": max(lens.values()), "truncated_texts": sum(n > FULL_SEQ_LENGTH for n in lens.values()),
                "compute": ENGINE.detail, "recipe_checks": CHECKS, "created_at": utc_now().isoformat(),
                "benchmarks": {}, "lookup": "sha1 of the exact embedded text (rows file: text_sha1)"}
    for name, texts in texts_by_name.items():
        arr = np.stack([vec[t] for t in texts]).astype(np.float32)
        assert np.isfinite(arr).all()
        np.save(out_dir / f"{name}.npy", arr)
        rows = [{**m, "text_sha1": sha1(t)} for m, t in zip(rows_by_name[name], texts)]
        (out_dir / f"{name}_rows.json").write_text(json.dumps(rows, ensure_ascii=False, default=str), encoding="utf-8")
        item = {"rows": len(texts), "file": f"{name}.npy", "rows_file": f"{name}_rows.json",
                "sha256": file_sha256(out_dir / f"{name}.npy"), **sources[name]}
        if sources[name]["publish_texts"]:  # GPQA's terms forbid publishing its questions
            (out_dir / f"{name}_texts.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
            item["texts_file"] = f"{name}_texts.json"
        manifest["benchmarks"][name] = item
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    ops = [("add", f"{BENCH}/{f.name}", f) for f in sorted(out_dir.iterdir())]
    hub.commit(ops + [status_op()], f"{M}: MMLU-Pro and GPQA embeddings")
    print(f"benchmarks: {len(unique)} distinct texts in {(time.time() - t0) / 60:.1f} min")


def run_merge(view, corpus):
    emb = hub.list(EMB)
    if merged_name(view, corpus) in emb and manifest_name(view, corpus) in emb:
        return
    t0 = time.time()
    meta = hub.read_json(f"{parts_dir(view, corpus)}/parts_meta.json")
    n, dim, rows_per = meta["rows"], meta["dim"], meta["chunk_rows"]
    chunks = math.ceil(n / rows_per)
    if any(part_name(view, corpus, c) not in emb for c in range(chunks)):
        return
    if shutil.disk_usage(WORK_DIR).free < n * dim * SDT.itemsize + 3e9:
        raise RuntimeError(f"not enough disk to merge {corpus}{TAG[view]}")
    out = WORK_DIR / Path(merged_name(view, corpus)).name
    mm = open_memmap(out, mode="w+", dtype=SDT, shape=(n, dim))
    bad = zero = 0
    norm_min, norm_max, made_by = np.inf, 0.0, collections.Counter()
    tokens = []

    def fetch(c):
        side = part_name(view, corpus, c).replace(".npy", ".json")
        return c, hub.download(part_name(view, corpus, c)), (hub.read_json(side) if side in emb else {})

    with ThreadPoolExecutor(4) as pool:
        for c, p, side in pool.map(fetch, range(chunks)):
            s, e = c * rows_per, min(n, (c + 1) * rows_per)
            a = np.load(p)
            if a.shape != (e - s, dim) or a.dtype != SDT:
                raise RuntimeError(f"part {c} has shape {a.shape} {a.dtype}")
            af = a.astype(np.float32)
            bad += int((~np.isfinite(af)).any(1).sum())
            nb = np.linalg.norm(af, axis=1)
            zero += int((nb < 1e-6).sum())
            norm_min, norm_max = min(norm_min, float(nb.min())), max(norm_max, float(nb.max()))
            mm[s:e] = a
            os.remove(p)
            made_by[side.get("hardware", "gpu-2xt4 (before claims)")] += 1
            tokens += side.get("tokens", [])
    extra, ops = {}, []
    if len(tokens) == n:
        tok_arr = np.asarray(tokens, np.int64)
        extra.update(tokens_total=int(tok_arr.sum()), tokens_max=int(tok_arr.max()),
                     truncated_rows=[int(i) for i in np.where(tok_arr > MAX_SEQ_LENGTH)[0]])
    extra["length_note"] = (f"every question embedded whole up to {MAX_SEQ_LENGTH} tokens (the model's limit); "
                            "truncated_rows lists the rows that were longer and cut there")
    mm.flush()
    del mm
    checks = {"nan_rows": bad, "zero_rows": zero, "norm_min": norm_min, "norm_max": norm_max}
    assert bad == 0 and zero == 0 and abs(norm_min - 1) < 1e-2 and abs(norm_max - 1) < 1e-2, checks
    if ENGINE:  # re-embed a few rows and compare with the merged file
        rows = np.sort(np.random.default_rng(0).choice(n, size=min(6, n), replace=False))
        fresh, stored = [], np.load(out, mmap_mode="r")
        for r in rows:
            t = view_texts(view, corpus, int(r), int(r) + 1)
            fresh.append(ENGINE.encode(t, max_len=MAX_SEQ_LENGTH, workers=1))
        checks["spot_check_cosine_min"] = float(cos_rows(np.concatenate(fresh), np.asarray(stored[rows], np.float32)).min())
        del stored
        assert checks["spot_check_cosine_min"] > 0.995, checks
    manifest = {**meta, "status": "complete", "finished_at": utc_now().isoformat(),
                "source_dataset": CORPORA[corpus]["hf"], "source_revision": CORPORA[corpus]["revision"],
                "for_benchmark": CORPORA[corpus]["benchmark"], "normalized": True, "dtype": STORE_DTYPE,
                "recipe": "bge-m3 dense: CLS token of the last layer, L2-normalised; no instruction on either side",
                "row_order": f"row i = row i of corpus/{corpus}_rows.parquet (idx = row in the source)",
                "question_cleaning": f"corpus/{corpus}_cleaning.json", "similarity": "dot product (unit vectors)",
                "checks": checks, "chunks_by_hardware": dict(made_by), **extra,
                "embedding_file": out.name, "embedding_bytes": out.stat().st_size, "embedding_sha256": file_sha256(out)}
    hub.commit([("add", merged_name(view, corpus), out),
                ("add", manifest_name(view, corpus), json.dumps(manifest, indent=1, default=str).encode())] + ops,
               f"{M}: {corpus}{TAG[view]} embeddings {n} x {dim}")
    assert hub.list(EMB).get(merged_name(view, corpus)) == out.stat().st_size, "uploaded size differs"
    hub.delete_folder(parts_dir(view, corpus), f"{M}: {corpus}{TAG[view]} parts merged")
    out.unlink()
    print(f"{corpus}{TAG[view]}: merged and uploaded in {(time.time() - t0) / 60:.1f} min", json.dumps(checks))


def run_share(view, corpus, k, lease):
    """Embed the chunks of share k that are not on the Hub yet. Returns "done", "lost" or "stop" (time is up)."""
    ensure_parts_meta(view, corpus)
    have = hub.list(parts_dir(view, corpus))
    todo = [c for c in share_chunks(view, corpus, k) if part_name(view, corpus, c) not in have]
    print(f"{corpus}{TAG[view]} share {k}: {len(todo)} chunk(s) to embed", flush=True)
    for c in todo:
        if lease.lost:
            print(f"   share {k} was taken over by another notebook (renewals failed); moving on", flush=True)
            return "lost"
        if hours_left() < chunk_hours(view) or (TEST_MAX_CHUNKS is not None and
                                                WORKER_STATUS["chunks"] >= TEST_MAX_CHUNKS):
            return "stop"
        run_part(view, corpus, c)
    return "done"


def run_task(lease):
    WORKER_STATUS["task"] = lease.task
    WORKER_STATUS["tasks"] = (WORKER_STATUS["tasks"] + [lease.task])[-20:]
    kind = task_kind(lease.task)
    if kind == "benchmarks":
        run_benchmarks()
        return "done"
    view, corpus, k = task_job(lease.task)
    if kind == "share":
        return run_share(view, corpus, k, lease)
    run_merge(view, corpus)
    return "done"

# %%
# Remote stop: the control notebook writes control/stop.json; every notebook started before its time leaves at once
STOP_FILE = "control/stop.json"


def stop_requested():
    try:
        if STOP_FILE not in hub.list("control"):
            return False
        return str(hub.read_json(STOP_FILE).get("stop_before", "")) > WORKER_STATUS["started_at"]
    except Exception:
        return False


def _stop_watch():
    while True:
        time.sleep(HEARTBEAT_MINUTES * 60)
        if not stop_requested():
            continue
        print("STOP requested by the control notebook: freeing this notebook's share and ending now.", flush=True)
        try:
            ops = [("delete", path) for claims in read_claims().values() for path, _, w in claims if w == WORKER]
            WORKER_STATUS.update(finished_at=utc_now().isoformat(), stopped_by_control=True)
            hub.commit(ops + [status_op()], f"{WORKER}: stopped by the control notebook")
        except Exception as exc:
            print("  could not free the share (it frees by itself after LEASE_MINUTES):", repr(exc)[:160], flush=True)
        os._exit(0)


threading.Thread(target=_stop_watch, daemon=True).start()

# %%
# Work: claim, do, upload, repeat until the time budget or the work runs out
waited = 0.0
try:
    while hours_left() > 0:
        wait_uploads()  # this notebook's chunks must be on the Hub before it looks for work (e.g. the merge)
        lease = claim_task()
        if lease is None:
            print("Nothing is left to do: everything is embedded and merged.")
            break
        if not lease:  # other notebooks hold all that is left; a crashed one's share frees after LEASE_MINUTES
            pause = min(600.0 if not TEST_ROWS else 60.0, hours_left() * 3600)
            if waited + pause > WAIT_FOR_OTHERS_HOURS[HW["kind"]] * 3600 or pause <= 0:
                print("Everything left is being done by other notebooks; stopping.")
                break
            print(f"Everything left is held by other notebooks; looking again in {pause / 60:.0f} min", flush=True)
            WORKER_STATUS["waiting"] = True
            time.sleep(pause)
            waited += pause
            continue
        WORKER_STATUS["waiting"] = False
        try:
            result = run_task(lease)
            wait_uploads()  # before the share is released, so nobody redoes uploaded chunks
        finally:
            lease.release()
        if result == "stop":
            break
finally:
    wait_uploads()
print(f"this notebook: {WORKER_STATUS['chunks']} chunks")

# %%
# Progress board: what is done, who is working, what is left


def progress_board():
    now, lines = time.time(), []
    emb, bench, claims = hub.list(EMB), hub.list(BENCH), read_claims()
    held = {t for t, cs in claims.items() if any(e > now for _, e, _ in cs)}
    lines.append(f"benchmarks (MMLU-Pro, GPQA questions): {'done' if bench_done(bench) else 'to do'}")
    for view, corpus, shares in JOBS:
        name = f"{corpus} [{view.replace('_', ' ')}]"
        if merged_name(view, corpus) in emb:
            lines.append(f"{name}: DONE (merged)")
            continue
        total = n_chunks(view, corpus)
        done = sum(part_name(view, corpus, c) in emb for c in range(total))
        full = [k for k in range(shares) if all(part_name(view, corpus, c) in emb for c in share_chunks(view, corpus, k))]
        busy = [k for k in range(shares) if f"{view}/{corpus}/share_{k:03d}" in held]
        lines.append(f"{name}: {done}/{total} chunks ({100 * done / total:.1f}%) | shares: {len(full)} done, "
                     f"{len(busy)} being worked on, {shares - len(full) - len(busy)} free")
    active = []
    for p in hub.list("status/workers"):
        st = hub.read_json(p)
        seen = datetime.datetime.fromisoformat(st.get("last_seen", st["started_at"]))
        if (utc_now() - seen).total_seconds() < 2 * LEASE_MINUTES * 60 and not st.get("finished_at") \
                and st.get("worker") != WORKER:
            active.append(st)
    lines.append(f"other notebooks working now: {len(active)}")
    for st in active:
        lines.append(f"   {st['worker']}: on {st.get('task')}, {st.get('chunks', 0)} chunks, "
                     f"{st.get('tokens_per_second')} tok/s")
    return "\n".join(lines)


WORKER_STATUS["finished_at"] = utc_now().isoformat()
hub.commit([status_op()], f"{WORKER}: session finished")
print(progress_board())
print("\nThis session is done. Run the notebook again (Save & Run All) to keep helping; it continues from Hugging Face.")
