"""Non-math retrieval corpora (Nemotron-Science-v1, OpenScienceReasoning-2) and their saved embeddings.

The embeddings live in the Hugging Face dataset ``mostafabehroozi/non-math_ds`` (made by kaggle_qwen_worker/):

```
embeddings/<model>/embedding_<corpus>_full_chain_with_<model>.npy   float16 [rows, dim] unit vectors
corpus/<corpus>_rows.parquet          row i -> source row (Nemotron: split + line + uuid) + sha1 of the clean question
corpus/<corpus>_cleaning.json         instruction paragraphs removed from the questions before hashing
benchmark_embeddings/<model>/<benchmark>[_question|_instructed].npy + _rows.json   GPQA / MMLU-Pro query vectors
```

Row i of an embedding file is row i of ``corpus/<corpus>_rows.parquet``. :class:`ScienceCorpus` reads the
text of any row from the source dataset (pinned revision) and checks the clean question against the stored
sha1, so a retrieved index always shows the text that was embedded.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

NONMATH_REPO = "mostafabehroozi/non-math_ds"

SCIENCE_CORPORA: Dict[str, Dict[str, Any]] = {
    "Nemotron-Science-v1": {
        "hf": "nvidia/Nemotron-Science-v1", "revision": "82e1af468197076b4f0f392c239274eac032adc7",
        "format": "messages_jsonl", "files": {"MCQ": "data/MCQ.jsonl", "RQA": "data/RQA.jsonl"},
        "rows": 226_334, "benchmark": "gpqa",
    },
    "OpenScienceReasoning-2": {
        "hf": "nvidia/OpenScienceReasoning-2", "revision": "174b02c9cdf231f220765b2a1d5ece4550921894",
        "format": "parquet", "file": "train/OpenScienceReasoning-2.parquet",
        "rows": 1_600_812, "benchmark": "mmlu_pro",
    },
}

# Saved query vectors: <benchmark>.npy = question + options; _question = question only;
# _instructed = Qwen3-Embedding's query format ("Instruct: ...\nQuery:" + question + options).
QUERY_VARIANTS = ("instructed", "plain", "question")


def sha1(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def _download(repo: str, path: str, local_dir: str, *, revision: Optional[str] = None,
              download_fn: Optional[Callable[..., str]] = None) -> str:
    if download_fn is None:
        from huggingface_hub import hf_hub_download as download_fn
    return download_fn(repo, path, repo_type="dataset", revision=revision, local_dir=local_dir)


def corpus_embedding_path(corpus: str, model: str, view: str = "full_chain") -> str:
    tag = "_full_chain" if view == "full_chain" else ""
    return f"embeddings/{model}/embedding_{corpus}{tag}_with_{model}.npy"


def load_corpus_embeddings(corpus: str, model: str, local_dir: str, *, view: str = "full_chain",
                           revision: Optional[str] = None, download_fn: Optional[Callable[..., str]] = None,
                           mmap: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The corpus embedding matrix (float16, memory-mapped) and its manifest; checked against the manifest."""
    if corpus not in SCIENCE_CORPORA:
        raise ValueError(f"Unknown corpus {corpus!r}; expected one of {list(SCIENCE_CORPORA)}.")
    path = _download(NONMATH_REPO, corpus_embedding_path(corpus, model, view), local_dir, revision=revision,
                     download_fn=download_fn)
    tag = "_full_chain" if view == "full_chain" else ""
    manifest_path = _download(NONMATH_REPO, f"embeddings/{model}/{corpus}{tag}_{model}_manifest.json", local_dir,
                              revision=revision, download_fn=download_fn)
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    matrix = np.load(path, mmap_mode="r" if mmap else None)
    if matrix.shape != (manifest["rows"], manifest["dim"]) or manifest.get("status") != "complete":
        raise ValueError(f"{path}: shape {matrix.shape}, manifest says {manifest['rows']} x {manifest['dim']} "
                         f"({manifest.get('status')}).")
    if manifest["rows"] != SCIENCE_CORPORA[corpus]["rows"]:
        raise ValueError(f"{corpus}: {manifest['rows']} embedded rows, expected {SCIENCE_CORPORA[corpus]['rows']}.")
    return matrix, manifest


def load_benchmark_vectors(benchmark: str, model: str, local_dir: str, *, variant: str = "instructed",
                           revision: Optional[str] = None,
                           download_fn: Optional[Callable[..., str]] = None) -> Tuple[np.ndarray, List[Dict], Dict]:
    """Saved query vectors of a whole benchmark (``gpqa`` = all 546 extended questions, or ``mmlu_pro``).

    Returns (float32 [rows, dim], rows file entries in the same order, manifest entry). Each entry has the
    question's id (GPQA ``record_id``, MMLU-Pro ``question_id``) and ``text_sha1`` of the embedded text.
    """
    if variant not in QUERY_VARIANTS:
        raise ValueError(f"variant must be one of {QUERY_VARIANTS}, got {variant!r}.")
    name = benchmark if variant == "plain" else f"{benchmark}_{variant}"
    manifest_path = _download(NONMATH_REPO, f"benchmark_embeddings/{model}/manifest.json", local_dir,
                              revision=revision, download_fn=download_fn)
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    entry = manifest["benchmarks"].get(name)
    if entry is None:
        raise ValueError(f"No saved vectors {name!r} for {model}; available: {sorted(manifest['benchmarks'])}.")
    vectors = np.load(_download(NONMATH_REPO, f"benchmark_embeddings/{model}/{entry['file']}", local_dir,
                                revision=revision, download_fn=download_fn)).astype(np.float32)
    with open(_download(NONMATH_REPO, f"benchmark_embeddings/{model}/{entry['rows_file']}", local_dir,
                        revision=revision, download_fn=download_fn), encoding="utf-8") as handle:
        rows = json.load(handle)
    if len(rows) != len(vectors) or len(vectors) != entry["rows"]:
        raise ValueError(f"{name}: {len(vectors)} vectors, {len(rows)} rows, manifest {entry['rows']}.")
    return vectors, rows, {**entry, "name": name, "model": manifest.get("model"), "dim": manifest.get("dim"),
                           "query_instruction": manifest.get("query_instruction")}


QUERY_INSTRUCTION = ("Given a multiple-choice science question, retrieve questions that test the same knowledge "
                     "or reasoning")


def embedded_query_text(question_with_options: str, stem: str, variant: str) -> str:
    """The exact text a saved query vector was made from (for the sha1 check)."""
    if variant == "question":
        return stem.strip()
    if variant == "instructed":
        return f"Instruct: {QUERY_INSTRUCTION}\nQuery:{question_with_options}"
    return question_with_options


def clean_text(text: str, heads: Iterable[str], tails: Iterable[str]) -> str:
    """The corpus question cleaning: drop instruction-template first/last paragraphs (the row tables' rule)."""
    heads, tails = set(heads), set(tails)
    paragraphs = (text or "").strip().split("\n\n")
    while len(paragraphs) > 1 and paragraphs[0].strip() in heads:
        paragraphs.pop(0)
    while len(paragraphs) > 1 and paragraphs[-1].strip() in tails:
        paragraphs.pop()
    return "\n\n".join(paragraphs).strip() or (text or "").strip()


def split_think(output: str) -> Tuple[str, str]:
    """``'<think>reasoning</think> answer'`` -> (reasoning, answer)."""
    output = output or ""
    if "</think>" in output:
        reasoning, answer = output.split("</think>", 1)
    else:  # a generation that stopped inside its reasoning
        reasoning, answer = output, ""
    return reasoning.replace("<think>", "", 1).strip(), answer.strip()


def exemplar_solution(reasoning: str, answer: str, max_chars: Optional[int] = None) -> str:
    """The worked solution shown in a one-shot prompt: the reasoning, a blank line, the final answer.

    With ``max_chars`` a longer solution keeps the start and end of its reasoning and the whole answer, with
    ``[...]`` in the middle (the corpus has reasoning traces of up to ~30k tokens).
    """
    reasoning, answer = (reasoning or "").strip(), (answer or "").strip()
    text = f"{reasoning}\n\n{answer}".strip()
    if max_chars is None or len(text) <= max_chars:
        return text
    if len(answer) > max_chars // 2:  # a very long final answer keeps its start and end too
        half = max_chars // 4
        answer = f"{answer[:half].rstrip()}\n[...]\n{answer[-half:].lstrip()}"
    keep = max(0, max_chars - len(answer) - 20)
    head = reasoning[: keep // 2].rstrip()
    tail = reasoning[len(reasoning) - (keep - keep // 2):].lstrip() if keep else ""
    return f"{head}\n[...]\n{tail}\n\n{answer}".strip()


class ScienceCorpus:
    """Rows of a science corpus as (clean question, reasoning, final answer), in embedding-row order.

    Nemotron-Science-v1: its two jsonl files (~2.6 GB) are downloaded once into ``local_dir`` and indexed by
    byte offset. OpenScienceReasoning-2 (one 15.7 GB parquet file, 9 row groups of ~200k rows, no page index) is
    never downloaded: it is read from Hugging Face over the network, only its ``input`` and ``output`` columns,
    and only up to the last wanted row of each row group; just the wanted rows are kept, in memory and in
    ``local_dir/fetched_rows.jsonl`` (reused by later runs). :meth:`prefetch` gets many rows in one pass, so the
    pipeline fetches the targets' neighbours once instead of streaming a row group per question.
    Every returned question is checked against the sha1 in ``corpus/<corpus>_rows.parquet``.
    """

    def __init__(self, corpus: str, local_dir: str, *, download_fn: Optional[Callable[..., str]] = None,
                 rows_revision: Optional[str] = None, remote_open: Optional[Callable[[str], Any]] = None):
        import pandas as pd

        if corpus not in SCIENCE_CORPORA:
            raise ValueError(f"Unknown corpus {corpus!r}; expected one of {list(SCIENCE_CORPORA)}.")
        self.corpus, self.spec, self.local_dir = corpus, SCIENCE_CORPORA[corpus], local_dir
        self._download_fn = download_fn
        self.table = pd.read_parquet(_download(NONMATH_REPO, f"corpus/{corpus}_rows.parquet", local_dir,
                                               revision=rows_revision, download_fn=download_fn))
        if len(self.table) != self.spec["rows"]:
            raise ValueError(f"{corpus}: {len(self.table)} rows in the row table, expected {self.spec['rows']}.")
        with open(_download(NONMATH_REPO, f"corpus/{corpus}_cleaning.json", local_dir, revision=rows_revision,
                            download_fn=download_fn), encoding="utf-8") as handle:
            cleaning = json.load(handle)
        self.heads = list(cleaning.get("removed_first_paragraphs", {}))
        self.tails = list(cleaning.get("removed_last_paragraphs", {}))
        self._files: Dict[str, str] = {}
        self._offsets: Dict[str, np.ndarray] = {}
        self._parquet = None
        self._remote_open = remote_open
        self._lock = threading.RLock()  # one reader at a time (pipeline threads share the corpus)
        self._cache: "OrderedDict[int, Dict[str, str]]" = OrderedDict()
        self.cache_rows = 4096
        # Rows fetched from a parquet source are kept for good (memory + a jsonl file in local_dir).
        self._kept: Dict[int, Dict[str, str]] = {}
        self._kept_path = os.path.join(local_dir, "fetched_rows.jsonl")
        if self.spec["format"] == "parquet" and os.path.exists(self._kept_path):
            with open(self._kept_path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                    except ValueError:  # a line cut by a crash
                        continue
                    index = int(item["row"])
                    if 0 <= index < len(self.table) and sha1(item["question"]) == self.table["text_sha1"].iat[index]:
                        self._kept[index] = {k: item[k] for k in ("question", "reasoning", "answer")}

    def __len__(self) -> int:
        return len(self.table)

    # --- source access -------------------------------------------------------------------------------------
    def _source_file(self, path: str) -> str:
        if path not in self._files:
            self._files[path] = _download(self.spec["hf"], path, os.path.join(self.local_dir, "source"),
                                          revision=self.spec["revision"], download_fn=self._download_fn)
        return self._files[path]

    def _jsonl_line(self, split: str, line: int) -> bytes:
        path = self._source_file(self.spec["files"][split])
        if split not in self._offsets:
            offsets = [0]
            with open(path, "rb") as handle:
                for raw in handle:
                    offsets.append(offsets[-1] + len(raw))
            self._offsets[split] = np.asarray(offsets, dtype=np.int64)
        offsets = self._offsets[split]
        with open(path, "rb") as handle:
            handle.seek(int(offsets[line]))
            return handle.read(int(offsets[line + 1] - offsets[line]))

    def _raw_rows(self, indices: List[int]) -> Dict[int, Tuple[str, str, str]]:
        out: Dict[int, Tuple[str, str, str]] = {}
        if self.spec["format"] == "parquet":
            if self._parquet is None:
                self._open_parquet()
            by_group: Dict[int, List[int]] = {}
            for index in indices:
                by_group.setdefault(int(np.searchsorted(self._starts, index, side="right") - 1), []).append(index)
            for group, members in sorted(by_group.items()):
                start, wanted = int(self._starts[group]), set(members)
                last, position = max(members), int(self._starts[group])
                # read sequentially from the start of the row group and stop after its last wanted row
                for batch in self._parquet.iter_batches(batch_size=1000, row_groups=[group],
                                                        columns=["input", "output"]):
                    end = position + batch.num_rows
                    hits = [i for i in range(position, end) if i in wanted]
                    if hits:
                        inputs, outputs = batch.column("input"), batch.column("output")
                        for index in hits:
                            out[index] = (inputs[index - position].as_py(),
                                          *split_think(outputs[index - position].as_py()))
                    position = end
                    if position > last:
                        break
                missing = wanted - set(out)
                if missing:
                    raise RuntimeError(f"{self.corpus}: rows {sorted(missing)[:5]} not found in row group {group} "
                                       f"(starting at {start}).")
            return out
        for index in indices:
            split, line = self.table["split"].iat[index], int(self.table["split_idx"].iat[index])
            record = json.loads(self._jsonl_line(split, line))
            if record.get("uuid") != self.table["uuid"].iat[index]:
                raise RuntimeError(f"{self.corpus} row {index}: uuid differs from the row table.")
            messages = record["messages"]
            messages = json.loads(messages) if isinstance(messages, str) else messages
            user = next(m["content"] for m in messages if m["role"] == "user")
            bot = next((m for m in messages if m["role"] == "assistant"), {})
            out[index] = (user, (bot.get("reasoning_content") or "").strip(), (bot.get("content") or "").strip())
        return out

    def _open_parquet(self) -> None:
        """The source parquet file: read over the network from Hugging Face (only the byte ranges of the columns
        and row groups that are read), or, when a ``download_fn`` was given (tests), from its local copy."""
        import pyarrow.parquet as pq

        path = f"datasets/{self.spec['hf']}@{self.spec['revision']}/{self.spec['file']}"
        if self._remote_open is not None:
            handle: Any = self._remote_open(path)
        elif self._download_fn is not None:
            handle = self._source_file(self.spec["file"])
        else:
            from huggingface_hub import HfFileSystem

            handle = HfFileSystem().open(path, "rb", block_size=16 << 20)
        self._parquet = pq.ParquetFile(handle, pre_buffer=False, buffer_size=16 << 20)
        sizes = [self._parquet.metadata.row_group(g).num_rows for g in range(self._parquet.num_row_groups)]
        self._starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        if int(self._starts[-1]) != len(self.table):
            raise ValueError(f"{self.spec['file']}: {int(self._starts[-1])} rows, the row table has {len(self.table)}.")

    def _keep(self, rows: Mapping[int, Dict[str, str]]) -> None:
        if self.spec["format"] != "parquet" or not rows:
            return
        os.makedirs(os.path.dirname(self._kept_path) or ".", exist_ok=True)
        with open(self._kept_path, "a", encoding="utf-8") as handle:
            for index, row in rows.items():
                if index not in self._kept:
                    handle.write(json.dumps({"row": int(index), **row}, ensure_ascii=False) + "\n")
                    self._kept[index] = row

    def prefetch(self, indices: Iterable[int], log: Callable[[str], None] = print) -> int:
        """Fetch many rows in one pass (one sequential read per row group) and keep them; returns how many
        rows were fetched now (rows already kept are skipped)."""
        wanted = sorted({int(i) for i in indices} - set(self._kept) - set(self._cache))
        if not wanted:
            return 0
        started = time.time()
        if self.spec["format"] == "parquet":
            if self._parquet is None:
                self._open_parquet()
            groups = {int(np.searchsorted(self._starts, i, side="right") - 1) for i in wanted}
            log(f"{self.corpus}: fetching {len(wanted):,} rows from {len(groups)} of "
                f"{len(self._starts) - 1} row groups (network read, only the 'input' and 'output' columns)")
        self.rows(wanted)
        log(f"{self.corpus}: {len(wanted):,} rows fetched in {time.time() - started:.0f} s")
        return len(wanted)

    # --- public --------------------------------------------------------------------------------------------
    def rows(self, indices: Iterable[int]) -> Dict[int, Dict[str, str]]:
        """``{row: {"question", "reasoning", "answer"}}``; the question is the cleaned, embedded one."""
        wanted = sorted({int(i) for i in indices})
        for index in wanted:
            if not 0 <= index < len(self.table):
                raise IndexError(f"{self.corpus} has no row {index}.")
        with self._lock:
            out: Dict[int, Dict[str, str]] = {i: self._kept[i] for i in wanted if i in self._kept}
            out.update({i: self._cache[i] for i in wanted if i in self._cache and i not in out})
            todo = [i for i in wanted if i not in out]
            fresh: Dict[int, Dict[str, str]] = {}
            for index, (question, reasoning, answer) in (self._raw_rows(todo) if todo else {}).items():
                question = clean_text(question, self.heads, self.tails)
                if sha1(question) != self.table["text_sha1"].iat[index]:
                    raise RuntimeError(f"{self.corpus} row {index}: the question differs from the embedded one "
                                       f"(corpus/{self.corpus}_rows.parquet).")
                out[index] = fresh[index] = {"question": question, "reasoning": reasoning, "answer": answer}
            self._keep(fresh)  # parquet rows are expensive to read again: kept for good
            for index in wanted:
                if index in self._kept:
                    continue
                self._cache[index] = out[index]
                self._cache.move_to_end(index)
            while len(self._cache) > self.cache_rows:
                self._cache.popitem(last=False)
        return out

    def row(self, index: int) -> Dict[str, str]:
        return self.rows([index])[int(index)]


class CorpusColumn(Sequence):
    """One column of a :class:`ScienceCorpus` as a list (``exemplar_data["questions"]`` / ``["solutions"]``).

    Rows are read when indexed (a few per question), never all at once; iterating over it would read the
    whole corpus, which the pipeline does not do.
    """

    def __init__(self, corpus: "ScienceCorpus", field: str, max_chars: Optional[int] = None):
        if field not in ("question", "solution"):
            raise ValueError("field must be 'question' or 'solution'.")
        self.corpus, self.field, self.max_chars = corpus, field, max_chars

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        row = self.corpus.row(index)
        if self.field == "question":
            return row["question"]
        return exemplar_solution(row["reasoning"], row["answer"], self.max_chars)


def _question_index_class():
    from src.corpus_filter import ExemplarIndex

    class Sha1QuestionIndex(ExemplarIndex):
        """``question text -> [rows]`` looked up by the sha1 of the text (the row table's ``text_sha1``).

        The pipeline asks it whether a target question is itself a corpus row (self-match exclusion); the
        science corpora's texts are not held in memory, their sha1s are.
        """

        def __init__(self, by_sha1=None, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.by_sha1 = by_sha1 or {}

        def get(self, key, default=None):
            return self.by_sha1.get(sha1(key), default) if isinstance(key, str) else default

        def __contains__(self, key):
            return isinstance(key, str) and sha1(key) in self.by_sha1

        def __getitem__(self, key):
            found = self.get(key)
            if found is None:
                raise KeyError(key)
            return found

        def __len__(self):
            return len(self.by_sha1)

        def __bool__(self):
            return True

        def __reduce__(self):
            return (_rebuild_question_index, (self.by_sha1,),
                    {"corpus_filter": self.corpus_filter, "duplicate_guard": self.duplicate_guard})

    return Sha1QuestionIndex


def _rebuild_question_index(by_sha1):
    return _question_index_class()(by_sha1)


def build_science_exemplar_data(config: Mapping[str, Any], local_dir: Optional[str] = None, *,
                                download_fn: Optional[Callable[..., str]] = None,
                                log: Callable[[str], None] = print) -> Dict[str, Any]:
    """``exemplar_data`` for the pipeline (run_experiments / Layer 1) with a science corpus.

    ``CONFIG["EXEMPLAR_CORPUS"]`` = "Nemotron-Science-v1" or "OpenScienceReasoning-2" and
    ``CONFIG["EXEMPLAR_EMBEDDING_MODEL"]`` = "Qwen3-Embedding-0.6B". The same keys as
    src/corpus_filter.build_exemplar_data: ``questions`` / ``solutions`` read rows on demand (a solution is the
    worked reasoning + final answer, cut to ``SCIENCE_EXEMPLAR_MAX_CHARS``), ``embeddings`` is the memory-mapped
    file, ``question_to_index`` finds a target that is itself a corpus row, and there is no corpus filter.
    """
    from src.corpus_filter import corpus_preset, corpus_signature, ensure_exemplar_embeddings

    preset = corpus_preset(config)
    name = config.get("EXEMPLAR_CORPUS")
    if not preset.get("science") or name not in SCIENCE_CORPORA:
        raise ValueError(f"EXEMPLAR_CORPUS={name!r} is not a science corpus ({sorted(SCIENCE_CORPORA)}).")
    local_dir = local_dir or config.get("LOCAL_EXEMPLAR_CORPUS_PATH") or os.path.join(".", name)
    embeddings = np.load(ensure_exemplar_embeddings(config), mmap_mode="r")
    corpus = ScienceCorpus(name, local_dir, download_fn=download_fn)
    if len(embeddings) != len(corpus):
        raise ValueError(f"{name}: {len(embeddings)} embedding rows but {len(corpus)} corpus rows.")
    by_sha1: Dict[str, List[int]] = {}
    for row, key in enumerate(corpus.table["text_sha1"].tolist()):
        by_sha1.setdefault(key, []).append(row)
    log(f"{name}: {len(corpus):,} rows ({embeddings.shape[1]}-dim embeddings), texts read on demand "
        "(call prefetch_science_neighbours once the targets are known)")
    return {
        "questions": CorpusColumn(corpus, "question"),
        "solutions": CorpusColumn(corpus, "solution", config.get("SCIENCE_EXEMPLAR_MAX_CHARS", 12000)),
        "embeddings": embeddings,
        "question_to_index": _question_index_class()(by_sha1),
        "corpus_filter": None,
        "corpus_signature": corpus_signature(config),
        "science_corpus": corpus,
    }


def prefetch_science_neighbours(exemplar_data: Mapping[str, Any], embedding_model: Any,
                                target_questions: Sequence[str], config: Mapping[str, Any], *,
                                log: Callable[[str], None] = print) -> int:
    """Fetch, in one pass, the corpus rows the run can retrieve: the ``SCIENCE_PREFETCH_TOP_K`` (default 64)
    nearest rows of every target question, embedded exactly as retrieval embeds it (``embedding_model.encode``
    on the target text). Retrieval asks for far fewer, so its rows are all here; any other row still works,
    read on demand. Does nothing for a non-science corpus. Returns the number of rows fetched now."""
    corpus = exemplar_data.get("science_corpus") if exemplar_data else None
    if corpus is None or not target_questions:
        return 0
    k = int(config.get("SCIENCE_PREFETCH_TOP_K", 64))
    texts = [str(q) for q in target_questions]
    queries = np.asarray(embedding_model.encode(texts, batch_size=32, show_progress_bar=False,
                                                convert_to_numpy=True), dtype=np.float32)
    queries = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    index, _ = top_k_neighbours(queries, exemplar_data["embeddings"], k=k)
    wanted = {int(i) for i in index.ravel() if i >= 0}
    log(f"{corpus.corpus}: {len(wanted):,} distinct neighbour rows (top {k}) of {len(texts)} target questions")
    return corpus.prefetch(wanted, log=log)


def top_k_neighbours(queries: np.ndarray, matrix: np.ndarray, k: int = 1,
                     block_rows: int = 50_000, query_chunk: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Exact top-k by dot product (unit vectors: cosine) of every query against a (memory-mapped) matrix.

    Returns (indices [n, k], scores [n, k]), best first. The matrix is read in blocks, so a 3 GB float16 file
    needs ~1 GB of RAM at a time.
    """
    queries = np.asarray(queries, dtype=np.float32)
    n = len(queries)
    if n > query_chunk:  # bounded RAM: scores are [query_chunk, block_rows] at a time
        parts = [top_k_neighbours(queries[s: s + query_chunk], matrix, k, block_rows, query_chunk)
                 for s in range(0, n, query_chunk)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    best_scores = np.full((n, k), -np.inf, dtype=np.float32)
    best_index = np.full((n, k), -1, dtype=np.int64)
    for start in range(0, len(matrix), block_rows):
        block = np.asarray(matrix[start: start + block_rows], dtype=np.float32)
        scores = queries @ block.T
        del block
        take = min(k, scores.shape[1])
        part = np.argpartition(scores, scores.shape[1] - take, axis=1)[:, -take:]
        part_scores = np.take_along_axis(scores, part, axis=1)
        del scores
        merged_scores = np.concatenate([best_scores, part_scores], axis=1)
        merged_index = np.concatenate([best_index, part + start], axis=1)
        order = np.argsort(-merged_scores, axis=1, kind="stable")[:, :k]
        best_scores = np.take_along_axis(merged_scores, order, axis=1)
        best_index = np.take_along_axis(merged_index, order, axis=1)
    return best_index, best_scores
