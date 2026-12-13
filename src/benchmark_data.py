"""Load and normalize external math benchmarks for the experiment pipeline."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


# Benchmarks in this set provide a dedicated gold final-answer column. Their
# ground truths must be compared directly with evaluator_v2, without trying to
# parse a chain-of-thought or a ``\\boxed{...}`` line.
EXACT_FINAL_ANSWER_BENCHMARKS = frozenset(
    {"math500", "math_500", "math-500", "aime25", "aime26", "aime22", "aime23", "aime24",
     "minerva_math", "olympiadbench"}
)


HUGGINGFACE_BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    "math500": {
        "path": "HuggingFaceH4/MATH-500",
        "split": "test",
        "question_field": "problem",
        "answer_field": "answer",
        "answer_format": "exact",
    },
    "gsm8k": {
        "path": "openai/gsm8k",
        "name": "main",
        "split": "test",
        "question_field": "question",
        "answer_field": "answer",
        "answer_format": "gsm8k",
    },
    "aime25": {
        "path": "MathArena/aime_2025",
        "split": "train",
        "question_field": "problem",
        "answer_field": "answer",
        "answer_format": "exact",
    },
    "aime26": {
        "path": "MathArena/aime_2026",
        "split": "train",
        "question_field": "problem",
        "answer_field": "answer",
        "answer_format": "exact",
    },
    "minerva_math": {
        # Minerva Math (Lewkowycz et al., 2022): 272 MIT OpenCourseWare problems (solid-state chemistry,
        # astronomy, differential equations, physics, ...), the copy used by the Qwen2.5-Math evaluation. The
        # answer is the \\boxed{} content of each worked solution (checked equal on all 272 rows against
        # knoveleng/Minerva-Math); many are rounded decimals in scientific notation such as 4.5e33.
        "path": "math-ai/minervamath",
        "split": "test",
        "revision": "ee46ddc498933b1977577953250ca5c66be64f96",
        "question_field": "question",
        "answer_field": "answer",
        "answer_format": "exact",
    },
    "olympiadbench": {
        # OlympiadBench (He et al., 2024), text-only version only: the open-ended English math competition
        # problems without images (OE_TO_maths_en_COMP, 674 questions, ids 1606-3102), not the multimodal,
        # Chinese, physics or theorem-proving parts. ``final_answer`` is a one-item list; 93 questions have
        # several answers ("69,84"), 9 a unit and one a numerical tolerance, which the ground truth spells out
        # (_format_olympiadbench_answer). The id is OlympiadBench's own question id.
        "path": "Hothan/OlympiadBench",
        "name": "OE_TO_maths_en_COMP",
        "split": "train",
        "revision": "91184b52131e7fc9455fef848035173aea8cc01a",
        "question_field": "question",
        "answer_field": "final_answer",
        "answer_format": "olympiadbench",
        "id_field": "id",
    },
}

# Training splits for Layer 1 (questions to retrieve for and run, like numina_hard).
# Kept apart from HUGGINGFACE_BENCHMARK_SPECS, which the fine-tuning notebooks use
# as their external *test* benchmarks. Revisions are pinned so a saved selection
# (TARGET_SELECTION_PATH) always names the same questions.
TRAINING_BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    "gsm8k_train": {
        "path": "openai/gsm8k",
        "name": "main",
        "split": "train",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "question_field": "question",
        "answer_field": "answer",
        "answer_format": "gsm8k",
    },
    "math_train": {
        # The 7,500 MATH training problems (Hendrycks et al.); the ground truth is the
        # worked solution ending in \\boxed{...}, like numina_hard's ground truths.
        "path": "DigitalLearningGmbH/MATH-lighteval",
        "split": "train",
        "revision": "0530c78699ea5e8eb5530600900e1f328b48acad",
        "question_field": "problem",
        "answer_field": "solution",
        "answer_format": "solution",
    },
    **{
        f"aime{year % 100}": {
            # AIME I and II of one year (30 problems) from the AIMO validation set,
            # picked by the year in each row's AoPS wiki url, in exam order.
            "path": "AI-MO/aimo-validation-aime",
            "split": "train",
            "revision": "13f9e12f613e720c2a2b2f345dd04b998a29494d",
            "question_field": "problem",
            "answer_field": "answer",
            "answer_format": "exact",
            "aime_year": year,
        }
        for year in (2022, 2023, 2024)
    },
}

# Non-math, multiple-choice science benchmarks. A question is its text plus lettered options, built exactly like
# the saved benchmark embeddings in mostafabehroozi/non-math_ds (src/multiple_choice.py); the ground truth is the
# correct letter, judged by rules instead of an LLM. Revisions are the ones the embeddings were made from.
GPQA_SOURCE = {
    "path": "Idavidrein/gpqa",  # gated: accept its terms on Hugging Face and be logged in (HF token)
    "revision": "83022cefff930aea54f654c0b282e74b9eeda5c6",
    "files": {"extended": "gpqa_extended.csv", "main": "gpqa_main.csv", "diamond": "gpqa_diamond.csv"},
}
MULTIPLE_CHOICE_BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    # gpqa = all 546 questions of gpqa_extended.csv (main = 448 of them, diamond = 198); options shuffled per
    # question with a fixed seed from its Record ID, so the correct answer is not always "A".
    **{
        name: {
            "path": GPQA_SOURCE["path"], "revision": GPQA_SOURCE["revision"], "split": "train",
            "file": GPQA_SOURCE["files"][subset], "gpqa_subset": subset,
            "answer_format": "multiple_choice", "loader": "gpqa",
        }
        for name, subset in (("gpqa", "extended"), ("gpqa_main", "main"), ("gpqa_diamond", "diamond"))
    },
    "mmlu_pro": {
        "path": "TIGER-Lab/MMLU-Pro", "split": "test", "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "question_field": "question", "answer_field": "answer",
        "answer_format": "multiple_choice", "loader": "mmlu_pro",
    },
}
MULTIPLE_CHOICE_BENCHMARKS = frozenset(MULTIPLE_CHOICE_BENCHMARK_SPECS)

# Every benchmark loaded from Hugging Face (test and training splits).
EXTERNAL_BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    **HUGGINGFACE_BENCHMARK_SPECS, **TRAINING_BENCHMARK_SPECS, **MULTIPLE_CHOICE_BENCHMARK_SPECS,
}

SUPPORTED_BENCHMARKS = ("numina_hard", *EXTERNAL_BENCHMARK_SPECS)


def normalize_benchmark_name(benchmark_name: Any) -> str:
    """Return the canonical configuration spelling used throughout the project."""
    return str(benchmark_name).strip().lower()


def uses_exact_final_answers(benchmark_name: Any) -> bool:
    """Whether the benchmark supplies gold final answers rather than solutions."""
    return normalize_benchmark_name(benchmark_name) in EXACT_FINAL_ANSWER_BENCHMARKS


def is_multiple_choice_benchmark(benchmark_name: Any) -> bool:
    """Whether the benchmark's questions carry lettered options and its ground truth is the correct letter."""
    return normalize_benchmark_name(benchmark_name) in MULTIPLE_CHOICE_BENCHMARKS


def selected_benchmark_names(config: Mapping[str, Any]) -> List[str]:
    """Resolve the configured target selection to canonical benchmark names.

    ``TARGET_BENCHMARKS`` is deliberately opt-in: an empty list preserves the
    established scalar ``TARGET_BENCHMARK`` behavior.  A non-empty list is
    validated as one ordered, duplicate-free benchmark selection.
    """
    combined = config.get("TARGET_BENCHMARKS", [])
    if combined is None:
        combined = []
    if combined:
        if not isinstance(combined, list):
            raise ValueError("TARGET_BENCHMARKS must be a list of benchmark names.")
        raw_names: Sequence[Any] = combined
    elif isinstance(combined, list):
        raw_names = [config.get("TARGET_BENCHMARK", "numina_hard")]
    else:
        raise ValueError("TARGET_BENCHMARKS must be a list when configured.")

    names: List[str] = []
    for raw_name in raw_names:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Benchmark names must be non-empty strings.")
        name = normalize_benchmark_name(raw_name)
        if name not in SUPPORTED_BENCHMARKS:
            raise ValueError(
                f"Unknown benchmark {raw_name!r}; expected one of: "
                f"{', '.join(SUPPORTED_BENCHMARKS)}."
            )
        if name in names:
            raise ValueError(f"TARGET_BENCHMARKS contains duplicate benchmark {name!r}.")
        names.append(name)
    return names


def benchmark_name_for_target_index(
    config: Mapping[str, Any], target_index: Optional[int] = None
) -> str:
    """Return the source benchmark for one combined-target position.

    The per-index list is internal pipeline metadata.  Its absence keeps old
    logs and scalar benchmark configurations fully backward compatible.
    """
    current_name = config.get("_TARGET_BENCHMARK_FOR_QUERY")
    if current_name is not None:
        return normalize_benchmark_name(current_name)
    indexed_names = config.get("TARGET_BENCHMARK_BY_INDEX")
    if target_index is not None and isinstance(indexed_names, Sequence) and not isinstance(indexed_names, str):
        if isinstance(target_index, bool) or not isinstance(target_index, int):
            raise ValueError("target_index must be an integer.")
        try:
            return normalize_benchmark_name(indexed_names[target_index])
        except IndexError as exc:
            raise IndexError(f"No benchmark metadata for target index {target_index}.") from exc
    return normalize_benchmark_name(config.get("TARGET_BENCHMARK", "numina_hard"))


def _sample_settings(config: Mapping[str, Any]) -> Tuple[Dict[str, Any], int]:
    """Validated ``BENCHMARK_SAMPLE`` ({benchmark: share or count}) and ``BENCHMARK_SAMPLE_SEED``."""
    samples = config.get("BENCHMARK_SAMPLE") or {}
    if not isinstance(samples, Mapping):
        raise ValueError("BENCHMARK_SAMPLE must be a dict {benchmark name: share (0-1], count, '15%', 'all', "
                         "or a JSON file / list of row ids}.")
    out: Dict[str, Any] = {}
    for raw_name, value in samples.items():
        name = normalize_benchmark_name(raw_name)
        if name not in SUPPORTED_BENCHMARKS:
            raise ValueError(f"BENCHMARK_SAMPLE names unknown benchmark {raw_name!r}; expected one of: "
                             f"{', '.join(SUPPORTED_BENCHMARKS)}.")
        out[name] = value
    seed = config.get("BENCHMARK_SAMPLE_SEED", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"BENCHMARK_SAMPLE_SEED must be an integer, got {seed!r}.")
    return out, seed


_HF_RESOLVE_URL = re.compile(r"^https://huggingface\.co/datasets/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$")
_ID_LIST_CACHE: Dict[str, List[int]] = {}


def is_id_list_sample(sample: Any) -> bool:
    """Whether a ``BENCHMARK_SAMPLE`` value names exact rows instead of a share or count.

    Such a value is a list of row ids, a path to a JSON file holding one, or a Hugging Face
    dataset ``.../resolve/<revision>/<file>.json`` URL of one (layer1_selection/ writes these files).
    """
    if isinstance(sample, (list, tuple)):
        return True
    if not isinstance(sample, str):
        return False
    text = sample.strip()
    return text.lower().endswith(".json") or text.startswith("https://")


def load_sample_ids(sample: Any, benchmark_name: str = "") -> List[int]:
    """The row ids an id-list ``BENCHMARK_SAMPLE`` value names, in its own order (checked: ints, no repeats)."""
    label = f"BENCHMARK_SAMPLE[{benchmark_name!r}]" if benchmark_name else "BENCHMARK_SAMPLE value"
    if isinstance(sample, (list, tuple)):
        raw: Any = list(sample)
    else:
        text = str(sample).strip()
        if text not in _ID_LIST_CACHE:
            match = _HF_RESOLVE_URL.match(text)
            if match:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(match.group(1), match.group(3), repo_type="dataset", revision=match.group(2))
            elif text.startswith("https://"):
                raise ValueError(f"{label}: only Hugging Face dataset '.../resolve/<revision>/<file>.json' URLs "
                                 f"can be read, got {text!r}.")
            else:
                path = text
            if not os.path.exists(path):
                raise FileNotFoundError(f"{label} points to a missing row-id file: {path}")
            with open(path, encoding="utf-8") as handle:
                _ID_LIST_CACHE[text] = json.load(handle)
        raw = _ID_LIST_CACHE[text]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label} must name a non-empty JSON list of row ids.")
    bad = [value for value in raw if isinstance(value, bool) or not isinstance(value, int) or value < 0]
    if bad:
        raise ValueError(f"{label}: row ids must be non-negative integers, got {bad[:5]}.")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{label}: the row-id list repeats ids.")
    return [int(value) for value in raw]


def sample_record(sample: Any) -> Any:
    """How a ``BENCHMARK_SAMPLE`` value is recorded in the target selection file.

    An id list is recorded by where it came from, its length and a hash of the ids, so the same
    file with other contents counts as other settings (and a changed list under one name is seen).
    """
    if not is_id_list_sample(sample):
        return sample
    ids = load_sample_ids(sample)
    return {"ids_from": "list" if isinstance(sample, (list, tuple)) else str(sample).strip(), "count": len(ids),
            "ids_sha1": hashlib.sha1(json.dumps(ids).encode("utf-8")).hexdigest()}


def benchmark_sample_size(sample: Any, total: int, benchmark_name: str = "") -> int:
    """How many of ``total`` questions a ``BENCHMARK_SAMPLE`` value selects.

    None, ``"all"``, ``1.0`` and ``"100%"`` select everything; a float in (0, 1) or a
    ``"15%"`` string is a share (rounded, at least one question); an int is a count
    (a count above ``total`` selects everything); an id list (:func:`is_id_list_sample`)
    selects exactly its rows.
    """
    label = f"BENCHMARK_SAMPLE[{benchmark_name!r}]" if benchmark_name else "BENCHMARK_SAMPLE value"
    if is_id_list_sample(sample):
        ids = load_sample_ids(sample, benchmark_name)
        outside = [i for i in ids if i >= total]
        if outside:
            raise ValueError(f"{label}: row ids {outside[:5]} are outside the benchmark's {total} rows.")
        return len(ids)
    if sample is None or (isinstance(sample, str) and sample.strip().lower() == "all"):
        return total
    if isinstance(sample, str):
        text = sample.strip()
        if not text.endswith("%"):
            raise ValueError(f"{label} must be a share, a count, 'all' or a percentage like '15%', got {sample!r}.")
        try:
            sample = float(text[:-1]) / 100.0
        except ValueError as exc:
            raise ValueError(f"{label} is not a percentage: {sample!r}.") from exc
    if isinstance(sample, bool) or not isinstance(sample, (int, float)):
        raise ValueError(f"{label} must be a share, a count, 'all' or a percentage, got {sample!r}.")
    if isinstance(sample, int):
        if sample <= 0:
            raise ValueError(f"{label} must be a positive count, got {sample}.")
        return min(sample, total)
    if not 0 < sample <= 1:
        raise ValueError(f"{label} must be a share in (0, 1], got {sample}.")
    return total if sample == 1 else max(1, min(total, int(round(sample * total))))


def select_positions(benchmark_name: str, total: int, sample: Any, seed: int) -> List[int]:
    """The positions of the selected questions; the same for the same inputs.

    Random picks come in dataset order; an id list's rows come in the list's own order.
    """
    size = benchmark_sample_size(sample, total, benchmark_name)
    if is_id_list_sample(sample):
        return load_sample_ids(sample, benchmark_name)
    if size >= total:
        return list(range(total))
    return sorted(random.Random(f"select:{benchmark_name}:{seed}").sample(range(total), size))


def duplicates_allowed_positions(benchmark_name: str, positions: Sequence[int], fraction: float,
                                 seed: int) -> List[int]:
    """The share of selected questions whose copies stay retrievable (DUPLICATE_GUARD_KEEP_FRACTION)."""
    count = int(round(fraction * len(positions)))
    if count <= 0:
        return []
    return sorted(random.Random(f"duplicates-allowed:{benchmark_name}:{seed}").sample(list(positions), count))


def _question_sha1(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def _selection_request(entry: Mapping[str, Any], seed: Any) -> Tuple[Any, ...]:
    return (entry.get("source"), entry.get("revision"), entry.get("total"), json.dumps(entry.get("sample")), seed,
            entry.get("max_questions"))


def save_target_selection(path: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """Write the selection to ``path`` (``{"current": ..., "history": [...]}``).

    A saved selection made with the same settings must name the same questions: a
    different list means the sampling changed under a running experiment, so it
    stops instead of mixing two target sets. A selection made with other settings
    moves to ``history``.
    """
    existing: Dict[str, Any] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle) or {}
    previous = existing.get("current")
    history = list(existing.get("history") or [])
    if previous:
        for name, entry in record["benchmarks"].items():
            old = previous.get("benchmarks", {}).get(name)
            if not old or _selection_request(old, previous.get("seed")) != _selection_request(entry, record["seed"]):
                continue
            if old.get("question_sha1") != entry["question_sha1"]:
                raise RuntimeError(
                    f"{path} already selects other {name} questions with the same settings (sample "
                    f"{entry.get('sample')!r}, seed {record['seed']}). The dataset or the selection code changed; "
                    "use a new results folder, or delete the file to start this selection anew."
                )
            if (old.get("duplicate_guard_keep_fraction") == entry.get("duplicate_guard_keep_fraction")
                    and old.get("duplicates_allowed_ids") != entry.get("duplicates_allowed_ids")):
                raise RuntimeError(f"{path} allows copies for other {name} questions with the same settings.")
        comparable = lambda item: {k: v for k, v in item.items() if k != "written_at"}  # noqa: E731
        if comparable(previous) != comparable(record):
            history.append(previous)
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump({"current": record, "history": history[-20:]}, handle, ensure_ascii=False, indent=1)
    os.replace(temporary, path)
    return record


def load_target_benchmarks(
    config: Mapping[str, Any],
    exemplar_data: Mapping[str, Any],
    *,
    load_json_fn: Callable[[str], Any],
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Load one scalar benchmark or ordered benchmark blocks atomically.

    Returns questions, ground truths, and internal canonical benchmark metadata
    aligned one-to-one with the returned targets. ``BENCHMARK_SAMPLE`` picks a
    random share of a benchmark (all of it by default); combined mode ignores
    ``BENCHMARK_MAX_QUESTIONS``, scalar mode keeps its legacy cap.

    Side effects, both driven by ``config``: the selected questions are recorded
    in ``TARGET_SELECTION_PATH``, and when ``exemplar_data`` holds a corpus the
    duplicate guard for the training benchmarks (src/duplicate_guard.py) is put
    on its question index, where every retrieval call finds it.
    """
    from src.duplicate_guard import attach_duplicate_guard, build_duplicate_guard, guard_settings, keep_fraction_for

    names = selected_benchmark_names(config)
    combined_mode = bool(config.get("TARGET_BENCHMARKS"))
    samples, seed = _sample_settings(config)
    guard = guard_settings(config)
    blocks: List[Dict[str, Any]] = []

    for name in names:
        if name in EXTERNAL_BENCHMARK_SPECS:
            questions, ground_truths, ids = load_external_benchmark_rows(name, load_dataset_fn)
            spec = EXTERNAL_BENCHMARK_SPECS[name]
            source = f"{spec['path']} ({spec.get('name', 'default')}, {spec['split']}" + (
                f", AIME {spec['aime_year']})" if "aime_year" in spec else ")")
            revision = spec.get("revision")
        else:  # ``selected_benchmark_names`` restricts this to numina_hard.
            if is_id_list_sample(samples.get(name)):
                raise ValueError("BENCHMARK_SAMPLE['numina_hard'] cannot be a row-id list: numina_hard's rows are "
                                 "chosen by HARD_QUESTIONS_INDICES_PATH (put the index file there).")
            indices_path = config.get("HARD_QUESTIONS_INDICES_PATH")
            if not indices_path:
                raise ValueError("HARD_QUESTIONS_INDICES_PATH is not set; numina_hard needs it.")
            hard_indices = load_json_fn(indices_path)
            # load_json returns None for a missing file; say so instead of
            # reporting the absent file as an empty list.
            if hard_indices is None and not os.path.exists(indices_path):
                raise FileNotFoundError(
                    f"HARD_QUESTIONS_INDICES_PATH points to a missing file: {indices_path}. "
                    "Upload hard_question_indices.json there (or restore it with the "
                    "Hugging Face workspace), point HARD_QUESTIONS_INDICES_PATH at a "
                    "generated hard-question set, or select other TARGET_BENCHMARKS."
                )
            if not isinstance(hard_indices, list) or not hard_indices:
                raise ValueError("HARD_QUESTIONS_INDICES_PATH must contain a non-empty JSON list.")
            corpus_questions = exemplar_data.get("questions", [])
            corpus_solutions = exemplar_data.get("solutions", [])
            if len(corpus_questions) != len(corpus_solutions):
                raise ValueError("Numina exemplar questions and solutions must have matching lengths.")
            invalid_indices = [
                index for index in hard_indices
                if isinstance(index, bool) or not isinstance(index, int)
                or index < 0 or index >= len(corpus_questions)
            ]
            if invalid_indices:
                raise IndexError(f"Invalid hard-question indices: {invalid_indices[:10]}")
            if len(set(hard_indices)) != len(hard_indices):
                raise ValueError("HARD_QUESTIONS_INDICES_PATH must not contain duplicate indices.")
            corpus_filter = exemplar_data.get("corpus_filter")
            if corpus_filter is not None and corpus_filter.settings.get("enabled"):
                hidden = [index for index in hard_indices if corpus_filter.is_excluded(index)]
                if hidden:
                    reasons: Dict[str, int] = {}
                    for index in hidden:
                        reasons[corpus_filter.reason(index)] = reasons.get(corpus_filter.reason(index), 0) + 1
                    raise ValueError(
                        f"{len(hidden)} of the {len(hard_indices)} numina_hard targets in {indices_path} are rows "
                        f"the corpus filter hides ({reasons}; first indices {hidden[:10]}). Rebuild the "
                        "hard-question set with the filter on (the notebook's hard-question cell), or set "
                        "CONFIG['CORPUS_FILTER_ENABLED'] = False to use this set unchanged."
                    )
            questions = [str(corpus_questions[index]) for index in hard_indices]
            ground_truths = [str(corpus_solutions[index]) for index in hard_indices]
            ids = list(hard_indices)  # corpus row numbers
            source = f"{config.get('EXEMPLAR_CORPUS') or 'exemplar corpus'} rows of {indices_path}"
            revision = None

        if not questions or len(questions) != len(ground_truths):
            raise ValueError(f"Benchmark '{name}' produced invalid target data.")
        total = len(questions)
        positions = select_positions(name, total, samples.get(name), seed)
        blocks.append({
            "name": name, "source": source, "revision": revision, "total": total,
            "sample": sample_record(samples.get(name, "all")), "positions": positions,
            "questions": [questions[i] for i in positions],
            "ground_truths": [ground_truths[i] for i in positions],
            "ids": [ids[i] for i in positions],
        })

    max_questions = None
    if not combined_mode:
        max_questions = config.get("BENCHMARK_MAX_QUESTIONS")
        if max_questions is not None:
            if isinstance(max_questions, bool) or not isinstance(max_questions, int) or max_questions <= 0:
                raise ValueError("BENCHMARK_MAX_QUESTIONS must be None or a positive integer.")
            for key in ("positions", "questions", "ground_truths", "ids"):
                blocks[0][key] = blocks[0][key][:max_questions]

    questions = [question for block in blocks for question in block["questions"]]
    ground_truths = [answer for block in blocks for answer in block["ground_truths"]]
    target_names = [block["name"] for block in blocks for _ in block["questions"]]
    if not questions:
        raise ValueError(f"Benchmark selection {names!r} produced no target questions.")

    keep_texts: List[str] = []
    record: Dict[str, Any] = {
        "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "order": names, "benchmarks": {},
        "duplicate_guard": dict(guard),
    }
    for block in blocks:
        guarded = guard["enabled"] and block["name"] in guard["benchmarks"]
        keep_fraction = keep_fraction_for(block["name"], guard) if guarded else None
        allowed = duplicates_allowed_positions(block["name"], range(len(block["questions"])),
                                               keep_fraction, seed) if guarded else []
        keep_texts.extend(block["questions"][i] for i in allowed)
        record["benchmarks"][block["name"]] = {
            "source": block["source"], "revision": block["revision"], "total": block["total"],
            "sample": block["sample"], "max_questions": max_questions, "selected": len(block["questions"]),
            # ``ids``: the question's row in its dataset split (numina_hard: corpus row; AIME: "2023_AIME_I/5").
            "ids": block["ids"],
            "question_sha1": [_question_sha1(text) for text in block["questions"]],
            "duplicate_guard": "block" if guarded else "off",
            "duplicate_guard_keep_fraction": keep_fraction,
            "duplicates_allowed_ids": [block["ids"][i] for i in allowed],
        }

    if exemplar_data and len(exemplar_data.get("questions", ())) > 0:
        built = build_duplicate_guard(questions, target_names, keep_texts, config)
        attach_duplicate_guard(exemplar_data, built)  # None clears a guard left by an earlier selection
        if built is not None:
            record["duplicate_guard"]["cosine_thresholds"] = built.cosine_thresholds
            print(f"Duplicate guard: {built.summary()['targets']} (keep = copies stay retrievable); "
                  f"text >= {built.text_threshold}, cosine >= {built.cosine_thresholds}", flush=True)

    selection_path = config.get("TARGET_SELECTION_PATH")
    if selection_path:
        save_target_selection(selection_path, record)
        print(f"Target selection saved to {selection_path}: "
              + ", ".join(f"{name} {entry['selected']}/{entry['total']}"
                          for name, entry in record["benchmarks"].items()), flush=True)
    return questions, ground_truths, target_names


def _format_gsm8k_answer(answer: Any) -> str:
    """Preserve GSM8K rationale while making its final answer easy to extract."""
    answer_text = str(answer)
    if "####" not in answer_text:
        return answer_text

    rationale, final_answer = answer_text.rsplit("####", 1)
    return f"{rationale.strip()}\n\nFinal Answer: \\boxed{{{final_answer.strip()}}}"


def _column_values(dataset: Any, field: str, benchmark_name: str) -> List[Any]:
    """Read one required dataset column and raise a useful schema error."""
    try:
        return list(dataset[field])
    except (KeyError, TypeError) as exc:
        available = getattr(dataset, "column_names", None)
        if available is None and isinstance(dataset, Mapping):
            available = list(dataset)
        raise ValueError(
            f"Benchmark '{benchmark_name}' is missing required field {field!r}; "
            f"available fields: {available}"
        ) from exc


def _optional_column(dataset: Any, field: str, length: int) -> List[Any]:
    """One column's values, or ``None`` for every row when the dataset has no such column."""
    available = getattr(dataset, "column_names", None)
    if available is None and isinstance(dataset, Mapping):
        available = list(dataset)
    if available is not None and field not in available:
        return [None] * length
    return list(dataset[field])


def _is_missing(value: Any) -> bool:
    """None, NaN, or the empty / "None" strings OlympiadBench stores for an absent unit or tolerance."""
    if value is None:
        return True
    if isinstance(value, float) and value != value:
        return True
    return str(value).strip() in ("", "None", "none", "nan")


def _format_olympiadbench_answer(final_answer: Any, unit: Any = None, error: Any = None) -> str:
    """One OlympiadBench ground truth: the final answer(s), then its unit and tolerance when it has them.

    ``final_answer`` is a one-item list such as ``["$69$,$84$"]`` (several answers in one string). The ``$``
    math delimiters are dropped, so the judge sees ``69,84`` like a MATH-500 answer; a unit (``km``,
    ``minute``, ``^{\\circ}``) and the tolerance of the one approximate question are appended in words.
    """
    if isinstance(final_answer, str):
        answers = [final_answer]
    else:
        try:
            answers = [str(item) for item in final_answer]
        except TypeError:
            answers = [str(final_answer)]
    text = ", ".join(answer.replace("$", "").strip() for answer in answers if answer.replace("$", "").strip())
    if not _is_missing(unit):
        text += f" (unit: {str(unit).replace('$', '').strip()})"
    if not _is_missing(error):
        text += f" (answers within {str(error).strip()} of this value are correct)"
    return text


_AIME_URL = re.compile(r"(\d{4})_AIME_(I{1,2})_Problems/Problem_(\d+)")


def load_external_benchmark_rows(
    benchmark_name: Any,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[str], List[str], List[Any]]:
    """Download one Hugging Face benchmark: questions, ground truths, and each question's id.

    The id is the question's row in its dataset split, or ``"2023_AIME_I/5"`` for the
    AIME years taken from the AIMO validation set. Exact-answer datasets are
    converted to strings because MathArena stores AIME answers as ``int64`` while
    prompts require text.
    """
    canonical_name = normalize_benchmark_name(benchmark_name)
    if canonical_name not in EXTERNAL_BENCHMARK_SPECS:
        supported = ", ".join(EXTERNAL_BENCHMARK_SPECS)
        raise ValueError(
            f"Benchmark {canonical_name!r} is not an external Hugging Face benchmark; "
            f"expected one of: {supported}."
        )

    if load_dataset_fn is None:
        from datasets import load_dataset as load_dataset_fn

    spec = EXTERNAL_BENCHMARK_SPECS[canonical_name]
    if spec.get("answer_format") == "multiple_choice":
        rows = load_multiple_choice_rows(canonical_name, load_dataset_fn)
        return [row["question"] for row in rows], [row["answer"] for row in rows], [row["id"] for row in rows]
    load_args = [spec["path"]]
    if "name" in spec:
        load_args.append(spec["name"])
    load_kwargs = {"split": spec["split"]}
    if spec.get("revision"):
        load_kwargs["revision"] = spec["revision"]
    dataset = load_dataset_fn(*load_args, **load_kwargs)

    raw_questions = _column_values(dataset, spec["question_field"], canonical_name)
    raw_answers = _column_values(dataset, spec["answer_field"], canonical_name)
    if len(raw_questions) != len(raw_answers):
        raise ValueError(
            f"Benchmark '{canonical_name}' question/answer lengths do not match: "
            f"{len(raw_questions)} != {len(raw_answers)}"
        )
    ids: List[Any] = list(range(len(raw_questions)))

    if "aime_year" in spec:
        picked = []
        for row, url in enumerate(_column_values(dataset, "url", canonical_name)):
            match = _AIME_URL.search(str(url))
            if match and int(match.group(1)) == spec["aime_year"]:
                exam, number = match.group(2), int(match.group(3))
                picked.append(((len(exam), number), row, f"{match.group(1)}_AIME_{exam}/{number}"))
        picked.sort()
        if len(picked) != 30 or len({label for _, _, label in picked}) != 30:
            raise ValueError(f"Benchmark '{canonical_name}' expected the 30 AIME {spec['aime_year']} problems "
                             f"in {spec['path']}, found {len(picked)}.")
        raw_questions = [raw_questions[row] for _, row, _ in picked]
        raw_answers = [raw_answers[row] for _, row, _ in picked]
        ids = [label for _, _, label in picked]
    if "id_field" in spec:  # the benchmark's own question id (OlympiadBench "1606"), else the row number
        own_ids = _optional_column(dataset, spec["id_field"], len(raw_questions))
        if all(value is not None for value in own_ids):
            ids = [str(value).strip() for value in own_ids]
            if len(set(ids)) != len(ids):
                raise ValueError(f"Benchmark '{canonical_name}' has duplicate {spec['id_field']!r} values.")

    questions = [str(question).strip() for question in raw_questions]
    if spec["answer_format"] == "gsm8k":
        ground_truths = [_format_gsm8k_answer(answer) for answer in raw_answers]
    elif spec["answer_format"] == "olympiadbench":
        units = _optional_column(dataset, "unit", len(raw_answers))
        errors = _optional_column(dataset, "error", len(raw_answers))
        ground_truths = [_format_olympiadbench_answer(answer, unit, error)
                         for answer, unit, error in zip(raw_answers, units, errors)]
    else:
        ground_truths = [str(answer).strip() for answer in raw_answers]

    if not questions or any(not question for question in questions):
        raise ValueError(f"Benchmark '{canonical_name}' contains an empty question.")
    if any(not answer for answer in ground_truths):
        raise ValueError(f"Benchmark '{canonical_name}' contains an empty ground-truth answer.")

    return questions, ground_truths, ids


def load_huggingface_benchmark(
    benchmark_name: Any,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[str], List[str]]:
    """Download one supported external benchmark and normalize its two inputs.

    The returned question and ground-truth lists are the exact shape consumed by
    ``run_experiments`` (all questions, no sampling).
    """
    questions, ground_truths, _ = load_external_benchmark_rows(benchmark_name, load_dataset_fn)
    return questions, ground_truths


def _gpqa_option_order(record_id: str) -> List[int]:
    """The fixed option shuffle of one GPQA question (the same as its saved embedding).

    Position i shows choice ``order[i]`` of [correct, incorrect 1, incorrect 2, incorrect 3].
    """
    import numpy as np

    seed = int(hashlib.sha1(str(record_id).encode("utf-8")).hexdigest()[:8], 16)
    return [int(i) for i in np.random.default_rng(seed).permutation(4)]


def load_multiple_choice_rows(
    benchmark_name: Any,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
    *,
    download_fn: Optional[Callable[..., str]] = None,
) -> List[Dict[str, Any]]:
    """Download one multiple-choice benchmark as rows (dataset order, the order of its saved embeddings).

    Every row has ``id``, ``question`` (text + ``A) option`` lines), ``stem`` (text only), ``options``,
    ``answer`` (the correct letter) and ``n_options``, plus the benchmark's own fields: GPQA ``record_id``,
    ``in_main``, ``in_diamond``, ``domain``, ``subdomain``, ``option_order``; MMLU-Pro ``question_id``,
    ``category``, ``src``.
    """
    from src.multiple_choice import LETTERS, with_options

    name = normalize_benchmark_name(benchmark_name)
    if name not in MULTIPLE_CHOICE_BENCHMARK_SPECS:
        raise ValueError(f"{benchmark_name!r} is not a multiple-choice benchmark; expected one of: "
                         f"{', '.join(MULTIPLE_CHOICE_BENCHMARK_SPECS)}.")
    spec = MULTIPLE_CHOICE_BENCHMARK_SPECS[name]
    rows: List[Dict[str, Any]] = []

    if spec["loader"] == "gpqa":
        import pandas as pd

        if download_fn is None:
            from huggingface_hub import hf_hub_download as download_fn
        frames = {}
        for subset, file in GPQA_SOURCE["files"].items():
            try:
                path = download_fn(GPQA_SOURCE["path"], file, repo_type="dataset", revision=GPQA_SOURCE["revision"])
            except Exception as exc:  # gated dataset: the usual cause is a missing token or unaccepted terms
                raise RuntimeError(
                    f"Could not download {file} from {GPQA_SOURCE['path']} (a gated dataset): accept its terms on "
                    "huggingface.co with your account and log in with a token of that account "
                    f"(huggingface_hub.login or the HF_TOKEN environment variable). Error: {exc}") from exc
            frames[subset] = pd.read_csv(path)
        flags = {subset: set(frame["Record ID"]) for subset, frame in frames.items()}
        for _, record in frames["extended"].iterrows():
            record_id = str(record["Record ID"])
            if spec["gpqa_subset"] != "extended" and record_id not in flags[spec["gpqa_subset"]]:
                continue
            choices = [record["Correct Answer"], record["Incorrect Answer 1"],
                       record["Incorrect Answer 2"], record["Incorrect Answer 3"]]
            order = _gpqa_option_order(record_id)
            options = [str(choices[i]).strip() for i in order]
            rows.append({
                "id": record_id, "record_id": record_id,
                "question": with_options(str(record["Question"]), options),
                "stem": str(record["Question"]).strip(), "options": options,
                "answer": LETTERS[order.index(0)], "n_options": 4,
                "in_main": record_id in flags["main"], "in_diamond": record_id in flags["diamond"],
                "domain": str(record["High-level domain"]), "subdomain": str(record["Subdomain"]),
                "option_order": order,
            })
        if spec["gpqa_subset"] != "extended" and len(rows) != len(flags[spec["gpqa_subset"]]):
            raise ValueError(f"{name}: {len(flags[spec['gpqa_subset']])} questions in {spec['file']} but "
                             f"{len(rows)} found in gpqa_extended.csv.")
    else:  # MMLU-Pro
        if load_dataset_fn is None:
            from datasets import load_dataset as load_dataset_fn
        dataset = load_dataset_fn(spec["path"], split=spec["split"], revision=spec["revision"])
        columns = {field: _column_values(dataset, field, name)
                   for field in ("question_id", "question", "options", "answer", "category", "src")}
        for i in range(len(columns["question"])):
            options = [str(option).strip() for option in columns["options"][i]]
            answer = str(columns["answer"][i]).strip()
            if answer not in LETTERS[: len(options)]:
                raise ValueError(f"{name} question {columns['question_id'][i]}: answer {answer!r} is not one of "
                                 f"its {len(options)} options.")
            rows.append({
                "id": int(columns["question_id"][i]), "question_id": int(columns["question_id"][i]),
                "question": with_options(str(columns["question"][i]), options),
                "stem": str(columns["question"][i]).strip(), "options": options,
                "answer": answer, "n_options": len(options),
                "category": str(columns["category"][i]), "src": str(columns["src"][i]),
            })

    if not rows:
        raise ValueError(f"Benchmark '{name}' produced no questions.")
    return rows
