"""Keep copies of a training question out of its own retrieval (DUPLICATE_GUARD_*).

When a benchmark is used as Layer-1 *training* questions (``gsm8k_train``,
``math_train``, ``aime22``-``aime24``), NuminaMath often holds the same problem:
verbatim, reformatted, or with other numbers (reports/numina_trainset_overlap.md).
The corpus filter already hides synthetic rows, keeps one row per group of copies
and blocks rows whose text key equals the target's. What it misses are copies
with other wording or formatting, which an exact text key cannot see.

For a guarded target, :meth:`DuplicateGuard.screen` walks the retrieval ranking
from the top and blocks every candidate that is a near-copy of the target, until
``top_k`` clean rows are left. So nothing a guarded target retrieves is a copy, as
far as the two tests below can tell:

* **text** (always on): :func:`text_similarity`, the binary cosine of the two
  problems' word 1-2-gram sets (stop words dropped, every number replaced by
  ``#``, LaTeX spacing ignored). ``>= DUPLICATE_GUARD_TEXT_THRESHOLD`` (0.55) is a
  copy. Calibrated on the real corpus (reports/duplicate_guard_calibration.md):
  it catches every TF-IDF >= 0.8 copy among the training sets' top-50 neighbours
  (the two misses are not copies), including reworded AIME copies the text key
  misses, and fires on about 1.6% of the non-copy neighbour pairs.
* **cosine** (opt-in, ``DUPLICATE_GUARD_COSINE_THRESHOLDS``): a row whose embedding
  cosine with the target is at least the benchmark family's threshold is a copy.
  ``"test_set_max"`` uses the measured presets: the highest top-1 cosine a test
  set reaches in the filtered corpus once its own copies are removed (GSM8K test
  for gsm8k_train, MATH500 for math_train, AIME 2025-2026 for AIME 2022-2024). It
  is off by default because with the Bert model it caught no copy the text test
  missed and every row it alone would block was a different problem (Bert's
  cosines are compressed into 0.93-0.99).

A small random share of each guarded benchmark's questions
(``DUPLICATE_GUARD_KEEP_FRACTION``, 3% by default; a ``{benchmark: share}`` dict
gives each benchmark its own share and 0 to a guarded benchmark it does not name,
e.g. training sets at 3% and test sets at 0) is left unguarded on purpose:
for them even the corpus filter's own target-copy block and the exact-text
self-match are lifted, so later training also sees questions whose copy is in the
retrieval pool, as a test question sometimes has (AIME 2026 #1). Hidden rows
(synthetic, duplicate groups) stay hidden for every target. Which questions those
are is saved in the target selection file (src/benchmark_data.py) and every
retrieval reports its guard mode and the copies it found.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from src.corpus_filter import _LATEX_NOISE, _NUMBER

# Benchmarks that are Layer-1 training questions; their copies must not be retrieved.
TRAINING_BENCHMARKS = ("gsm8k_train", "math_train", "aime22", "aime23", "aime24")
BENCHMARK_FAMILY = {
    "gsm8k_train": "gsm8k", "gsm8k": "gsm8k",
    "math_train": "math", "math500": "math",
    "aime22": "aime", "aime23": "aime", "aime24": "aime", "aime25": "aime", "aime26": "aime",
    # Test sets without a training split here; no cosine preset is measured for them (text test only).
    "minerva_math": "minerva", "olympiadbench": "olympiadbench",
    "numina_hard": "numina",
}

DEFAULT_TEXT_THRESHOLD = 0.55
DEFAULT_KEEP_FRACTION = 0.03
MAX_REPORTED_ROWS = 50  # rows over the cosine threshold listed one by one in a retrieval's report

# (corpus, embedding model) -> {family: cosine}: the highest top-1 cosine of each family's
# test set(s) once their copies are removed (reports/duplicate_guard_calibration.md, 2026-12-01).
# Used only with DUPLICATE_GUARD_COSINE_THRESHOLDS = "test_set_max".
COSINE_THRESHOLD_PRESETS: Dict[tuple, Dict[str, float]] = {
    ("NuminaMath-1.5", "Bert-MLM_arXiv-MP-class_zbMath"): {"gsm8k": 0.9894, "math": 0.9936, "aime": 0.9890},
    ("NuminaMath-1.5", "MathLeap-Qwen-8B"): {"gsm8k": 0.7644, "math": 0.9447, "aime": 0.8513},
}
TEST_SET_MAX = "test_set_max"

GUARD_CONFIG_KEYS = (
    "DUPLICATE_GUARD_ENABLED",
    "DUPLICATE_GUARD_BENCHMARKS",
    "DUPLICATE_GUARD_TEXT_THRESHOLD",
    "DUPLICATE_GUARD_COSINE_THRESHOLDS",
    "DUPLICATE_GUARD_KEEP_FRACTION",
)

_STOP_WORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were what when where which while who whom why
will with would you your yours yourself yourselves
""".split())
_TOKEN = re.compile(r"[a-z]+|#|[=<>+\-*/^|]")


def text_features(text: Any) -> FrozenSet[str]:
    """Word 1-2-grams of a problem: lower case, LaTeX spacing dropped, numbers as ``#``, no stop words."""
    value = str(text or "").lower()
    value = _LATEX_NOISE.sub(" ", value)
    value = _NUMBER.sub(" # ", value)
    words = [word for word in _TOKEN.findall(value) if word not in _STOP_WORDS]
    features = set(words)
    features.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return frozenset(features)


def text_similarity(target: Any, row: Any) -> float:
    """Binary cosine of the two problems' :func:`text_features` (0..1)."""
    a = target if isinstance(target, frozenset) else text_features(target)
    b = row if isinstance(row, frozenset) else text_features(row)
    if not a or not b:
        return 0.0
    return float(len(a & b) / math.sqrt(len(a) * len(b)))


def guard_settings(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Validated DUPLICATE_GUARD_* settings."""
    enabled = config.get("DUPLICATE_GUARD_ENABLED", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"DUPLICATE_GUARD_ENABLED must be True or False, got {enabled!r}.")
    names = config.get("DUPLICATE_GUARD_BENCHMARKS")
    names = list(TRAINING_BENCHMARKS) if names is None else names
    if isinstance(names, str) or not isinstance(names, (list, tuple)):
        raise ValueError("DUPLICATE_GUARD_BENCHMARKS must be a list of benchmark names or None.")
    names = [str(name).strip().lower() for name in names]
    text_threshold = config.get("DUPLICATE_GUARD_TEXT_THRESHOLD", DEFAULT_TEXT_THRESHOLD)
    if isinstance(text_threshold, bool) or not isinstance(text_threshold, (int, float)) or not 0 < text_threshold <= 1:
        raise ValueError(f"DUPLICATE_GUARD_TEXT_THRESHOLD must be in (0, 1], got {text_threshold!r}.")
    keep = config.get("DUPLICATE_GUARD_KEEP_FRACTION", DEFAULT_KEEP_FRACTION)

    def _checked_share(value: Any, label: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
            raise ValueError(f"{label} must be in [0, 1), got {value!r}.")
        return float(value)

    if isinstance(keep, Mapping):
        # {benchmark: share}: a guarded benchmark the dict does not name keeps no copies (share 0),
        # so test sets guarded next to training sets never leak a copy by default.
        keep = {str(name).strip().lower(): _checked_share(value, f"DUPLICATE_GUARD_KEEP_FRACTION[{name!r}]")
                for name, value in keep.items()}
    else:
        keep = _checked_share(keep, "DUPLICATE_GUARD_KEEP_FRACTION")
    cosine = config.get("DUPLICATE_GUARD_COSINE_THRESHOLDS")
    if cosine is not None and cosine != TEST_SET_MAX and not isinstance(cosine, Mapping):
        raise ValueError("DUPLICATE_GUARD_COSINE_THRESHOLDS must be None, 'test_set_max' or "
                         "{benchmark or family: cosine}.")
    for key, value in (cosine if isinstance(cosine, Mapping) else {}).items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1.0001):
            raise ValueError(f"DUPLICATE_GUARD_COSINE_THRESHOLDS[{key!r}] must be None or in (0, 1], got {value!r}.")
    return {"enabled": enabled, "benchmarks": names, "text_threshold": float(text_threshold),
            "keep_fraction": keep,
            "cosine": dict(cosine) if isinstance(cosine, Mapping) else cosine}


def keep_fraction_for(benchmark: str, settings: Mapping[str, Any]) -> float:
    """The share of ``benchmark``'s questions that keep their copies (a :func:`guard_settings` result).

    A single number applies to every guarded benchmark; a ``{benchmark: share}`` dict gives each its own
    share, and a benchmark it does not name gets 0.
    """
    keep = settings["keep_fraction"]
    if isinstance(keep, Mapping):
        return float(keep.get(str(benchmark).strip().lower(), 0.0))
    return float(keep)


def cosine_threshold_for(benchmark: str, config: Mapping[str, Any]) -> Optional[float]:
    """The cosine above which a row counts as a copy for ``benchmark`` (None = text test only)."""
    setting = guard_settings(config)["cosine"]
    family = BENCHMARK_FAMILY.get(benchmark, benchmark)
    if setting is None:
        return None
    if isinstance(setting, Mapping):
        for key in (benchmark, family):
            if key in setting:
                return None if setting[key] is None else float(setting[key])
        return None
    from src.corpus_filter import DEFAULT_EMBEDDING_MODEL, DEFAULT_EXEMPLAR_CORPUS
    corpus = config.get("EXEMPLAR_CORPUS") or DEFAULT_EXEMPLAR_CORPUS
    model = config.get("EXEMPLAR_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    value = COSINE_THRESHOLD_PRESETS.get((corpus, model), {}).get(family)
    return None if value is None else float(value)


@dataclass
class DuplicateGuard:
    """Per-target guard modes (``"block"`` or ``"keep"``) and the thresholds that decide a copy."""

    modes: Dict[str, str]                       # target text -> "block" | "keep"
    benchmarks: Dict[str, str]                  # target text -> benchmark name
    cosine_thresholds: Dict[str, Optional[float]]
    text_threshold: float = DEFAULT_TEXT_THRESHOLD
    _features: Dict[str, FrozenSet[str]] = field(default_factory=dict, repr=False)

    def mode_for(self, target: Any) -> Optional[str]:
        return self.modes.get(target) if isinstance(target, str) else None

    def _target_features(self, target: str) -> FrozenSet[str]:
        found = self._features.get(target)
        if found is None:
            found = self._features[target] = text_features(target)
        return found

    def judge(self, target: str, row_text: Any, cosine: float) -> Optional[Dict[str, Any]]:
        """Why ``row_text`` is a copy of ``target`` (None when it is not)."""
        score = text_similarity(self._target_features(target), row_text)
        threshold = self.cosine_thresholds.get(self.benchmarks.get(target, ""))
        reasons = []
        if score >= self.text_threshold:
            reasons.append("text")
        if threshold is not None and np.isfinite(cosine) and cosine >= threshold:
            reasons.append("cosine")
        if not reasons:
            return None
        return {"reason": "+".join(reasons), "text_similarity": round(score, 4), "cosine": round(float(cosine), 6)}

    def screen(self, similarities: np.ndarray, target: str, exemplar_questions: Sequence[Any],
               top_k: int) -> List[Dict[str, Any]]:
        """Block (set to -inf, in place) every copy among the best rows until ``top_k`` clean rows lead."""
        blocked: List[Dict[str, Any]] = []
        if self.mode_for(target) != "block" or top_k <= 0:
            return blocked
        threshold = self.cosine_thresholds.get(self.benchmarks.get(target, ""))
        if threshold is not None:
            over = np.flatnonzero(np.isfinite(similarities) & (similarities >= threshold))
            over = over[np.argsort(-similarities[over], kind="stable")]
            for row in over[:MAX_REPORTED_ROWS].tolist():
                verdict = self.judge(target, exemplar_questions[row], float(similarities[row]))
                blocked.append({"row": int(row), **(verdict or {"reason": "cosine"})})
            if over.size > MAX_REPORTED_ROWS:
                blocked.append({"row": None, "reason": "cosine", "more_rows": int(over.size - MAX_REPORTED_ROWS)})
            similarities[over] = -np.inf
        cleared = set()
        while True:
            finite = int(np.isfinite(similarities).sum())
            if finite == 0:
                break
            count = min(finite, top_k + len(cleared) + 16)
            best = np.argpartition(similarities, -count)[-count:]
            best = best[np.argsort(-similarities[best], kind="stable")]
            clean, changed = 0, False
            for row in best.tolist():
                if row not in cleared:
                    verdict = self.judge(target, exemplar_questions[row], float(similarities[row]))
                    if verdict is not None:
                        blocked.append({"row": int(row), **verdict})
                        similarities[row] = -np.inf
                        changed = True
                        continue
                    cleared.add(row)
                clean += 1
                if clean >= top_k:
                    break
            if clean >= top_k or count >= finite or not changed:
                break
        return blocked

    def annotate(self, target: str, rows: Iterable[int], similarities: np.ndarray,
                 exemplar_questions: Sequence[Any]) -> List[Optional[Dict[str, Any]]]:
        """For each retrieved row, why it is a copy of ``target`` (None when it is not)."""
        return [self.judge(target, exemplar_questions[int(row)], float(similarities[int(row)])) for row in rows]

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Dict[str, int]] = {}
        for text, mode in self.modes.items():
            entry = out.setdefault(self.benchmarks.get(text, "?"), {"block": 0, "keep": 0})
            entry[mode] += 1
        return {"text_threshold": self.text_threshold, "cosine_thresholds": dict(self.cosine_thresholds),
                "targets": out}


def build_duplicate_guard(questions: Sequence[str], benchmark_names: Sequence[str],
                          keep_texts: Iterable[str], config: Mapping[str, Any]) -> Optional[DuplicateGuard]:
    """The guard for the loaded targets, or None when no target is guarded."""
    settings = guard_settings(config)
    if not settings["enabled"]:
        return None
    guarded = set(settings["benchmarks"])
    keep = set(keep_texts)
    modes: Dict[str, str] = {}
    owners: Dict[str, str] = {}
    for text, name in zip(questions, benchmark_names):
        if name not in guarded:
            continue
        mode = "keep" if text in keep else "block"
        # A text in two guarded benchmarks is blocked unless every copy is a keep.
        if modes.get(text) == "block":
            mode = "block"
        modes[text], owners[text] = mode, name
    if not modes:
        return None
    thresholds = {name: cosine_threshold_for(name, config) for name in sorted(set(owners.values()))}
    return DuplicateGuard(modes=modes, benchmarks=owners, cosine_thresholds=thresholds,
                          text_threshold=settings["text_threshold"])


def attach_duplicate_guard(exemplar_data: Optional[Dict[str, Any]], guard: Optional[DuplicateGuard]) -> None:
    """Put ``guard`` on the question index every retrieval call receives (None removes it)."""
    if not exemplar_data:
        return
    from src.corpus_filter import ExemplarIndex, build_question_index, corpus_filter_of

    index = exemplar_data.get("question_to_index")
    if not isinstance(index, ExemplarIndex):
        index = ExemplarIndex(index if index is not None else build_question_index(exemplar_data.get("questions", [])),
                              corpus_filter=corpus_filter_of(exemplar_data))
        exemplar_data["question_to_index"] = index
    index.duplicate_guard = guard
    exemplar_data["duplicate_guard"] = guard
