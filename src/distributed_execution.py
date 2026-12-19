"""Deterministic, restart-safe execution across independent Kaggle workers.

The module deliberately contains no provider or Hugging Face imports.  It owns
the immutable run manifest, contiguous assignment, local worker layout,
checkpoint validation, status files, and the fail-closed local merge.  Hub I/O
is implemented in :mod:`src.hf_sync` so these invariants remain easy to test
without a network or optional ML dependencies.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.api_routing import POOLS_KEY, config_uses_provider
from src.corpus_filter import DEFAULT_EMBEDDING_MODEL, DEFAULT_EXEMPLAR_CORPUS


MANIFEST_SCHEMA_VERSION = 2
STATUS_SCHEMA_VERSION = 1
ASSIGNMENT_STRATEGY = "contiguous_balanced_chunks"
AVALAI_MODEL_ROTATION_CONFIG_KEYS = frozenset({
    "AVALAI_MODEL_NAME_ADAPTATION",
    "AVALAI_MODEL_NAME_FINAL_SOLVER",
    "AVALAI_MODEL_NAME_EVALUATOR",
})
OPENROUTER_MODEL_ROTATION_CONFIG_KEYS = frozenset({
    "OPENROUTER_MODEL_NAME_ADAPTATION",
    "OPENROUTER_MODEL_NAME_FINAL_SOLVER",
    "OPENROUTER_MODEL_NAME_EVALUATOR",
})
MODEL_ROTATION_CONFIG_KEYS = AVALAI_MODEL_ROTATION_CONFIG_KEYS | OPENROUTER_MODEL_ROTATION_CONFIG_KEYS
# These optional settings use ``None`` to mean "inherit AVALAI_REASONING_EFFORT".
# Omitting such a key has exactly the same runtime behavior.  Keeping this
# allowlist explicit prevents unrelated new ``None`` defaults from silently
# changing the distributed-manifest contract.
INHERITED_NONE_SCIENTIFIC_CONFIG_KEYS = frozenset({
    "AVALAI_REASONING_EFFORT_ADAPTATION",
    "AVALAI_REASONING_EFFORT_FINAL_SOLVER",
    "AVALAI_REASONING_EFFORT_EVALUATOR",
    "OPENROUTER_REASONING_EFFORT_ADAPTATION",
    "OPENROUTER_REASONING_EFFORT_FINAL_SOLVER",
    "OPENROUTER_REASONING_EFFORT_EVALUATOR",
    "KAGGLE_REASONING_EFFORT_ADAPTATION",
    "KAGGLE_REASONING_EFFORT_FINAL_SOLVER",
    "KAGGLE_REASONING_EFFORT_EVALUATOR",
})
# Settings added later whose default (None or an empty dict) behaves exactly
# like the setting being absent, so manifests written before them still match.
ABSENT_WHEN_EMPTY_CONFIG_KEYS = frozenset({
    "LAYER1_GROUPING_TOP_N",
    "LAYER1_GROUPING_CCS_N",
    "LAYER1_CROSS_EVALUATION_ENABLED",
    "LAYER1_GROUPING_CCS_TEMPERATURE",
    "KAGGLE_REASONING_EFFORT_BY_MODEL",
})
# Target sampling and the duplicate guard (src/benchmark_data.py, src/duplicate_guard.py)
# only change a run that samples a benchmark or targets a guarded training set. In
# every other run they are left out, so manifests written before they existed match.
TARGET_SELECTION_CONFIG_KEYS = frozenset({
    "BENCHMARK_SAMPLE",
    "BENCHMARK_SAMPLE_SEED",
    "DUPLICATE_GUARD_ENABLED",
    "DUPLICATE_GUARD_BENCHMARKS",
    "DUPLICATE_GUARD_TEXT_THRESHOLD",
    "DUPLICATE_GUARD_COSINE_THRESHOLDS",
    "DUPLICATE_GUARD_KEEP_FRACTION",
})
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_EXPERIMENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


class DistributedExecutionError(RuntimeError):
    """Raised when a distributed worker cannot proceed safely."""


class DistributedManifestMismatch(DistributedExecutionError):
    """Raised when a run id is reused for different immutable inputs."""


class DistributedMergeError(DistributedExecutionError):
    """Raised when worker shards are not complete and mutually consistent."""


def distributed_enabled(config: Mapping[str, Any]) -> bool:
    return bool(config.get("DISTRIBUTED_EXECUTION_ENABLED", False))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_text(_canonical_json(value))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: os.PathLike[str] | str, payload: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _load_json(path: os.PathLike[str] | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_distributed_config(config: Mapping[str, Any]) -> Tuple[str, int, int]:
    """Validate and return ``(run_id, worker_id, worker_count)``."""
    run_id = str(config.get("DISTRIBUTED_RUN_ID") or "").strip()
    if not run_id or not _RUN_ID_RE.fullmatch(run_id) or run_id in {".", ".."}:
        raise DistributedExecutionError(
            "DISTRIBUTED_RUN_ID must contain only letters, numbers, '.', '_' or '-'."
        )
    try:
        worker_count = int(config.get("DISTRIBUTED_WORKER_COUNT", 5))
        worker_id = int(config.get("DISTRIBUTED_WORKER_ID", 0))
    except (TypeError, ValueError) as exc:
        raise DistributedExecutionError(
            "DISTRIBUTED_WORKER_ID and DISTRIBUTED_WORKER_COUNT must be integers."
        ) from exc
    if worker_count < 1:
        raise DistributedExecutionError("DISTRIBUTED_WORKER_COUNT must be at least 1.")
    if worker_id < 0 or worker_id >= worker_count:
        raise DistributedExecutionError(
            f"DISTRIBUTED_WORKER_ID must be in [0, {worker_count - 1}], got {worker_id}."
        )
    return run_id, worker_id, worker_count


def worker_directory_name(worker_id: int) -> str:
    if int(worker_id) < 0:
        raise DistributedExecutionError("Worker id cannot be negative.")
    return f"worker-{int(worker_id):03d}"


def validate_experiment_name(name: Any) -> str:
    value = str(name or "")
    if not _EXPERIMENT_NAME_RE.fullmatch(value):
        raise DistributedExecutionError(
            "Distributed experiment_name must be explicit, start with a letter/number, "
            "use only letters, numbers, '.', '_' or '-', and be at most 128 characters."
        )
    if value.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise DistributedExecutionError(
            f"Distributed experiment_name is reserved on Windows: {value}"
        )
    return value


def _result_json_filename(value: Any, setting_name: str) -> str:
    """Return one direct JSON result filename, rejecting path traversal/collisions."""
    filename = str(value or "").strip()
    path = Path(filename)
    if (
        not filename
        or filename in {".", ".."}
        or path.name != filename
        or "/" in filename
        or "\\" in filename
        or path.suffix.casefold() != ".json"
    ):
        raise DistributedExecutionError(
            f"{setting_name} must be a direct .json filename inside RESULTS_DIR."
        )
    return filename


def indexed_output_artifacts(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Describe sparse, index-addressed outputs produced by special workflows."""
    if config.get("APPLY_TRANSFORMATION_DATASET_CONSTRUCTION", False):
        return [{
            "filename": _result_json_filename(
                config.get(
                    "TRANSFORMATION_DS_OUTPUT_FILENAME",
                    "transformation_dataset.json",
                ),
                "TRANSFORMATION_DS_OUTPUT_FILENAME",
            ),
            "index_path": ["metadata", "original_index"],
        }]
    if config.get("APPLY_CORE_SIMP_PHASE1", False):
        return [{
            "filename": _result_json_filename(
                config.get("CORE_SIMP_DATASET_NAME", "core_simp_dataset.json"),
                "CORE_SIMP_DATASET_NAME",
            ),
            "index_path": ["original_index"],
        }]
    if config.get("APPLY_MERGING_DATASET_CONSTRUCTION", False):
        return [{
            "filename": _result_json_filename(
                config.get(
                    "MERGING_DS_OUTPUT_FILENAME",
                    "merging_fine_tuning_dataset.json",
                ),
                "MERGING_DS_OUTPUT_FILENAME",
            ),
            "index_path": ["metadata", "original_index"],
        }]
    return []


def apply_distributed_run_log_contract(
    result: Dict[str, Any],
    *,
    index: int,
    question: str,
    completed: bool,
) -> Dict[str, Any]:
    """Add the common shard-validation fields to a special-workflow result."""
    result["target_query_original_hard_list_idx"] = int(index)
    result["target_query_text"] = str(question)
    result["pipeline_status"] = "SUCCESS" if completed else "FAILED"
    return result


def assigned_indices(total_questions: int, worker_id: int, worker_count: int) -> List[int]:
    """Return one worker's contiguous, balanced range of global indices.

    Any remainder is assigned one item at a time to the lowest worker ids, so
    chunk sizes differ by at most one and every index is owned exactly once.
    """
    if total_questions < 0:
        raise DistributedExecutionError("Question count cannot be negative.")
    if worker_count < 1 or worker_id < 0 or worker_id >= worker_count:
        raise DistributedExecutionError("Invalid worker id/count for assignment.")
    base_size, remainder = divmod(total_questions, worker_count)
    start = worker_id * base_size + min(worker_id, remainder)
    stop = start + base_size + (1 if worker_id < remainder else 0)
    return list(range(start, stop))


def _assigned_worker_id(index: int, total_questions: int, worker_count: int) -> int:
    """Return the owner of one valid global index under contiguous chunking."""
    if index < 0 or index >= total_questions:
        raise DistributedExecutionError("Question index is outside the dataset.")
    if worker_count < 1:
        raise DistributedExecutionError("Worker count must be at least 1.")

    base_size, remainder = divmod(total_questions, worker_count)
    larger_region_size = (base_size + 1) * remainder
    if index < larger_region_size:
        return index // (base_size + 1)
    # When base_size is zero, every valid index is in the larger region.
    return remainder + (index - larger_region_size) // base_size


_SECRET_PARTS = (
    "API_KEY", "API_KEYS", "TOKEN", "PASSWORD", "SECRET", "CREDENTIAL",
    "AUTHORIZATION", "PRIVATE_KEY",
)
_RUNTIME_PREFIXES = (
    "DISTRIBUTED_", "HF_SYNC_", "BATCH_", "QUESTION_PARALLEL_",
    # Provider batch submission changes transport only, never request content.
    "API_BATCH",
    # The answer bank reuses judge verdicts; a resumed run may switch it on.
    "ANSWER_BANK_", "ANSWER_JUDGE_", "EVAL_LAZY_PASS_AT_K",
    # Console output only (src/console_output.py): what is printed, cleared
    # and written to printing.txt never changes a result.
    "AUTO_CLEAR_CELL_OUTPUT", "PRINTING_LOG_", "API_TIMING_",
    # Global in-flight cap and the call-duration line: pacing and console only.
    "API_CONCURRENCY_LIMIT_", "API_CALL_DURATION_STATS_",
)
_RUNTIME_EXACT = {
    "BASE_OUTPUT_DIR", "DATA_DIR", "LOGS_DIR", "OUTPUTS_DIR", "RESULTS_DIR",
    "EMBEDDINGS_DIR", "LAYER1_CACHE_DIR", "LOCAL_EMBEDDING_MODEL_PATH",
    # Saved question vectors equal the model's own (src/query_embeddings.py).
    "BENCHMARK_EMBEDDINGS_ENABLED", "BENCHMARK_EMBEDDINGS_DIR",
    "LOCAL_EXEMPLAR_CORPUS_PATH", "HARD_QUESTIONS_INDICES_PATH",
    "EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH", "ADVANCED_RAG_FULL_LOG_PATH",
    "ADVANCED_RAG_EVALUATION_RESULTS_PATH", "PERSIST_RESULTS_ONLINE",
    "PRINT_API_CALL_DETAILS", "QUIET_SUCCESSFUL_API_CALLS", "PRINT_FAILED_API_PROMPT_IN_FULL",
    "ENABLE_API_RETRY", "MAX_API_RETRIES",
    "API_RETRY_DELAY_SECONDS", "RETRY_ALL_API_ERRORS", "API_REQUEST_TIMEOUT_SECONDS",
    "API_MAX_TIMEOUT_ATTEMPTS",
    "API_KEY_ERROR_COOLDOWN_SECONDS", "ENABLE_MIN_TIME_BETWEEN_API_CALLS",
    "MIN_TIME_BETWEEN_API_CALLS_SECONDS", "HF_HUB_USERNAME", "HF_HUB_REPO_NAME",
    "GLOBAL_API_CALL_DELAY_SECONDS", "GLOBAL_CONSECUTIVE_ERROR_LIMIT",
    "GLOBAL_CONSECUTIVE_ERROR_PAUSE_SECONDS", "GLOBAL_PERIODIC_PAUSE_INTERVAL_MINUTES",
    "GLOBAL_PERIODIC_PAUSE_DURATION_SECONDS", "API_MAX_CONCURRENT_CALLS",
    "OFFLINE_MODE", "HARD_QUESTIONS_LENGTH",
    "OPENROUTER_BASE_URL", "OPENROUTER_HTTP_REFERER", "OPENROUTER_APP_TITLE",
}


def _is_runtime_or_secret_key(key: str) -> bool:
    upper = key.upper()
    if upper.startswith("_"):
        return True
    if any(part in upper for part in _SECRET_PARTS):
        return True
    if upper in _RUNTIME_EXACT or upper.startswith(_RUNTIME_PREFIXES):
        return True
    if upper.endswith("_DIR"):
        return True
    if upper.endswith("_PATH") and not upper.endswith("_PATH_HF"):
        return True
    if "QUOTA" in upper or "COOLDOWN" in upper or "TIMEOUT" in upper:
        return True
    return False


def target_selection_settings_matter(config: Mapping[str, Any]) -> bool:
    """Whether BENCHMARK_SAMPLE* / DUPLICATE_GUARD_* can change this run's targets or retrieval."""
    from src.duplicate_guard import TRAINING_BENCHMARKS

    if config.get("BENCHMARK_SAMPLE"):
        return True
    names = config.get("TARGET_BENCHMARKS") or [config.get("TARGET_BENCHMARK")]
    guarded = config.get("DUPLICATE_GUARD_BENCHMARKS")
    guarded = TRAINING_BENCHMARKS if guarded is None else guarded
    if not isinstance(names, (list, tuple)) or not isinstance(guarded, (list, tuple)):
        return True
    guarded_names = {str(name).strip().lower() for name in guarded}
    return any(str(name).strip().lower() in guarded_names for name in names if name)


def sanitize_scientific_config(value: Any) -> Any:
    """Return canonical JSON-safe scientific settings for manifest hashing."""
    if isinstance(value, Mapping):
        is_experiment_config = any(str(key).startswith("API_PROVIDER_") for key in value)
        selection_matters = target_selection_settings_matter(value)
        # A provider counts as used when a role selects it directly or
        # through a pool (API_PROVIDER_POOLS).
        uses_openrouter = config_uses_provider(value, "openrouter")
        uses_kaggle = config_uses_provider(value, "kaggle")
        return {
            str(key): sanitize_scientific_config(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if not _is_runtime_or_secret_key(str(key))
            and not (is_experiment_config and not uses_openrouter and str(key).startswith("OPENROUTER_"))
            and not (is_experiment_config and not uses_kaggle and str(key).startswith("KAGGLE_"))
            and not (
                str(key) in INHERITED_NONE_SCIENTIFIC_CONFIG_KEYS
                and item is None
            )
            # No pools behaves exactly as before the setting existed.
            and not (str(key) == POOLS_KEY and not item)
            # Settings whose empty default behaves exactly as before they existed.
            and not (str(key) in ABSENT_WHEN_EMPTY_CONFIG_KEYS and item in (None, {}))
            # The original corpus without the synthetic/duplicate filter is exactly
            # the behaviour before these settings existed (src/corpus_filter.py).
            and not (str(key) == "EXEMPLAR_CORPUS" and item == DEFAULT_EXEMPLAR_CORPUS)
            # The original embedding model is the behaviour before EXEMPLAR_EMBEDDING_MODEL existed;
            # another model also changes EMBEDDING_MODEL_PATH and the embedding shape.
            and not (str(key) == "EXEMPLAR_EMBEDDING_MODEL" and item == DEFAULT_EMBEDDING_MODEL)
            and not (str(key).startswith("CORPUS_FILTER_") and value.get("CORPUS_FILTER_ENABLED") is False)
            and not (str(key) in TARGET_SELECTION_CONFIG_KEYS and not selection_matters)
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_scientific_config(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def active_avalai_models(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the model settings whose rotation can be explicitly authorized."""
    return {
        key: config.get(key)
        for key in sorted(AVALAI_MODEL_ROTATION_CONFIG_KEYS)
    }


def active_openrouter_models(config: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: config.get(key) for key in sorted(OPENROUTER_MODEL_ROTATION_CONFIG_KEYS)}


def record_avalai_model_provenance(
    run_log: Dict[str, Any],
    config: Mapping[str, Any],
    run_mode: str,
) -> None:
    """Record active models for new work, including solve-only resumes."""
    models = active_avalai_models(config)
    flags = run_log.setdefault("config_flags_used", {})
    if isinstance(flags, dict):
        flags.update(models)
    record = {"run_mode": str(run_mode), "models": models}
    history = run_log.setdefault("avalai_model_config_history", [])
    if isinstance(history, list) and (not history or history[-1] != record):
        history.append(record)
    if config_uses_provider(config, "openrouter"):
        openrouter_models = active_openrouter_models(config)
        if isinstance(flags, dict):
            flags.update(openrouter_models)
        openrouter_record = {"run_mode": str(run_mode), "models": openrouter_models}
        openrouter_history = run_log.setdefault("openrouter_model_config_history", [])
        if isinstance(openrouter_history, list) and (not openrouter_history or openrouter_history[-1] != openrouter_record):
            openrouter_history.append(openrouter_record)


def record_worker_code_provenance(
    run_log: Dict[str, Any],
    config: Mapping[str, Any],
    run_mode: str,
) -> None:
    """Record which worker code produced new work, including accepted changes.

    The immutable manifest keeps the run's code identity.  When a session runs
    under ``DISTRIBUTED_ALLOW_WORKER_CODE_CHANGE`` with different worker code,
    each run log it touches records both fingerprints and the authorization.
    """
    runtime_fingerprint = config.get("_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT")
    if not runtime_fingerprint:
        return
    record: Dict[str, Any] = {
        "run_mode": str(run_mode),
        "runtime_code_fingerprint": str(runtime_fingerprint),
    }
    accepted_change = config.get("_DISTRIBUTED_WORKER_CODE_CHANGE")
    if isinstance(accepted_change, Mapping) and accepted_change:
        record["accepted_worker_code_change"] = dict(accepted_change)
    history = run_log.setdefault("worker_code_history", [])
    if isinstance(history, list) and (not history or history[-1] != record):
        history.append(record)


def _manifest_without_rotatable_models(
    manifest: Mapping[str, Any],
    *,
    remove_code_fingerprint: bool = False,
) -> Dict[str, Any]:
    """Remove only model-rotation fields and hashes derived from those fields."""
    normalized = copy.deepcopy(dict(manifest))
    normalized.pop("manifest_sha256", None)
    normalized.pop("scientific_config_sha256", None)
    if remove_code_fingerprint:
        normalized.pop("code_fingerprint", None)
    for experiment in normalized.get("experiments", []):
        if not isinstance(experiment, dict):
            continue
        experiment_config = experiment.get("config")
        if not isinstance(experiment_config, dict):
            continue
        # Manifests produced immediately after per-role reasoning settings were
        # introduced may contain explicit nulls.  Runtime treats those nulls
        # exactly like absent keys, so normalize only this narrow legacy case.
        for key in INHERITED_NONE_SCIENTIFIC_CONFIG_KEYS:
            if experiment_config.get(key) is None:
                experiment_config.pop(key, None)
        for key in MODEL_ROTATION_CONFIG_KEYS:
            experiment_config.pop(key, None)
    return normalized


def _manifest_model_changes(
    existing_manifest: Mapping[str, Any],
    expected_manifest: Mapping[str, Any],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    existing_by_name = {
        experiment.get("experiment_name"): experiment
        for experiment in existing_manifest.get("experiments", [])
        if isinstance(experiment, Mapping)
    }
    changes: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for expected_experiment in expected_manifest.get("experiments", []):
        if not isinstance(expected_experiment, Mapping):
            continue
        name = expected_experiment.get("experiment_name")
        existing_experiment = existing_by_name.get(name, {})
        existing_config = existing_experiment.get("config", {})
        expected_config = expected_experiment.get("config", {})
        experiment_changes: Dict[str, Dict[str, Any]] = {}
        for key in sorted(MODEL_ROTATION_CONFIG_KEYS):
            previous = existing_config.get(key) if isinstance(existing_config, Mapping) else None
            active = expected_config.get(key) if isinstance(expected_config, Mapping) else None
            if previous != active:
                experiment_changes[key] = {"original": previous, "active": active}
        if experiment_changes:
            changes[str(name)] = experiment_changes
    return changes


def validate_manifest_compatibility(
    existing_manifest: Mapping[str, Any],
    expected_manifest: Mapping[str, Any],
    *,
    allow_model_rotation: bool = False,
    allow_legacy_code_fingerprint: bool = False,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Validate identity while treating selected provider role models as runtime state.

    ``allow_model_rotation`` is retained for call-site compatibility, but model-name-only
    drift is always accepted.  The separate legacy-code-fingerprint bridge remains
    explicit because ignoring arbitrary source changes would weaken run identity.
    """
    validate_manifest_integrity(existing_manifest)
    validate_manifest_integrity(expected_manifest)
    if _canonical_json(existing_manifest) == _canonical_json(expected_manifest):
        return {}

    if (
        _canonical_json(_manifest_without_rotatable_models(
            existing_manifest,
            remove_code_fingerprint=allow_legacy_code_fingerprint,
        ))
        == _canonical_json(_manifest_without_rotatable_models(
            expected_manifest,
            remove_code_fingerprint=allow_legacy_code_fingerprint,
        ))
    ):
        changes = _manifest_model_changes(existing_manifest, expected_manifest)
        if changes:
            return changes

    changed = [
        key for key in (
            "run_id", "worker_count", "assignment_strategy", "code_fingerprint",
            "scientific_config_sha256", "dataset_sha256", "question_count",
        )
        if existing_manifest.get(key) != expected_manifest.get(key)
    ]
    changed_settings = _changed_config_keys(existing_manifest, expected_manifest)
    hint = ""
    if any(key == "EXEMPLAR_CORPUS" or key.startswith("CORPUS_FILTER_") for key in changed_settings):
        hint = (
            " The exemplar-corpus filter (CORPUS_FILTER_ENABLED, on by default) changes retrieval;"
            " set CONFIG['CORPUS_FILTER_ENABLED'] = False (and the original EXEMPLAR_CORPUS) to resume"
            " a run started without it."
        )
    reasoning_keys = [key for key in changed_settings if "REASONING_EFFORT" in key]
    if reasoning_keys:
        old_values = _config_values(existing_manifest, reasoning_keys)
        new_values = _config_values(expected_manifest, reasoning_keys)
        hint += (
            " The reasoning (thinking) setting changed: the existing work used "
            f"{old_values}, this invocation uses {new_values}. Thinking changes what the generator"
            " writes, so both cannot share one run; give this setting its own DISTRIBUTED_RUN_ID"
            " (e.g. append _think-off), or restore the old setting to continue the old run."
        )
    raise DistributedManifestMismatch(
        "Existing run manifest does not match this invocation"
        + (f" (changed: {', '.join(changed)})" if changed else "")
        + (f" (changed settings: {', '.join(changed_settings[:12])})" if changed_settings else "")
        + "."
        + hint
        + " Restore the original code and inputs/config, or choose a new DISTRIBUTED_RUN_ID."
    )


def _changed_config_keys(existing_manifest: Mapping[str, Any], expected_manifest: Mapping[str, Any]) -> List[str]:
    """Scientific setting names that differ between two manifests (any experiment)."""
    def configs(manifest: Mapping[str, Any]) -> Dict[Any, Mapping[str, Any]]:
        return {
            experiment.get("experiment_name"): experiment.get("config") or {}
            for experiment in manifest.get("experiments", []) if isinstance(experiment, Mapping)
        }
    old, new = configs(existing_manifest), configs(expected_manifest)
    keys = set()
    for name in set(old) | set(new):
        a, b = old.get(name, {}), new.get(name, {})
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            keys.update(key for key in set(a) | set(b) if a.get(key) != b.get(key))
    return sorted(str(key) for key in keys)


def _config_values(manifest: Mapping[str, Any], keys: List[str]) -> Dict[str, Any]:
    """The values of ``keys`` in a manifest's experiments (absent keys shown as None)."""
    values: Dict[str, Any] = {}
    for experiment in manifest.get("experiments", []):
        config = experiment.get("config") if isinstance(experiment, Mapping) else None
        if isinstance(config, Mapping):
            for key in keys:
                values.setdefault(key, config.get(key))
    return values


def resolve_code_fingerprint(project_root: os.PathLike[str] | str) -> str:
    """Combine Git HEAD (when available) with the actual Python source bytes."""
    root = Path(project_root).resolve()
    revision: Optional[str] = None
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        revision = result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass

    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        if any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in source.parts):
            continue
        relative = source.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    source_hash = digest.hexdigest()
    return f"git:{revision}:source:{source_hash}" if revision else f"source:{source_hash}"


def fingerprint_exemplar_data(exemplar_data: Optional[Mapping[str, Any]]) -> str:
    """Stream a stable identity for the retrieval corpus without serializing it."""
    digest = hashlib.sha256()
    if not exemplar_data:
        digest.update(b"null")
        return digest.hexdigest()
    for field in ("questions", "solutions"):
        values = exemplar_data.get(field, [])
        digest.update(field.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(str(len(values)).encode("ascii"))
        except TypeError:
            values = list(values)
            digest.update(str(len(values)).encode("ascii"))
        digest.update(b"\0")
        for value in values:
            encoded = str(value).encode("utf-8")
            digest.update(str(len(encoded)).encode("ascii"))
            digest.update(b":")
            digest.update(encoded)
            digest.update(b"\0")
    embeddings = exemplar_data.get("embeddings")
    shape = getattr(embeddings, "shape", None)
    digest.update(f"embedding_shape:{shape!r}".encode("utf-8"))
    return digest.hexdigest()


def build_run_manifest(
    config: Mapping[str, Any],
    experiment_configs: Sequence[Mapping[str, Any]],
    hard_questions: Sequence[str],
    hard_solutions: Optional[Sequence[Any]] = None,
    *,
    code_fingerprint: Optional[str] = None,
    exemplar_fingerprint: Optional[str] = None,
    project_root: Optional[os.PathLike[str] | str] = None,
) -> Dict[str, Any]:
    """Build the immutable manifest shared by every worker in a run."""
    run_id, _worker_id, worker_count = validate_distributed_config(config)
    if hard_solutions is not None and len(hard_solutions) != len(hard_questions):
        raise DistributedExecutionError(
            "hard_solutions must be None or have exactly the same length as hard_questions."
        )
    if not experiment_configs:
        raise DistributedExecutionError("At least one experiment config is required.")

    effective_experiments: List[Dict[str, Any]] = []
    names: set[str] = set()
    for overrides in experiment_configs:
        effective = dict(config)
        effective.update(dict(overrides))
        name = validate_experiment_name(effective.get("experiment_name"))
        if name in names:
            raise DistributedExecutionError(f"Duplicate experiment_name in distributed run: {name}")
        names.add(name)
        experiment_record = {
            "experiment_name": name,
            "config": sanitize_scientific_config(effective),
        }
        artifacts = {
            "run_log": f"{name}_run_log.json",
            "layer1_cache": (
                layer1_cache_filename(experiment_record)
                if effective.get("APPLY_LAYER1_BASE_EXECUTION", False)
                else None
            ),
        }
        indexed_outputs = indexed_output_artifacts(effective)
        if indexed_outputs:
            artifacts["indexed_outputs"] = indexed_outputs
        experiment_record["artifacts"] = artifacts
        effective_experiments.append(experiment_record)

    question_records: List[Dict[str, Any]] = []
    for index, question in enumerate(hard_questions):
        answer = None if hard_solutions is None else hard_solutions[index]
        question_records.append({
            "index": index,
            "worker_id": _assigned_worker_id(index, len(hard_questions), worker_count),
            "question_sha256": _sha256_text(str(question)),
            "answer_sha256": None if answer is None else _sha256_text(str(answer)),
        })

    if code_fingerprint is None:
        root = project_root or Path(__file__).resolve().parents[1]
        code_fingerprint = resolve_code_fingerprint(root)

    scientific_payload = {"experiments": effective_experiments}
    dataset_payload = {
        "question_count": len(question_records),
        "records": question_records,
    }
    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "worker_count": worker_count,
        "assignment_strategy": ASSIGNMENT_STRATEGY,
        "checkpoint_repository": {
            "repo_id": (
                f"{config.get('HF_HUB_USERNAME')}/{config.get('HF_HUB_REPO_NAME')}"
            ),
            "revision": str(config.get("DISTRIBUTED_HF_REVISION", "main")),
        },
        "code_fingerprint": str(code_fingerprint),
        "exemplar_sha256": str(exemplar_fingerprint or "not-provided"),
        "scientific_config_sha256": _sha256_json(scientific_payload),
        "dataset_sha256": _sha256_json(dataset_payload),
        "experiments": effective_experiments,
        "question_count": len(question_records),
        "questions": question_records,
    }
    manifest["manifest_sha256"] = _sha256_json(manifest)
    return manifest


def validate_manifest_integrity(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise DistributedManifestMismatch(
            f"Unsupported distributed manifest schema: {manifest.get('schema_version')}"
        )
    stored = manifest.get("manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    actual = _sha256_json(unsigned)
    if not stored or stored != actual:
        raise DistributedManifestMismatch("Manifest SHA-256 is missing or invalid.")
    questions = manifest.get("questions")
    if not isinstance(questions, list) or len(questions) != manifest.get("question_count"):
        raise DistributedManifestMismatch("Manifest question records are malformed.")
    worker_count = manifest.get("worker_count")
    if not isinstance(worker_count, int) or worker_count < 1:
        raise DistributedManifestMismatch("Manifest worker_count is invalid.")
    if manifest.get("assignment_strategy") != ASSIGNMENT_STRATEGY:
        raise DistributedManifestMismatch(
            f"Manifest assignment_strategy must be {ASSIGNMENT_STRATEGY!r}."
        )
    total_questions = len(questions)
    for expected_index, record in enumerate(questions):
        if record.get("index") != expected_index:
            raise DistributedManifestMismatch("Manifest question indices are not contiguous and ordered.")
        expected_worker_id = _assigned_worker_id(
            expected_index, total_questions, worker_count
        )
        if record.get("worker_id") != expected_worker_id:
            raise DistributedManifestMismatch(
                "Manifest assignment does not match contiguous balanced chunks."
            )
    experiments = manifest.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise DistributedManifestMismatch("Manifest experiments are missing or malformed.")
    experiment_names: set[str] = set()
    for experiment in experiments:
        if not isinstance(experiment, Mapping):
            raise DistributedManifestMismatch("Manifest contains a malformed experiment record.")
        try:
            name = validate_experiment_name(experiment.get("experiment_name"))
        except DistributedExecutionError as exc:
            raise DistributedManifestMismatch(str(exc)) from exc
        if name in experiment_names:
            raise DistributedManifestMismatch(f"Manifest repeats experiment_name {name}.")
        experiment_names.add(name)
        expected_artifacts = {
            "run_log": f"{name}_run_log.json",
            "layer1_cache": (
                layer1_cache_filename(experiment)
                if experiment.get("config", {}).get("APPLY_LAYER1_BASE_EXECUTION", False)
                else None
            ),
        }
        indexed_outputs = indexed_output_artifacts(experiment.get("config", {}))
        if indexed_outputs:
            expected_artifacts["indexed_outputs"] = indexed_outputs
        if experiment.get("artifacts") != expected_artifacts:
            raise DistributedManifestMismatch(
                f"Manifest artifact names are invalid for experiment {name}."
            )


def write_or_validate_manifest(
    path: os.PathLike[str] | str,
    expected_manifest: Mapping[str, Any],
    *,
    allow_model_rotation: bool = False,
) -> Path:
    """Create a local manifest once, or reject any unauthorized difference."""
    validate_manifest_integrity(expected_manifest)
    destination = Path(path)
    if destination.exists():
        existing = _load_json(destination)
        validate_manifest_compatibility(
            existing,
            expected_manifest,
            allow_model_rotation=allow_model_rotation,
        )
        return destination
    return _atomic_write_json(destination, dict(expected_manifest))


def configure_worker_paths(config: Dict[str, Any]) -> Dict[str, str]:
    """Set isolated worker paths without duplicating shared data/model assets."""
    run_id, worker_id, _worker_count = validate_distributed_config(config)
    base_output = Path(str(config.get("BASE_OUTPUT_DIR") or ".")).resolve()
    run_root = base_output / "distributed_runs" / run_id
    worker_root = run_root / "workers" / worker_directory_name(worker_id)
    results_dir = worker_root / "results"
    logs_dir = worker_root / "logs"
    outputs_dir = worker_root / "outputs"
    for directory in (results_dir, logs_dir, outputs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    config.update({
        "RESULTS_DIR": str(results_dir),
        "LAYER1_CACHE_DIR": str(results_dir),
        "LOGS_DIR": str(logs_dir),
        "OUTPUTS_DIR": str(outputs_dir),
        "_DISTRIBUTED_RUN_ROOT": str(run_root),
        "_DISTRIBUTED_WORKER_ROOT": str(worker_root),
        "_DISTRIBUTED_MANIFEST_PATH": str(run_root / "manifest.json"),
        "_DISTRIBUTED_WORKER_STATUS_PATH": str(worker_root / "status.json"),
    })
    return {
        "run_root": str(run_root),
        "worker_root": str(worker_root),
        "manifest_path": str(run_root / "manifest.json"),
        "status_path": str(worker_root / "status.json"),
    }


def start_worker_session(config: Dict[str, Any]) -> None:
    """Install one shared soft cutoff for every batch coordinator this session."""
    now = time.monotonic()
    origin = float(config.get("DISTRIBUTED_SESSION_ORIGIN_MONOTONIC", now))
    if origin <= 0 or origin > now:
        raise DistributedExecutionError(
            "DISTRIBUTED_SESSION_ORIGIN_MONOTONIC must be a prior monotonic timestamp."
        )
    stop_hours = float(config.get("DISTRIBUTED_SESSION_STOP_NEW_BATCH_HOURS", 11.0))
    api_hours = float(config.get("DISTRIBUTED_SESSION_API_DEADLINE_HOURS", 11.75))
    if stop_hours <= 0:
        raise DistributedExecutionError("DISTRIBUTED_SESSION_STOP_NEW_BATCH_HOURS must be > 0.")
    if api_hours < stop_hours:
        raise DistributedExecutionError(
            "DISTRIBUTED_SESSION_API_DEADLINE_HOURS must be >= the stop-new-batch cutoff."
        )
    config["_DISTRIBUTED_SESSION_ID"] = uuid.uuid4().hex
    config["_DISTRIBUTED_SESSION_STARTED_AT"] = _utc_now()
    config["_DISTRIBUTED_SESSION_STARTED_MONOTONIC"] = origin
    config["_DISTRIBUTED_STOP_NEW_BATCH_MONOTONIC"] = origin + stop_hours * 3600.0
    config["_DISTRIBUTED_API_DEADLINE_MONOTONIC"] = origin + api_hours * 3600.0
    config["_DISTRIBUTED_TIME_LIMIT_REACHED"] = False


def stop_new_batches_due(config: Mapping[str, Any], now: Optional[float] = None) -> bool:
    deadline = config.get("_DISTRIBUTED_STOP_NEW_BATCH_MONOTONIC")
    return bool(
        distributed_enabled(config)
        and deadline is not None
        and (time.monotonic() if now is None else now) >= float(deadline)
    )


def api_deadline_due(config: Mapping[str, Any], now: Optional[float] = None) -> bool:
    deadline = config.get("_DISTRIBUTED_API_DEADLINE_MONOTONIC")
    return bool(
        distributed_enabled(config)
        and deadline is not None
        and (time.monotonic() if now is None else now) >= float(deadline)
    )


def remaining_api_seconds(config: Mapping[str, Any], now: Optional[float] = None) -> Optional[float]:
    deadline = config.get("_DISTRIBUTED_API_DEADLINE_MONOTONIC")
    if not distributed_enabled(config) or deadline is None:
        return None
    current = time.monotonic() if now is None else now
    return max(0.0, float(deadline) - current)


def worker_question_records(manifest: Mapping[str, Any], worker_id: int) -> List[Mapping[str, Any]]:
    validate_manifest_integrity(manifest)
    return [record for record in manifest["questions"] if record["worker_id"] == worker_id]


def _run_log_index(log: Mapping[str, Any]) -> Optional[int]:
    try:
        return int(log.get("target_query_original_hard_list_idx"))
    except (TypeError, ValueError):
        return None


def layer1_state_complete(state: Any) -> bool:
    if not isinstance(state, Mapping):
        return False
    statuses = state.get("step_statuses")
    statuses_complete = (
        isinstance(statuses, Mapping)
        and bool(statuses)
        # SKIPPED = a step switched off by configuration (LAYER1_CROSS_EVALUATION_ENABLED=False).
        and all(str(value).upper() in ("SUCCESS", "SKIPPED") for value in statuses.values())
    )
    metadata = state.get("metadata")
    last_step_complete = isinstance(metadata, Mapping) and metadata.get("last_completed_step") == 4
    overall = str(state.get("overall_status", "")).upper() == "SUCCESS"
    # Current Layer-1 states write all three signals together.  Requiring them
    # prevents a partially populated state from being accepted because one
    # optimistic/advisory field happened to say success.
    return statuses_complete and last_step_complete and overall


def run_log_successful(log: Mapping[str, Any], require_layer1: bool = False) -> bool:
    if str(log.get("pipeline_status", "")).upper() != "SUCCESS":
        return False
    if require_layer1 and not layer1_state_complete(log.get("layer1_base_execution_state")):
        return False
    # A run that continues past grouping takes pipeline_status from the standard
    # pipeline, so its grouping state must report success itself.
    grouping_state = log.get("layer1_grouping_state")
    if "layer1_grouping_state" in log and not (
        isinstance(grouping_state, Mapping)
        and str(grouping_state.get("overall_status", "")).upper() == "SUCCESS"
    ):
        return False
    return True


def validate_worker_run_logs(
    logs: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    worker_id: int,
    *,
    allow_identical_duplicates: bool = False,
) -> Dict[int, Mapping[str, Any]]:
    """Reject another worker's indices or a changed question in a checkpoint."""
    records = {record["index"]: record for record in worker_question_records(manifest, worker_id)}
    validated: Dict[int, Mapping[str, Any]] = {}
    for log in logs:
        if not isinstance(log, Mapping):
            raise DistributedExecutionError("Worker run log contains a non-object entry.")
        index = _run_log_index(log)
        if index is None:
            raise DistributedExecutionError("Worker run log contains an entry without a valid global index.")
        if index not in records:
            raise DistributedExecutionError(
                f"Worker {worker_id} checkpoint contains unassigned question index {index}."
            )
        question_text = log.get("target_query_text")
        if not isinstance(question_text, str) or _sha256_text(question_text) != records[index]["question_sha256"]:
            raise DistributedExecutionError(
                f"Worker {worker_id} checkpoint question hash mismatch at global index {index}."
            )
        if index in validated:
            if allow_identical_duplicates and _canonical_json(validated[index]) == _canonical_json(log):
                continue
            raise DistributedExecutionError(f"Conflicting duplicate run-log entry for index {index}.")
        validated[index] = log
    return validated


def pending_indices_for_worker(
    logs: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    worker_id: int,
    *,
    require_layer1: bool,
) -> List[int]:
    validated = validate_worker_run_logs(logs, manifest, worker_id)
    return [
        record["index"] for record in worker_question_records(manifest, worker_id)
        if not run_log_successful(validated.get(record["index"], {}), require_layer1=require_layer1)
    ]


def write_worker_status(
    config: Mapping[str, Any],
    state: str,
    *,
    manifest: Mapping[str, Any],
    experiment_progress: Optional[Mapping[str, Any]] = None,
    message: Optional[str] = None,
) -> Path:
    run_id, worker_id, worker_count = validate_distributed_config(config)
    normalized_state = str(state).upper()
    allowed = {"RUNNING", "PAUSED_TIME_LIMIT", "COMPLETE", "INCOMPLETE", "SYNC_ERROR"}
    if normalized_state not in allowed:
        raise DistributedExecutionError(f"Unknown worker state: {state}")
    payload: Dict[str, Any] = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_id,
        "worker_id": worker_id,
        "worker_count": worker_count,
        "manifest_sha256": manifest["manifest_sha256"],
        "state": normalized_state,
        "session_id": config.get("_DISTRIBUTED_SESSION_ID"),
        "session_started_at": config.get("_DISTRIBUTED_SESSION_STARTED_AT"),
        "updated_at": _utc_now(),
        "assigned_indices": assigned_indices(manifest["question_count"], worker_id, worker_count),
        "experiments": dict(experiment_progress or {}),
    }
    payload["model_rotation"] = {
        "enabled": True,
        "active_avalai_models": active_avalai_models(config),
        "active_openrouter_models": active_openrouter_models(config)
        if config_uses_provider(config, "openrouter") else {},
        "runtime_code_fingerprint": config.get("_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"),
    }
    accepted_code_change = config.get("_DISTRIBUTED_WORKER_CODE_CHANGE")
    payload["worker_code"] = {
        "manifest_code_fingerprint": manifest.get("code_fingerprint"),
        "runtime_code_fingerprint": config.get("_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"),
        "accepted_change": (
            dict(accepted_code_change)
            if isinstance(accepted_code_change, Mapping) and accepted_code_change
            else None
        ),
    }
    if message:
        payload["message"] = str(message)
    status_path = config.get("_DISTRIBUTED_WORKER_STATUS_PATH")
    if not status_path:
        raise DistributedExecutionError("Worker status path is not configured.")
    return _atomic_write_json(str(status_path), payload)


def layer1_cache_filename(experiment: Mapping[str, Any]) -> str:
    config = experiment.get("config", experiment)
    name = str(experiment.get("experiment_name") or config.get("experiment_name") or "default_experiment")
    safe_name = name.replace("/", "_").replace("\\", "_").replace(" ", "_")
    top_k = int(config.get("TOP_N_CANDIDATES_RETRIEVAL", 5))
    candidates = config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
    if candidates is None:
        candidates = config.get("LAYER1_N_CANDIDATES")
    if candidates is None:
        candidates = top_k
    zero_shot = int(config.get("LAYER1_ZERO_SHOT_CANDIDATES_N", 0))
    return f"layer1_cache_k{top_k}_n{int(candidates)}_z{zero_shot}_{safe_name}.json"


def validate_worker_layer1_cache(
    cache: Mapping[str, Any],
    manifest: Mapping[str, Any],
    worker_id: int,
    *,
    require_complete: bool = False,
) -> Dict[str, Any]:
    queries = cache.get("queries")
    if not isinstance(cache.get("metadata"), Mapping) or not isinstance(queries, Mapping):
        raise DistributedMergeError(f"Worker {worker_id} has a malformed Layer-1 cache shard.")
    expected = {record["index"]: record for record in worker_question_records(manifest, worker_id)}
    normalized: Dict[str, Any] = {}
    for key, state in queries.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise DistributedMergeError(f"Worker {worker_id} cache has invalid query key {key!r}.") from exc
        if index not in expected:
            raise DistributedMergeError(
                f"Worker {worker_id} Layer-1 cache contains unassigned index {index}."
            )
        if require_complete and not layer1_state_complete(state):
            raise DistributedMergeError(
                f"Worker {worker_id} Layer-1 cache is incomplete at index {index}."
            )
        query_data = state.get("target_query_data", {}) if isinstance(state, Mapping) else {}
        query_text = query_data.get("query_text") if isinstance(query_data, Mapping) else None
        metadata = state.get("metadata", {}) if isinstance(state, Mapping) else {}
        if query_data.get("query_index") != index or metadata.get("query_index") != index:
            raise DistributedMergeError(
                f"Worker {worker_id} Layer-1 nested query index mismatch at index {index}."
            )
        if not isinstance(query_text, str) or _sha256_text(query_text) != expected[index]["question_sha256"]:
            raise DistributedMergeError(
                f"Worker {worker_id} Layer-1 question hash mismatch at index {index}."
            )
        expected_answer_hash = expected[index].get("answer_sha256")
        if expected_answer_hash is not None:
            ground_truth = query_data.get("ground_truth_answer")
            if _sha256_text(str(ground_truth)) != expected_answer_hash:
                raise DistributedMergeError(
                    f"Worker {worker_id} Layer-1 ground-truth hash mismatch at index {index}."
                )
        normalized[str(index)] = state
    missing = sorted(set(expected) - {int(key) for key in normalized})
    if require_complete and missing:
        raise DistributedMergeError(
            f"Worker {worker_id} Layer-1 cache is missing assigned indices: {missing[:20]}"
        )
    return normalized


def _indexed_output_entry_index(
    entry: Mapping[str, Any], index_path: Sequence[str], filename: str
) -> int:
    value: Any = entry
    for key in index_path:
        if not isinstance(value, Mapping) or key not in value:
            raise DistributedMergeError(
                f"Indexed output {filename} contains an entry without "
                f"{'.'.join(index_path)}."
            )
        value = value[key]
    if isinstance(value, bool):
        raise DistributedMergeError(
            f"Indexed output {filename} contains a boolean global index."
        )
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise DistributedMergeError(
            f"Indexed output {filename} contains an invalid global index: {value!r}."
        ) from exc


MERGE_SCHEMA_VERSION = 2
"""2: the marker records each worker's status hash (reuse check); outputs are streamed."""


def release_freed_memory() -> None:
    """Collect garbage and hand freed heap pages back to the OS.

    glibc keeps the pages of a freed multi-GB JSON parse inside the process;
    ``malloc_trim`` returns them (Linux/Kaggle only, a no-op elsewhere).
    """
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _close_synced(handle: Any) -> None:
    handle.flush()
    os.fsync(handle.fileno())
    handle.close()


class _JsonArrayStream:
    """Write a JSON list one item at a time.

    The bytes equal ``_atomic_write_json(path, items)``, but only one item is
    serialized at a time, so a merge never holds the merged list in memory.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.count = 0
        self._handle = path.open("w", encoding="utf-8")
        self._handle.write("[")

    def add(self, value: Any) -> None:
        text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
        self._handle.write(("," if self.count else "") + "\n  " + text.replace("\n", "\n  "))
        self.count += 1

    def close(self) -> None:
        self._handle.write("\n]" if self.count else "]")
        _close_synced(self._handle)

    def abort(self) -> None:
        if not self._handle.closed:
            self._handle.close()


class _Layer1CacheStream:
    """Write a ``{"metadata": ..., "queries": {...}}`` cache one query at a time.

    Same JSON as ``_atomic_write_json`` with ``indent=2, sort_keys=True``,
    except that queries stay in numeric index order (0, 1, 2, ..., 10) instead
    of string order (0, 1, 10, ..., 2); the parsed content is identical.
    """

    def __init__(self, path: Path, metadata_fields: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.count = 0
        self._fields = dict(metadata_fields)
        self._handle: Any = None

    def start(self, worker_metadata: Mapping[str, Any]) -> None:
        """Write the header from the first worker cache's metadata (once)."""
        if self._handle is not None:
            return
        metadata = dict(worker_metadata)
        metadata.update(self._fields)
        text = json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True)
        self._handle = self.path.open("w", encoding="utf-8")
        self._handle.write('{\n  "metadata": ' + text.replace("\n", "\n  ") + ',\n  "queries": {')

    def add(self, key: str, state: Any) -> None:
        text = json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True)
        self._handle.write(
            ("," if self.count else "") + "\n    " + json.dumps(key, ensure_ascii=False)
            + ": " + text.replace("\n", "\n    ")
        )
        self.count += 1

    def close(self) -> None:
        self.start({})
        self._handle.write(("\n  }" if self.count else "}") + "\n}")
        _close_synced(self._handle)

    def abort(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()


def _indexed_output_specs(experiment: Mapping[str, Any]) -> List[Tuple[str, List[str]]]:
    name = experiment["experiment_name"]
    specs = experiment.get("artifacts", {}).get("indexed_outputs", [])
    if not isinstance(specs, list):
        raise DistributedMergeError(f"Manifest indexed outputs for {name} are malformed.")
    normalized: List[Tuple[str, List[str]]] = []
    for spec in specs:
        if not isinstance(spec, Mapping):
            raise DistributedMergeError(f"Manifest indexed output for {name} is malformed.")
        filename = _result_json_filename(spec.get("filename"), f"manifest artifact for {name}")
        index_path = spec.get("index_path")
        if (
            not isinstance(index_path, list)
            or not index_path
            or any(not isinstance(key, str) or not key for key in index_path)
        ):
            raise DistributedMergeError(f"Manifest index path for {name}/{filename} is malformed.")
        normalized.append((filename, index_path))
    return normalized


def merge_input_files(manifest: Mapping[str, Any]) -> List[str]:
    """Worker-relative files the merge reads from every worker, besides ``status.json``.

    Everything else in a worker folder (console logs, answer bank, journals)
    is never read by the merge, so a finalizer downloads only these.
    """
    files: List[str] = []
    for experiment in manifest["experiments"]:
        name = experiment["experiment_name"]
        files.append(f"results/{name}_run_log.json")
        files.extend(f"results/{filename}" for filename, _ in _indexed_output_specs(experiment))
        if experiment["config"].get("APPLY_LAYER1_BASE_EXECUTION", False):
            files.append(f"results/{layer1_cache_filename(experiment)}")
    return list(dict.fromkeys(files))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_marker_matches(run_root: os.PathLike[str] | str, marker: Any) -> bool:
    """True when ``marker`` is a complete merge of exactly the local worker statuses.

    A worker that was re-run after the merge rewrites its ``status.json``, so
    its hash no longer matches and the run is merged again.
    """
    root = Path(run_root).resolve()
    if not isinstance(marker, Mapping):
        return False
    try:
        manifest = _load_json(root / "manifest.json")
        validate_manifest_integrity(manifest)
    except (OSError, ValueError, DistributedManifestMismatch):
        return False
    if (
        marker.get("state") != "COMPLETE"
        or marker.get("merge_schema") != MERGE_SCHEMA_VERSION
        or marker.get("run_id") != manifest["run_id"]
        or marker.get("manifest_sha256") != manifest["manifest_sha256"]
    ):
        return False
    recorded = marker.get("worker_status_sha256")
    if not isinstance(recorded, Mapping) or len(recorded) != int(manifest["worker_count"]):
        return False
    for worker_id in range(int(manifest["worker_count"])):
        status_path = root / "workers" / worker_directory_name(worker_id) / "status.json"
        if not status_path.is_file() or recorded.get(str(worker_id)) != _file_sha256(status_path):
            return False
    return True


def merge_distributed_run(
    run_root: os.PathLike[str] | str,
    *,
    output_dir: Optional[os.PathLike[str] | str] = None,
    fetch_worker: Optional[Any] = None,
    release_worker: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate every shard, then publish legacy-compatible merged artifacts.

    Workers are processed one at a time: ``fetch_worker(worker_id, worker_root,
    relative_files)`` may download a worker's files first and
    ``release_worker(worker_id, worker_root)`` may delete them afterwards.
    Each worker file is parsed, checked and appended to a staging file, then
    dropped, so RAM holds one worker file at a time (not the whole run) and
    disk holds the merged output plus one worker shard.

    Nothing in the canonical merged directory changes before every shard has
    passed validation; ``MERGE_COMPLETE.json`` is written last and consumers
    must require it.
    """
    import shutil

    root = Path(run_root).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise DistributedMergeError(f"Missing distributed manifest: {manifest_path}")
    manifest = _load_json(manifest_path)
    validate_manifest_integrity(manifest)
    worker_count = int(manifest["worker_count"])
    total_questions = int(manifest["question_count"])
    destination = Path(output_dir).resolve() if output_dir else root / "merged"

    statuses: Dict[int, Mapping[str, Any]] = {}
    status_hashes: Dict[str, str] = {}
    incomplete: List[str] = []
    for worker_id in range(worker_count):
        worker_root = root / "workers" / worker_directory_name(worker_id)
        status_path = worker_root / "status.json"
        if not status_path.exists():
            incomplete.append(f"worker {worker_id}: missing status")
            continue
        status = _load_json(status_path)
        statuses[worker_id] = status
        status_hashes[str(worker_id)] = _file_sha256(status_path)
        if status.get("run_id") != manifest["run_id"]:
            incomplete.append(f"worker {worker_id}: run_id mismatch")
        elif status.get("worker_id") != worker_id or status.get("worker_count") != worker_count:
            incomplete.append(f"worker {worker_id}: identity mismatch")
        elif status.get("manifest_sha256") != manifest["manifest_sha256"]:
            incomplete.append(f"worker {worker_id}: manifest mismatch")
        elif status.get("assigned_indices") != assigned_indices(
            total_questions, worker_id, worker_count
        ):
            incomplete.append(f"worker {worker_id}: assigned-index list mismatch")
        elif status.get("state") != "COMPLETE":
            incomplete.append(f"worker {worker_id}: state={status.get('state', 'UNKNOWN')}")
    if incomplete:
        raise DistributedMergeError(
            "Distributed run is not mergeable; " + "; ".join(incomplete)
        )

    # Every output is planned (and its spec validated) before any shard is read.
    plans: List[Dict[str, Any]] = []
    output_names: List[str] = []
    for experiment in manifest["experiments"]:
        name = experiment["experiment_name"]
        require_layer1 = bool(experiment["config"].get("APPLY_LAYER1_BASE_EXECUTION", False))
        specs = _indexed_output_specs(experiment)
        names = [f"{name}_run_log.json"] + [filename for filename, _ in specs]
        if require_layer1:
            names.append(layer1_cache_filename(experiment))
        for output_name in names:
            if output_name in output_names:
                raise DistributedMergeError(
                    f"Multiple experiments publish the same merged artifact: {output_name}."
                )
            output_names.append(output_name)
        plans.append({
            "experiment": experiment, "name": name, "require_layer1": require_layer1,
            "specs": specs, "duplicates": 0,
        })
    input_files = merge_input_files(manifest)

    staging = destination.parent / f".{destination.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    streams: List[Any] = []
    merged_at = _utc_now()
    try:
        for plan in plans:
            name = plan["name"]
            plan["run_log"] = _JsonArrayStream(staging / "results" / f"{name}_run_log.json")
            streams.append(plan["run_log"])
            plan["indexed"] = {}
            plan["last_indexed"] = {}
            for filename, _ in plan["specs"]:
                plan["indexed"][filename] = _JsonArrayStream(staging / "results" / filename)
                plan["last_indexed"][filename] = -1
                streams.append(plan["indexed"][filename])
            plan["cache"] = None
            if plan["require_layer1"]:
                plan["cache"] = _Layer1CacheStream(
                    staging / "results" / layer1_cache_filename(plan["experiment"]),
                    {
                        "experiment_name": name,
                        "total_queries": total_questions,
                        "completed_queries": list(range(total_questions)),
                        "queries_in_progress": [],
                        "distributed_run_id": manifest["run_id"],
                        "distributed_manifest_sha256": manifest["manifest_sha256"],
                        "distributed_worker_count": worker_count,
                        "merged_at": merged_at,
                    },
                )
                streams.append(plan["cache"])

        for worker_id in range(worker_count):
            worker_root = root / "workers" / worker_directory_name(worker_id)
            if fetch_worker is not None:
                fetch_worker(worker_id, worker_root, list(input_files))
            worker_results = worker_root / "results"
            expected_worker_indices = set(assigned_indices(total_questions, worker_id, worker_count))
            for plan in plans:
                name = plan["name"]
                log_path = worker_results / f"{name}_run_log.json"
                if not log_path.exists():
                    raise DistributedMergeError(f"Worker {worker_id} is missing run log for {name}.")
                logs = _load_json(log_path)
                if not isinstance(logs, list):
                    raise DistributedMergeError(f"Worker {worker_id} run log for {name} is not a list.")
                try:
                    validated_logs = validate_worker_run_logs(
                        logs, manifest, worker_id, allow_identical_duplicates=True
                    )
                except DistributedExecutionError as exc:
                    raise DistributedMergeError(str(exc)) from exc
                plan["duplicates"] += len(logs) - len(validated_logs)
                del logs
                if set(validated_logs) != expected_worker_indices:
                    missing = sorted(expected_worker_indices - set(validated_logs))
                    raise DistributedMergeError(
                        f"Worker {worker_id} run log for {name} is missing indices: {missing[:20]}"
                    )
                for index in sorted(validated_logs):
                    if not run_log_successful(validated_logs[index], require_layer1=plan["require_layer1"]):
                        raise DistributedMergeError(
                            f"Worker {worker_id} has a non-successful result for {name}, index {index}."
                        )
                # Assignment is contiguous by worker id, so appending each
                # worker's sorted entries yields global numeric order.
                for index in sorted(validated_logs):
                    plan["run_log"].add(validated_logs[index])
                del validated_logs

                for filename, index_path in plan["specs"]:
                    artifact_path = worker_results / filename
                    if not artifact_path.exists():
                        if expected_worker_indices:
                            raise DistributedMergeError(
                                f"Worker {worker_id} is missing indexed output for "
                                f"{name}: {filename}"
                            )
                        entries = []
                    else:
                        entries = _load_json(artifact_path)
                    if not isinstance(entries, list):
                        raise DistributedMergeError(
                            f"Worker {worker_id} indexed output {filename} is not a list."
                        )
                    output_by_index: Dict[int, Mapping[str, Any]] = {}
                    for entry in entries:
                        if not isinstance(entry, Mapping):
                            raise DistributedMergeError(
                                f"Worker {worker_id} indexed output {filename} contains "
                                "a non-object entry."
                            )
                        index = _indexed_output_entry_index(entry, index_path, filename)
                        if index not in expected_worker_indices:
                            raise DistributedMergeError(
                                f"Worker {worker_id} indexed output {filename} contains "
                                f"unassigned index {index}."
                            )
                        if index in output_by_index:
                            if _canonical_json(output_by_index[index]) != _canonical_json(entry):
                                raise DistributedMergeError(
                                    f"Conflicting indexed-output duplicate {index} in {filename}."
                                )
                            plan["duplicates"] += 1
                        else:
                            output_by_index[index] = entry
                    del entries
                    for index in sorted(output_by_index):
                        if index <= plan["last_indexed"][filename]:
                            raise DistributedMergeError(
                                f"Indexed output {filename} is out of global order at {index}."
                            )
                        plan["indexed"][filename].add(output_by_index[index])
                        plan["last_indexed"][filename] = index
                    del output_by_index

                if plan["require_layer1"]:
                    cache_path = worker_results / layer1_cache_filename(plan["experiment"])
                    if not expected_worker_indices and not cache_path.exists():
                        continue
                    if not cache_path.exists():
                        raise DistributedMergeError(
                            f"Worker {worker_id} is missing Layer-1 cache for {name}: {cache_path.name}"
                        )
                    cache = _load_json(cache_path)
                    normalized_queries = validate_worker_layer1_cache(
                        cache, manifest, worker_id, require_complete=True
                    )
                    plan["cache"].start(cache["metadata"])
                    del cache
                    for key in sorted(normalized_queries, key=int):
                        plan["cache"].add(key, normalized_queries[key])
                    del normalized_queries
            if release_worker is not None:
                release_worker(worker_id, worker_root)
            release_freed_memory()

        for stream in streams:
            stream.close()
        for plan in plans:
            if plan["run_log"].count != total_questions:
                raise DistributedMergeError(
                    f"Merged run log for {plan['name']} does not cover every global index."
                )
            if plan["cache"] is not None and plan["cache"].count != total_questions:
                raise DistributedMergeError(
                    f"Merged Layer-1 cache for {plan['name']} has a gap or extra index."
                )

        # Nothing above this line mutates the canonical merged directory.
        # The old marker goes first, so a crash while publishing never leaves
        # a marker beside a half-replaced set of outputs.
        old_marker = destination / "MERGE_COMPLETE.json"
        if old_marker.exists():
            old_marker.unlink()
        for output_name in output_names:
            target = destination / "results" / output_name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / "results" / output_name, target)
    except BaseException:
        for stream in streams:
            try:
                stream.abort()
            except Exception:
                pass
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    completion = {
        "schema_version": 1,
        "merge_schema": MERGE_SCHEMA_VERSION,
        "state": "COMPLETE",
        "run_id": manifest["run_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "worker_count": worker_count,
        "question_count": total_questions,
        "experiments": [experiment["experiment_name"] for experiment in manifest["experiments"]],
        "identical_duplicate_recoveries": {plan["name"]: plan["duplicates"] for plan in plans},
        "worker_status_sha256": status_hashes,
        "completed_at": _utc_now(),
        "output_files": sorted(f"results/{output_name}" for output_name in output_names),
    }
    marker = _atomic_write_json(destination / "MERGE_COMPLETE.json", completion)
    return {"manifest": manifest, "completion": completion, "marker_path": str(marker)}


__all__ = [
    "ASSIGNMENT_STRATEGY", "MODEL_ROTATION_CONFIG_KEYS", "DistributedExecutionError", "DistributedManifestMismatch",
    "active_avalai_models", "active_openrouter_models", "apply_distributed_run_log_contract",
    "indexed_output_artifacts", "record_avalai_model_provenance", "record_worker_code_provenance",
    "DistributedMergeError", "api_deadline_due", "assigned_indices", "build_run_manifest",
    "configure_worker_paths", "distributed_enabled", "fingerprint_exemplar_data", "layer1_cache_filename",
    "layer1_state_complete", "merge_distributed_run", "merge_input_files",
    "merge_marker_matches", "pending_indices_for_worker", "release_freed_memory",
    "remaining_api_seconds", "resolve_code_fingerprint", "run_log_successful",
    "sanitize_scientific_config", "start_worker_session", "stop_new_batches_due",
    "validate_distributed_config", "validate_experiment_name", "validate_manifest_compatibility", "validate_manifest_integrity",
    "validate_worker_layer1_cache", "validate_worker_run_logs",
    "worker_directory_name", "worker_question_records", "write_or_validate_manifest",
    "write_worker_status",
]
