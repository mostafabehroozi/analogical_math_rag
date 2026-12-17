# src/orchestration.py

"""
Orchestration module for the Analogical Reasoning RAG project.
This module chains together the individual steps from `pipeline_steps.py` to
run the full RAG pipeline.
It manages running experiments for multiple queries
and configurations, and handles the saving and loading of results for
pausing and resuming.
This version is updated to be API provider-agnostic and to handle detailed
error states from the pipeline steps.
It logs partial progress when failures
occur, preventing data loss and enabling targeted retries.
MODIFIED: This version now supports a deferred execution mode via the
`DEFER_SOLVE_STEP` config flag.
When enabled, it runs all intermediate steps
(retrieve and adapt) for all queries first, then runs the final solve
step for all queries in a second phase.
REWRITTEN: The `run_experiments` function now implements a global, cross-experiment
deferred execution.
If ANY experiment has `DEFER_SOLVE_STEP` set to True, the
entire run switches to a two-phase model:
1. Phase 1: All intermediate steps for ALL experiments are completed.
2. Phase 2: All final solving steps for ALL experiments are completed.
This optimizes API usage by batching all expensive 'solve' calls together.
PERFORMANCE FIX: The call to the `retrieve` function has been updated to pass
a pre-computed hash map, enabling O(1) self-match detection and resolving a
major performance bottleneck.
NEW FEATURE: Added `APPLY_FULL_PIPELINE_RETRY`. If True, the entire pipeline
(Retrieval -> Adaptation -> Solving) is re-run N times, rather than
just retrying the final Solver step N times.
NEW FEATURE: Added Pipeline Simplification.
- Workflow A: Simplification of Retrieved Samples (replaces standard adaptation).
- Workflow B: Simplification of Main Question (alters solving strategy).
NEW FEATURE: Multi-Strategy Branching (Mirroring).
- Supports branching the pipeline after Mirroring to evaluate "Base" vs "Redundancy"
  filtering strategies in parallel.
NEW FEATURE: High-Resolution Execution Tracing.
- Collects granular prompt/response logs from all steps and aggregates them
  into a master `execution_trace` list.
ARCHITECTURAL REFACTOR: "Acquire-Optimize-Fork".
- Implements a strict bifurcation between Benchmarking (Track A) and Validation (Track B)
  when MIRROR_AS_EVALUATOR is active.
"""

import copy
import functools
import logging
from tqdm import tqdm
import os
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
from src.context_logger import tprint
from src.benchmark_data import benchmark_name_for_target_index
from src.api_batching import (
    BATCHING_SOURCE_KEY, BatchSettings, batch_refusals, batching_enabled, batching_setting,
    validate_batching_setting,
)
from src.api_manager import (
    SUPPORTED_API_PROVIDERS, attach_provider_pools, bind_api_managers, model_name_for,
    validate_kaggle_reasoning,
)
from src.api_routing import (
    config_uses_provider, is_pool, pool_spec, role_provider, validate_scoped_settings,
)
from src.distributed_code_compatibility import (
    WORKER_CODE_CHANGE_STATE_KEY,
    accept_worker_code_change,
    diagnose_worker_code_compatibility,
    worker_code_change_hint,
)


from src.pipeline_steps import (
    retrieve, adapt, solve,
    solve_with_analogical_consistency, 
    simplify_retrieved_samples,
    solve_via_main_simplification,
    optimize_demonstrations_via_mirroring,
    apply_mirror_reranking,
    reverse_transform_and_solve,
    select_best_transformations
)

from src.layer1_base_execution import (
    run_layer1_base_execution, 
    _save_cached_state, 
    _save_cached_states_batch,
    _get_cache_filename, 
    _get_cache_path
)
from src.layer1_grouping import run_layer1_grouping, summarize_main_question_ccs
from src.layer2_integration import run_layer2_complete_pipeline

from src.utils import save_json, save_json_atomic, load_json
from src.corpus_filter import (
    CORPUS_CONFIG_KEYS,
    attach_corpus_filter,
    check_saved_logs,
    corpus_signature,
    hidden_target_positions,
    signature_of_exemplar_data,
)
from src.hf_sync import (
    DistributedSyncError,
    download_distributed_merged_results,
    download_distributed_run_for_merge,
    download_distributed_worker_files,
    ensure_distributed_manifest,
    initialize_workspace,
    periodic_sync_check,
    remote_distributed_worker_state,
    verify_distributed_worker_uploaded,
    periodic_batch_sync_check,
    sync_distributed_merged_results,
    sync_workspace_to_hub,
)
from src.batching import BatchCoordinator, QuestionWorkItem, QuestionResult
from src.distributed_execution import (
    DistributedExecutionError,
    assigned_indices,
    build_run_manifest,
    configure_worker_paths,
    distributed_enabled,
    fingerprint_exemplar_data,
    indexed_output_artifacts,
    layer1_state_complete,
    merge_distributed_run,
    merge_input_files,
    merge_marker_matches,
    record_avalai_model_provenance,
    release_freed_memory,
    record_worker_code_provenance,
    resolve_code_fingerprint,
    run_log_successful,
    start_worker_session,
    stop_new_batches_due,
    validate_worker_layer1_cache,
    validate_worker_run_logs,
    validate_experiment_name,
    validate_manifest_compatibility,
    write_or_validate_manifest,
    write_worker_status,
)

import builtins
def safe_thread_print(*args, **kwargs):
    # If a special print argument is used, fallback to normal Python print safely
    if 'file' in kwargs or kwargs.get('end', '\n') != '\n':
        builtins.print(*args, **kwargs)
        return
    sep = kwargs.get('sep', ' ')
    message = sep.join(str(a) for a in args)
    tprint(message, level="INFO")


def _announce_authorized_model_rotation(
    model_changes: Dict[str, Any],
    *,
    context: str,
) -> None:
    if not model_changes:
        return
    message = (
        f"RUNTIME MODEL CHANGE ({context}): the immutable run manifest is retained; "
        f"completed results may use the original models while new work uses active models. "
        f"Changes: {model_changes}"
    )
    logging.getLogger(__name__).warning(message)
    builtins.print(f"\n[WARNING] {message}\n", flush=True)


def _build_requested_distributed_manifest(
    global_config: Dict[str, Any],
    experiment_configs: List[Dict[str, Any]],
    hard_questions: List[str],
    hard_solutions: Optional[List[str]],
    exemplar_data: Dict[str, Any],
) -> Dict[str, Any]:
    return build_run_manifest(
        global_config,
        experiment_configs,
        hard_questions,
        hard_solutions,
        code_fingerprint=global_config.get("DISTRIBUTED_CODE_FINGERPRINT"),
        exemplar_fingerprint=fingerprint_exemplar_data(exemplar_data),
    )


def _worker_code_resumable(
    global_config: Dict[str, Any],
    project_root: str,
    saved_fingerprint: Any,
    runtime_fingerprint: Any,
    *,
    source: str,
) -> Tuple[bool, str, bool]:
    """Authenticate saved worker code, or accept an explicitly authorized change.

    Returns ``(resumable, reason, accepted_change)``; see the same helper in
    ``src.hf_sync`` for the remote manifest.
    """
    compatible, reason = diagnose_worker_code_compatibility(project_root, saved_fingerprint)
    if compatible:
        return True, reason, False
    if accept_worker_code_change(
        global_config,
        saved_fingerprint=saved_fingerprint,
        runtime_fingerprint=runtime_fingerprint,
        reason=reason,
        source=source,
    ):
        return True, reason, True
    return False, reason, False


def _auto_pin_local_legacy_code_fingerprint(
    global_config: Dict[str, Any],
    manifest_path: str,
) -> bool:
    """Pin the saved code identity when the current source may resume it.

    The pin is applied when the worker execution code is Git-authenticated as
    unchanged, or when the operator explicitly accepted a worker code change
    with ``DISTRIBUTED_ALLOW_WORKER_CODE_CHANGE``.
    """
    from src.distributed_execution import DistributedManifestMismatch, validate_manifest_integrity

    if not os.path.exists(manifest_path):
        return False
    existing_manifest = load_json(manifest_path)
    if not isinstance(existing_manifest, dict):
        raise DistributedExecutionError(
            f"Malformed existing distributed manifest: {manifest_path}"
        )
    validate_manifest_integrity(existing_manifest)
    stored_code_fingerprint = existing_manifest.get("code_fingerprint")
    if not isinstance(stored_code_fingerprint, str) or not stored_code_fingerprint:
        raise DistributedExecutionError(
            "The existing distributed manifest has no usable code_fingerprint."
        )
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runtime_code_fingerprint = global_config.get(
        "_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"
    ) or resolve_code_fingerprint(project_root)
    if stored_code_fingerprint == runtime_code_fingerprint:
        return False
    authenticated_code_match, code_reason, accepted_code_change = _worker_code_resumable(
        global_config, project_root, stored_code_fingerprint, runtime_code_fingerprint,
        source=str(manifest_path),
    )
    if not authenticated_code_match:
        original_revision = str(stored_code_fingerprint).split(":")
        recovery = (
            f"Original run Git revision: {original_revision[1]}. "
            if len(original_revision) == 4 and original_revision[0] == "git"
            and len(original_revision[1]) == 40
            and all(character in "0123456789abcdef" for character in original_revision[1])
            else ""
        )
        raise DistributedManifestMismatch(
            f"Worker code compatibility could not be proven from {manifest_path}: "
            f"{code_reason} {recovery}" + worker_code_change_hint()
        )
    global_config["DISTRIBUTED_CODE_FINGERPRINT"] = stored_code_fingerprint
    global_config["_DISTRIBUTED_MODEL_ROTATION_CODE_FINGERPRINT_AUTO_PINNED"] = True
    if accepted_code_change:
        logging.getLogger(__name__).warning(
            "Automatically pinned the saved code identity from %s while running "
            "CHANGED worker code under DISTRIBUTED_ALLOW_WORKER_CODE_CHANGE: %s",
            manifest_path,
            code_reason,
        )
    else:
        logging.getLogger(__name__).warning(
            "Automatically pinned the authenticated compatible code fingerprint "
            "from %s; worker execution code is unchanged.",
            manifest_path,
        )
    return True


print = safe_thread_print


_REMOVED_FEATURE_FLAGS = {
    "APPLY_MULTIBRANCH_TRANSFORMATION": "Multi-Branch Transformation experiment",
    "APPLY_DATASET_CONSTRUCTION": "legacy validated two-shot dataset construction",
}


def _reject_removed_feature_flags(config: Dict[str, Any]) -> None:
    """Fail clearly when a configuration tries to enable a removed feature."""
    for flag_name, feature_name in _REMOVED_FEATURE_FLAGS.items():
        if config.get(flag_name):
            raise ValueError(
                f"{flag_name}=True requests the removed {feature_name}. "
                "Remove this stale activation from the configuration."
            )


def _require_target_questions(hard_questions: List[str]) -> None:
    """Refuse an empty run instead of saving empty logs and reporting success."""
    if not hard_questions:
        raise ValueError(
            "run_experiments received no target questions, so nothing would run and "
            "every run log would be saved as []. Loading the target benchmarks or the "
            "exemplar corpus failed earlier; fix the error printed by the asset-loading "
            "cell (TARGET_BENCHMARKS, HARD_QUESTIONS_INDICES_PATH, embeddings) and rerun."
        )


# Experiments with one of these flags run a dedicated builder instead of the
# per-query pipeline.
_DEDICATED_WORKFLOW_FLAGS = (
    "APPLY_TRANSFORMATION_DATASET_CONSTRUCTION",
    "APPLY_CORE_SIMP_PHASE1",
    "APPLY_CORE_SIMP_PHASE2",
    "APPLY_MERGING_DATASET_CONSTRUCTION",
)


def _require_standard_pipeline_managers(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    api_managers: Dict[str, Any],
) -> None:
    """Fail before any work when a per-query experiment's provider has no manager.

    ``run_pipeline_for_single_query`` looks up all four role managers for every
    query. Without this check each query fails, its FAILURE log is saved, and
    the single-notebook resume then treats those queries as done.
    """
    missing = []
    for exp_overrides in experiment_configs:
        config = _merge_experiment_config(global_config, exp_overrides)
        if any(config.get(flag) for flag in _DEDICATED_WORKFLOW_FLAGS):
            continue
        adaptation = config.get("API_PROVIDER_ADAPTATION", "gemini")
        roles = {
            "API_PROVIDER_ADAPTATION": adaptation,
            "API_PROVIDER_SOLVER": config.get("API_PROVIDER_SOLVER", "gemini"),
            "API_PROVIDER_EVALUATOR": config.get("API_PROVIDER_EVALUATOR", "gemini"),
            "API_PROVIDER_SIMPLIFICATION": config.get("API_PROVIDER_SIMPLIFICATION", adaptation),
        }
        for role, provider in roles.items():
            if not api_managers.get(provider):
                missing.append(
                    f"{config.get('experiment_name', 'unnamed_experiment')}: {role}={provider!r}"
                )
    if missing:
        raise ValueError(
            "No API manager is initialized for " + "; ".join(missing)
            + f". Initialized managers: {sorted(api_managers)}. Create a manager for "
            "every provider the experiments select before calling run_experiments."
        )


_BATCHABLE_ROLES = (
    ("adaptation", "API_PROVIDER_ADAPTATION"),
    ("final_solver", "API_PROVIDER_SOLVER"),
    ("evaluator", "API_PROVIDER_EVALUATOR"),
    ("simplification", "API_PROVIDER_SIMPLIFICATION"),
)


def _role_endpoints(
    config: Dict[str, Any], role: str, api_managers: Dict[str, Any],
) -> List[Tuple[str, str]]:
    """The (provider, model) pairs a role calls: its provider's model, or its pool's endpoints."""
    name = role_provider(config, role)
    if is_pool(config, name):
        return [(endpoint.provider, endpoint.model) for endpoint in pool_spec(config, name).endpoints]
    manager = api_managers.get(name)
    if manager is None:
        return []
    try:
        return [(name, model_name_for(manager, config, role))]
    except (TypeError, ValueError):
        return []  # A role this experiment does not configure.


def _check_api_routing(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    api_managers: Dict[str, Any],
) -> None:
    """Register provider pools and fail fast on malformed per-provider settings.

    Prints each pool's endpoints once per experiment, so a run shows which
    providers and models serve a pooled role.
    """
    attach_provider_pools(api_managers, global_config, experiment_configs)
    for exp_overrides in experiment_configs:
        config = _merge_experiment_config(global_config, exp_overrides)
        name = config.get("experiment_name", "unnamed_experiment")
        try:
            validate_scoped_settings(config, SUPPORTED_API_PROVIDERS)
            if config_uses_provider(config, "kaggle"):
                validate_kaggle_reasoning(config)
        except ValueError as error:
            raise ValueError(f"Experiment {name!r}: {error}") from None
        for role, _ in _BATCHABLE_ROLES:
            pool = role_provider(config, role)
            if is_pool(config, pool):
                spec = pool_spec(config, pool)
                endpoints = ", ".join(
                    f"{endpoint.label}" + (f" x{endpoint.weight:g}" if endpoint.weight != 1 else "")
                    for endpoint in spec.endpoints
                )
                print(f"API pool for experiment {name!r}: {role} -> {pool!r} ({spec.routing}): {endpoints}")


def _check_api_batching(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    api_managers: Dict[str, Any],
) -> None:
    """Fail fast on a malformed batching setup and print what each experiment batches.

    API_BATCHING_ENABLED is read on every call, so a malformed value would fail
    every call, and a misspelled provider name would batch the wrong calls
    without a word. An experiment's own value also replaces CONFIG's, which
    the printed line then names.
    """
    for exp_overrides in experiment_configs:
        config = _merge_experiment_config(global_config, exp_overrides)
        name = config.get("experiment_name", "unnamed_experiment")
        value = config.get("API_BATCHING_ENABLED", False)
        overridden = BATCHING_SOURCE_KEY in config
        try:
            validate_batching_setting(value, SUPPORTED_API_PROVIDERS)
        except ValueError as error:
            raise ValueError(f"Experiment {name!r}: {error}") from None
        if (value is False or value is None) and not overridden:
            continue
        routes, batched = [], False
        for role, _ in _BATCHABLE_ROLES:
            for provider, model in _role_endpoints(config, role, api_managers):
                if provider not in ("openrouter", "kaggle"):
                    continue
                enabled = batching_enabled(config, provider, model, announce=False)
                batched = batched or enabled
                routes.append(f"{role} {provider}/{model} {'batched' if enabled else 'direct'}")
        if batched:
            try:
                BatchSettings.from_config(config)
            except ValueError as error:
                raise ValueError(f"Experiment {name!r}: {error}") from None
        message = (
            f"API batching for experiment {name!r}: {batching_setting(config)}. "
            + ("; ".join(routes) if routes else "No OpenRouter or Kaggle role.")
        )
        if overridden:
            logging.getLogger(__name__).warning(message)
            builtins.print(f"\n[WARNING] {message}\n", flush=True)
        else:
            print(message)


_DISTRIBUTED_UNSUPPORTED_FLAGS = {
    "DEFER_SOLVE_STEP": "deferred solve mode",
}
_DISTRIBUTED_RUNTIME_PATH_KEYS = {
    "RESULTS_DIR", "LAYER1_CACHE_DIR", "LOGS_DIR", "OUTPUTS_DIR",
}


def _check_exemplar_corpus(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    exemplar_data: Dict[str, Any],
    hard_questions: List[str],
) -> None:
    """One corpus and filter per run, never mixed with logs of another.

    The filter is built with the loaded assets, so experiments cannot change it;
    exemplar_data from an older asset cell gets it here; numina_hard targets must
    be usable rows; and a single-notebook resume must continue logs made with
    the same corpus and filter (a distributed run's manifest already pins them).
    """
    for overrides in experiment_configs:
        changed = [
            key for key in CORPUS_CONFIG_KEYS
            if key in overrides and overrides[key] != global_config.get(key)
        ]
        if changed:
            raise ValueError(
                f"Experiment {overrides.get('experiment_name', 'unnamed_experiment')!r} sets {changed}. "
                "The exemplar corpus and its filter belong to the loaded assets: set them in CONFIG "
                "before the asset-loading cell, not per experiment."
            )
    attach_corpus_filter(exemplar_data, global_config)

    names = global_config.get("TARGET_BENCHMARK_BY_INDEX")
    if isinstance(names, (list, tuple)) and len(names) == len(hard_questions):
        positions = [i for i, name in enumerate(names) if str(name).strip().lower() == "numina_hard"]
    elif str(global_config.get("TARGET_BENCHMARK", "")).strip().lower() == "numina_hard" and not global_config.get(
            "TARGET_BENCHMARKS"):
        positions = list(range(len(hard_questions)))
    else:
        positions = []
    hidden = hidden_target_positions(hard_questions, exemplar_data, positions)
    if hidden:
        raise ValueError(
            f"{len(hidden)} numina_hard target(s) are corpus rows the filter hides (synthetic or duplicate; "
            f"first target positions {hidden[:10]}). Rebuild the hard-question set with the filter on, "
            "or set CONFIG['CORPUS_FILTER_ENABLED'] = False."
        )

    corpus_loaded = bool(exemplar_data) and len(exemplar_data.get("questions", ())) > 0
    if distributed_enabled(global_config) or not corpus_loaded:
        return
    for overrides in experiment_configs:
        name = _merge_experiment_config(global_config, overrides).get("experiment_name", "unnamed_experiment")
        path = os.path.join(global_config["RESULTS_DIR"], f"{name}_run_log.json")
        if os.path.exists(path):
            saved = load_json(path) or []
            if isinstance(saved, list):
                check_saved_logs(saved, global_config, f"Run log {path}")
    print(f"Exemplar corpus for this run: {corpus_signature(global_config)}")


def _merge_experiment_config(
    global_config: Dict[str, Any],
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge one experiment while retaining coordinator-owned worker paths."""
    merged = global_config.copy()
    merged.update(overrides)
    global_batching = global_config.get("API_BATCHING_ENABLED", False)
    if overrides.get("API_BATCHING_ENABLED", global_batching) != global_batching:
        # The experiment's switch replaces CONFIG's without a word, so the
        # batching log and errors name where the value came from.
        merged[BATCHING_SOURCE_KEY] = (
            f"set by experiment {merged.get('experiment_name', 'unnamed_experiment')!r}; "
            f"CONFIG has {global_batching!r}"
        )
    if distributed_enabled(global_config):
        for key, value in global_config.items():
            if (
                key in _DISTRIBUTED_RUNTIME_PATH_KEYS
                or key.startswith("DISTRIBUTED_")
                or key.startswith("_DISTRIBUTED_")
            ):
                merged[key] = value
    return merged


def _validate_distributed_scope(
    global_config: Dict[str, Any],
    experiment_configs: List[Dict[str, Any]],
    hard_solutions: Optional[List[str]],
) -> None:
    """Validate shard-safe workflows and their immutable input/output contracts."""
    if not global_config.get("PERSIST_RESULTS_ONLINE", False):
        raise DistributedExecutionError(
            "Distributed execution requires PERSIST_RESULTS_ONLINE=True."
        )
    for setting in ("HF_SYNC_TOKEN", "HF_HUB_USERNAME", "HF_HUB_REPO_NAME"):
        value = global_config.get(setting)
        normalized = str(value or "").strip().lower()
        is_placeholder = (
            "your_hugging_face" in normalized
            or normalized in {"your-hf-username-here", "your-hf-repo-name-here"}
        )
        if not value or is_placeholder:
            raise DistributedExecutionError(
                f"{setting} must be supplied from Kaggle Secrets/environment before "
                "distributed execution starts."
            )
    experiment_names = set()
    published_result_filenames = set()
    for overrides in experiment_configs:
        for key in overrides:
            if key.startswith("DISTRIBUTED_") and overrides[key] != global_config.get(key):
                raise DistributedExecutionError(
                    f"{key} is worker/run identity and cannot be overridden per experiment."
                )
        effective = _merge_experiment_config(global_config, overrides)
        experiment_name = validate_experiment_name(effective.get("experiment_name"))
        if experiment_name in experiment_names:
            raise DistributedExecutionError(
                f"Duplicate distributed experiment_name: {experiment_name}"
            )
        experiment_names.add(experiment_name)
        special_families = []
        if effective.get("APPLY_TRANSFORMATION_DATASET_CONSTRUCTION", False):
            special_families.append("transformation dataset construction")
        if effective.get("APPLY_MERGING_DATASET_CONSTRUCTION", False):
            special_families.append("merging dataset construction")
        if effective.get("APPLY_CORE_SIMP_PHASE1", False) or effective.get(
            "APPLY_CORE_SIMP_PHASE2", False
        ):
            special_families.append("Core Simplification")
        if len(special_families) > 1:
            raise DistributedExecutionError(
                f"Distributed experiment {experiment_name!r} enables multiple special "
                f"workflow families: {', '.join(special_families)}. Split them into "
                "separate experiment configurations."
            )
        if effective.get("APPLY_CORE_SIMP_PHASE2", False) and not effective.get(
            "APPLY_CORE_SIMP_PHASE1", False
        ):
            raise DistributedExecutionError(
                "Distributed Core Simplification Phase 2 requires "
                "APPLY_CORE_SIMP_PHASE1=True in the same experiment. Worker notebooks "
                "build Phase 1 shards; the finalizer runs Phase 2 once from merged donors."
            )
        if effective.get("APPLY_TRANSFORMATION_DATASET_CONSTRUCTION", False):
            source = str(
                effective.get("TRANSFORMATION_DS_TARGET_SOURCE", "hard_questions")
            ).casefold()
            if source not in {"hard_questions", "hard", "targets"}:
                raise DistributedExecutionError(
                    "Distributed transformation dataset construction currently requires "
                    "TRANSFORMATION_DS_TARGET_SOURCE='hard_questions' so manifest indices "
                    "and question hashes remain aligned."
                )
            if effective.get("TRANSFORMATION_DS_MAX_TARGETS") is not None:
                raise DistributedExecutionError(
                    "Distributed transformation dataset construction requires "
                    "TRANSFORMATION_DS_MAX_TARGETS=None; cap the input question set before "
                    "starting the distributed run instead."
                )
            if effective.get("TRANSFORMATION_DS_MAX_MEMBERS") is not None:
                raise DistributedExecutionError(
                    "Distributed transformation dataset construction requires "
                    "TRANSFORMATION_DS_MAX_MEMBERS=None because a global accepted-member "
                    "cap cannot be enforced independently by workers."
                )
        if special_families and (
            hard_solutions is None
            or len(hard_solutions) == 0
            or any(solution is None or not str(solution).strip() for solution in hard_solutions)
        ):
            raise DistributedExecutionError(
                f"Distributed {special_families[0]} requires a non-empty ground-truth "
                "solution for every question."
            )
        if not effective.get("BATCH_PROCESSING_ENABLED", False):
            raise DistributedExecutionError(
                "Distributed execution requires BATCH_PROCESSING_ENABLED=True so each "
                "completed batch can be checkpointed synchronously."
            )
        for flag, workflow in _DISTRIBUTED_UNSUPPORTED_FLAGS.items():
            if effective.get(flag, False):
                raise DistributedExecutionError(
                    f"Distributed v1 intentionally does not support {workflow} ({flag}=True)."
                )
        indexed_artifacts = indexed_output_artifacts(effective)
        expected_result_filename_count = 1 + len(indexed_artifacts)
        result_filenames = {f"{experiment_name}_run_log.json"}
        result_filenames.update(artifact["filename"] for artifact in indexed_artifacts)
        if effective.get("APPLY_CORE_SIMP_PHASE2", False):
            phase2_filename = str(
                effective.get(
                    "CORE_SIMP_LAYER2_RESULTS_NAME",
                    "core_simp_layer2_results.json",
                )
                or ""
            ).strip()
            if (
                not phase2_filename
                or os.path.basename(phase2_filename) != phase2_filename
                or "/" in phase2_filename
                or "\\" in phase2_filename
                or not phase2_filename.casefold().endswith(".json")
            ):
                raise DistributedExecutionError(
                    "CORE_SIMP_LAYER2_RESULTS_NAME must be a direct .json filename "
                    "inside RESULTS_DIR for distributed finalization."
                )
            result_filenames.add(phase2_filename)
            expected_result_filename_count += 1
        collisions = result_filenames & published_result_filenames
        if collisions:
            raise DistributedExecutionError(
                "Distributed experiments must publish unique result filenames; "
                f"collisions: {sorted(collisions)}"
            )
        if len(result_filenames) != expected_result_filename_count:
            raise DistributedExecutionError(
                f"Distributed experiment {experiment_name!r} reuses its run-log filename "
                "for another output artifact."
            )
        published_result_filenames.update(result_filenames)
        requires_target_labels = bool(
            effective.get("APPLY_LAYER1_BASE_EXECUTION", False)
            or effective.get("APPLY_LAYER1_GROUPING", False)
        )
        if requires_target_labels and hard_solutions is None:
            raise DistributedExecutionError(
                "Distributed Layer 1/grouping requires hard_solutions so ground-truth identity can be "
                "frozen in the manifest and checked during merge."
            )
        if requires_target_labels and any(
            solution is None or not str(solution).strip()
            for solution in ([] if hard_solutions is None else hard_solutions)
        ):
            raise DistributedExecutionError(
                "Distributed Layer 1/grouping requires a non-empty ground-truth solution for every question."
            )


def _distributed_cache_for_experiment(
    current_config: Dict[str, Any],
    experiment_name: str,
) -> Optional[Dict[str, Any]]:
    if not current_config.get("APPLY_LAYER1_BASE_EXECUTION", False):
        return None
    top_k = current_config.get("TOP_N_CANDIDATES_RETRIEVAL", 5)
    n_candidates = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
    if n_candidates is None:
        n_candidates = current_config.get("LAYER1_N_CANDIDATES")
    if n_candidates is None:
        n_candidates = top_k
    filename = _get_cache_filename(
        top_k,
        n_candidates,
        experiment_name,
        current_config.get("LAYER1_ZERO_SHOT_CANDIDATES_N", 0),
    )
    cache_path = os.path.join(current_config["LAYER1_CACHE_DIR"], filename)
    if not os.path.exists(cache_path):
        return None
    cache = load_json(cache_path)
    if not isinstance(cache, dict):
        raise DistributedExecutionError(f"Malformed Layer-1 checkpoint: {cache_path}")
    return cache


def _distributed_progress_for_experiment(
    current_config: Dict[str, Any],
    experiment_name: str,
    run_logs: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    worker_id = int(current_config["DISTRIBUTED_WORKER_ID"])
    owned = assigned_indices(
        int(manifest["question_count"]),
        worker_id,
        int(manifest["worker_count"]),
    )
    validated_logs = validate_worker_run_logs(run_logs, manifest, worker_id)
    require_layer1 = bool(current_config.get("APPLY_LAYER1_BASE_EXECUTION", False))
    complete_cache_indices = set()
    if require_layer1:
        cache = _distributed_cache_for_experiment(current_config, experiment_name)
        if cache is not None:
            cache_queries = validate_worker_layer1_cache(cache, manifest, worker_id)
            complete_cache_indices = {
                int(index) for index, state in cache_queries.items()
                if layer1_state_complete(state)
            }
    successful = {
        index for index, log in validated_logs.items()
        if run_log_successful(log, require_layer1=require_layer1)
        and (not require_layer1 or index in complete_cache_indices)
    }
    return {
        "assigned": len(owned),
        "successful": len(successful),
        "remaining": len(owned) - len(successful),
        "checkpoint_entries": len(validated_logs),
        "successful_indices": sorted(successful),
    }


def _distributed_all_progress(
    global_config: Dict[str, Any],
    experiment_configs: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    progress: Dict[str, Any] = {}
    for overrides in experiment_configs:
        current_config = _merge_experiment_config(global_config, overrides)
        experiment_name = current_config.get("experiment_name", "unnamed_experiment")
        log_path = os.path.join(global_config["RESULTS_DIR"], f"{experiment_name}_run_log.json")
        run_logs = load_json(log_path) if os.path.exists(log_path) else []
        if not isinstance(run_logs, list):
            raise DistributedExecutionError(f"Malformed worker run log: {log_path}")
        progress[experiment_name] = _distributed_progress_for_experiment(
            current_config, experiment_name, run_logs, manifest
        )
    return progress


def _prepare_distributed_worker(
    global_config: Dict[str, Any],
    experiment_configs: List[Dict[str, Any]],
    hard_questions: List[str],
    hard_solutions: Optional[List[str]],
    exemplar_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate/create the immutable run and restore only this worker shard."""
    import tempfile

    _validate_distributed_scope(global_config, experiment_configs, hard_solutions)
    paths = configure_worker_paths(global_config)
    # The three AvalAI role model names are runtime provenance and may change
    # between worker sessions. All other manifest fields remain immutable.
    allow_model_rotation = True
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    global_config["_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"] = (
        resolve_code_fingerprint(project_root)
    )
    # A value left in CONFIG by a previous worker session (or supplied by hand)
    # is not proof that the current source can resume that manifest.
    global_config.pop("DISTRIBUTED_CODE_FINGERPRINT", None)
    global_config.pop("_DISTRIBUTED_MODEL_ROTATION_CODE_FINGERPRINT_AUTO_PINNED", None)
    global_config.pop(WORKER_CODE_CHANGE_STATE_KEY, None)
    requested_manifest = _build_requested_distributed_manifest(
        global_config, experiment_configs, hard_questions, hard_solutions, exemplar_data
    )
    try:
        if _auto_pin_local_legacy_code_fingerprint(
            global_config, paths["manifest_path"]
        ):
            requested_manifest = _build_requested_distributed_manifest(
                global_config, experiment_configs, hard_questions, hard_solutions, exemplar_data
            )
        if os.path.exists(paths["manifest_path"]):
            # Existing durable identity is validated without changing its bytes.
            write_or_validate_manifest(
                paths["manifest_path"], requested_manifest,
                allow_model_rotation=allow_model_rotation,
            )

        # A rejected first startup must not leave a permanent manifest at this
        # run ID. Only the staged candidate exists until the Hub accepts it.
        with tempfile.TemporaryDirectory(prefix="distributed-manifest-candidate-") as staging_dir:
            candidate_path = write_or_validate_manifest(
                os.path.join(staging_dir, "manifest.json"), requested_manifest,
                allow_model_rotation=allow_model_rotation,
            )
            ensure_distributed_manifest(global_config, candidate_path)
        if global_config.get("_DISTRIBUTED_MODEL_ROTATION_CODE_FINGERPRINT_AUTO_PINNED"):
            requested_manifest = _build_requested_distributed_manifest(
                global_config, experiment_configs, hard_questions, hard_solutions, exemplar_data
            )
        initialize_workspace(global_config, expected_manifest=requested_manifest)
        write_or_validate_manifest(
            paths["manifest_path"],
            requested_manifest,
            allow_model_rotation=allow_model_rotation,
        )
    except Exception:
        global_config.pop("DISTRIBUTED_CODE_FINGERPRINT", None)
        global_config.pop("_DISTRIBUTED_MODEL_ROTATION_CODE_FINGERPRINT_AUTO_PINNED", None)
        global_config.pop(WORKER_CODE_CHANGE_STATE_KEY, None)
        raise
    manifest = load_json(paths["manifest_path"])
    if not isinstance(manifest, dict):
        raise DistributedExecutionError(
            f"Malformed authoritative distributed manifest: {paths['manifest_path']}"
        )
    model_changes = validate_manifest_compatibility(
        manifest,
        requested_manifest,
        allow_model_rotation=allow_model_rotation,
    )
    _announce_authorized_model_rotation(model_changes, context="worker resume")
    accepted_code_change = global_config.get(WORKER_CODE_CHANGE_STATE_KEY)
    if accepted_code_change:
        print(
            "Distributed worker resume: worker code differs from the immutable "
            "manifest and was accepted by DISTRIBUTED_ALLOW_WORKER_CODE_CHANGE. "
            f"{accepted_code_change.get('reason')} The runtime code fingerprint is "
            "recorded in worker status and in every run log of this session."
        )

    start_worker_session(global_config)
    global_config["_DISTRIBUTED_MANIFEST"] = manifest
    global_config["_DISTRIBUTED_ALLOWED_QUERY_INDICES"] = assigned_indices(
        len(hard_questions),
        int(global_config["DISTRIBUTED_WORKER_ID"]),
        int(global_config["DISTRIBUTED_WORKER_COUNT"]),
    )
    progress = _distributed_all_progress(global_config, experiment_configs, manifest)
    write_worker_status(
        global_config,
        "RUNNING",
        manifest=manifest,
        experiment_progress=progress,
        message="Worker session started or resumed; same worker id must not run concurrently.",
    )
    sync_workspace_to_hub(global_config)
    owned_indices = global_config["_DISTRIBUTED_ALLOWED_QUERY_INDICES"]
    owned_range = (
        f", indices {owned_indices[0]}..{owned_indices[-1]}"
        if owned_indices else ", empty chunk"
    )
    print(
        f"Distributed worker {global_config['DISTRIBUTED_WORKER_ID']}/"
        f"{global_config['DISTRIBUTED_WORKER_COUNT'] - 1} owns "
        f"{len(owned_indices)} global question(s){owned_range}."
    )
    return manifest


def _finalize_distributed_worker_status(
    global_config: Dict[str, Any],
    experiment_configs: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> str:
    progress = _distributed_all_progress(global_config, experiment_configs, manifest)
    complete = all(item["remaining"] == 0 for item in progress.values())
    if complete:
        state = "COMPLETE"
        message = "Every assigned question is durably complete for every experiment."
    elif stop_new_batches_due(global_config):
        state = "PAUSED_TIME_LIMIT"
        message = "Soft Kaggle session limit reached; restart this same worker id to resume."
    else:
        state = "INCOMPLETE"
        message = "Some assigned questions failed or remain incomplete; rerun this worker id."
    write_worker_status(
        global_config,
        state,
        manifest=manifest,
        experiment_progress=progress,
        message=message,
    )
    sync_workspace_to_hub(global_config)
    global_config["_DISTRIBUTED_LAST_WORKER_STATE"] = state
    print(f"Distributed worker session finished with state={state}.")
    return state


def _stop_run_on_refused_batch(run_query):
    """Raise instead of returning a query log that a refused provider batch failed.

    A batch refused while API_BATCH_FALLBACK_TO_DIRECT is off fails every later
    call for that model, and the pipeline steps turn the failures into a
    FAILURE log. The single-notebook resume counts saved logs as done, so the
    error is raised before any caller saves this query's log; a rerun with a
    fixed configuration then redoes the query. The batch coordinator makes the
    same check before it commits a question batch.
    """
    @functools.wraps(run_query)
    def run(*args, **kwargs):
        refusal_mark = batch_refusals.mark()
        run_log = run_query(*args, **kwargs)
        batch_refusals.raise_if_refused(since=refusal_mark)
        return run_log

    return run


@_stop_run_on_refused_batch
def run_pipeline_for_single_query(
    hard_list_idx: int,
    target_query: str,
    config: Dict[str, Any],
    embedding_model: SentenceTransformer,
    exemplar_data: Dict[str, Any],
    api_managers: Dict[str, Any],
    run_mode: str = 'full',
    existing_log: Optional[Dict[str, Any]] = None,
    force_layer1_reexecution: bool = False,
    hard_solutions: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Executes the RAG pipeline for a single query, supporting different execution modes
    and parallel mirror benchmarking.
    Args:
        ... (standard arguments) ...
        run_mode (str): Controls execution flow.
            - 'full': Runs the entire pipeline from start to finish.
            - 'intermediate': Runs only retrieve and adapt steps.
            - 'solve_only': Runs only the solve step, using pre-computed intermediate results.
        existing_log (Optional[Dict]): A pre-existing log from the intermediate phase,
                                       required for 'solve_only' mode.
        force_layer1_reexecution (bool): If True, forces Layer 1 to bypass cache and re-execute.
                                        Useful for surgical/manual retries where you want fresh Layer 1 data.
                                        Can also be set via CONFIG['FORCE_LAYER1_REEXECUTION'].
    """
    _reject_removed_feature_flags(config)
    # Isolate source-specific evaluation metadata per query.  This copy is
    # essential for batch workers: sharing a mutable current benchmark would
    # make mixed exact-answer and rationale evaluation race-dependent.
    config = config.copy()
    api_managers = bind_api_managers(api_managers, config)
    config["_TARGET_BENCHMARK_FOR_QUERY"] = benchmark_name_for_target_index(
        config, hard_list_idx
    )
    logger = logging.getLogger(__name__)
    
    # --- Log Initialization ---
    if run_mode == 'solve_only' and existing_log:
        run_log = existing_log
        # Reset status to ensure we correctly log the outcome of the solve step
        run_log['pipeline_status'] = "PENDING_SOLVE"
        # The error of an earlier, raised solve attempt no longer applies
        run_log.pop('batch_error', None)
        # Ensure execution_trace exists if resuming old logs
        if "execution_trace" not in run_log:
            run_log["execution_trace"] = []
        print(f"\nResuming pipeline for Query #{hard_list_idx} (Solve Phase)...")
    else:
        # Standard initialization for 'full' or 'intermediate' modes
        print("\n" + "="*80)
        print(f"Processing Query #{hard_list_idx}: '{target_query[:100]}...'")
        print("="*80)
        logger.info(f"--- Starting pipeline for Query #{hard_list_idx}: '{target_query[:80]}...' ---")
        run_log = {
            "target_query_original_hard_list_idx": hard_list_idx,
            "target_query_text": target_query,
            "config_flags_used": {
                key: config.get(key) for key in [
                    # Core flags
                    "USE_RETRIEVAL", "APPLY_NORMALIZATION", "APPLY_TRANSFORMATION_1",
                    "APPLY_TRANSFORMATION_2", "APPLY_TRANSFORMATION_3",
                    "DEFER_SOLVE_STEP", "TOP_N_CANDIDATES_RETRIEVAL", "N_PASS_ATTEMPTS",
                    # UPDATE: Persist provider routing so a retry uses the same
                    # managers as the original experiment-level configuration.
                    "API_PROVIDER_ADAPTATION", "API_PROVIDER_SOLVER",
                    "API_PROVIDER_EVALUATOR", "API_PROVIDER_SIMPLIFICATION",
                    "API_PROVIDER_POOLS",
                    "OPENROUTER_MODEL_NAME_ADAPTATION", "OPENROUTER_MODEL_NAME_FINAL_SOLVER",
                    "OPENROUTER_MODEL_NAME_EVALUATOR", "OPENROUTER_MODEL_NAME_SIMPLIFICATION",
                    "OPENROUTER_PROVIDER_ROUTING", "OPENROUTER_MODEL_ROUTING",
                    "OPENROUTER_MODEL_FALLBACKS", "OPENROUTER_REASONING_EFFORT",
                    "OPENROUTER_REASONING_EFFORT_ADAPTATION",
                    "OPENROUTER_REASONING_EFFORT_FINAL_SOLVER",
                    "OPENROUTER_REASONING_EFFORT_EVALUATOR",
                    "KAGGLE_MODEL_NAME_ADAPTATION", "KAGGLE_MODEL_NAME_FINAL_SOLVER",
                    "KAGGLE_MODEL_NAME_EVALUATOR", "KAGGLE_MODEL_NAME_SIMPLIFICATION",
                    "KAGGLE_REASONING_EFFORT", "KAGGLE_REASONING_EFFORT_BY_MODEL",
                    "KAGGLE_REASONING_EFFORT_ADAPTATION", "KAGGLE_REASONING_EFFORT_FINAL_SOLVER",
                    "KAGGLE_REASONING_EFFORT_EVALUATOR",
                    "AVALAI_REASONING_EFFORT",
                    # Layer 1 Flags (a generation retry rebuilds the experiment from these)
                    "APPLY_LAYER1_BASE_EXECUTION", "LAYER1_ONLY_MODE", "LAYER1_CACHE_DIR",
                    "LAYER1_N_CANDIDATES", "LAYER1_ONE_SHOT_CANDIDATES_N", "LAYER1_DATASET_NAME",
                    "LAYER1_ZERO_SHOT_CANDIDATES_N", "MIRROR_N_OPTIMIZATION",
                    "LAYER1_BASE_CCS_ENABLED", "LAYER1_CROSS_EVALUATION_ENABLED",
                    "APPLY_LAYER1_GROUPING", "LAYER1_GROUPING_ONLY_MODE", "LAYER1_GROUP_SIZES",
                    "LAYER1_GROUPING_TOP_N", "LAYER1_GROUPING_PROMPT_TEMPLATE", "LAYER1_GROUPING_TEMPERATURE",
                    "LAYER1_GROUPING_MIRROR_EVALUATION", "LAYER1_GROUPING_CCS_N",
                    "LAYER1_GROUPING_CCS_TEMPERATURE",
                    # Reverse Validation Flags
                    "APPLY_REVERSE_VALIDATION", "REVERSE_VALIDATION_CANDIDATES_N",
                    "REVERSE_VALIDATION_RETRIEVAL_K", "REVERSE_VALIDATION_ATTEMPTS_N",
                    "REVERSE_VALIDATION_ENABLE_BASELINE_CHECK",
                    # Best-of-Transformation Flags
                    "APPLY_BEST_OF_TRANSFORMATION", "BEST_OF_TRANSFORMATION_N_SAMPLES",
                    "BEST_OF_TRANSFORMATION_TRANSFORMATION_TEMPLATE", "BEST_OF_TRANSFORMATION_ENABLE_MIRROR_EVAL",
                    # NEW: Unified Mirror Re-Ranking Flags
                    "APPLY_MIRROR_RERANKING", "MIRROR_RERANKING_APPLY_AFTER",
                    "MIRROR_RERANKING_N_OPTIMIZATION", "MIRROR_RERANKING_ENABLE_R0",
                    "MIRROR_RERANKING_ENABLE_FILTERING", "MIRROR_RERANKING_ENABLE_REDUNDANCY_FILTER",
                    "MIRROR_RERANKING_EVALUATE_BASE_FILTERING", "MIRROR_RERANKING_ACTIVE_LIMIT",
                    # Simplification Flags
                    "APPLY_SIMPLIFICATION", "SIMPLIFY_RETRIEVED_SAMPLES", "SIMPLIFY_MAIN_QUESTION",
                    # Mirroring Flags (Original)
                    "APPLY_MIRROR_AS_EVALUATOR", "MIRROR_EVALUATE_BASE_FILTERING",
                    "MIRROR_ENABLE_R0", "MIRROR_ACTIVE_CANDIDATE_LIMIT",
                    "MIRROR_ENABLE_REDUNDANCY_FILTER", "MIRROR_BENCHMARK_GROUPS",
                    "MIRROR_BENCHMARK_SAMPLES_N",
                    # Full Pipeline Retry Flag
                    "APPLY_FULL_PIPELINE_RETRY",
                    "EVAL_PARSE_BOXED_GROUND_TRUTH",
                    # Exemplar corpus and its synthetic/duplicate filter
                    *CORPUS_CONFIG_KEYS,
                ]
            },
            "pipeline_status": "PENDING",
            "execution_trace": [],
            "steps": {},
            "steps_alternatives": {},
            "benchmarks": {} #Store Track A results
        }
    # Which retrieval pool made this log; a resume refuses to mix pools.
    run_log["exemplar_corpus"] = signature_of_exemplar_data(exemplar_data) or corpus_signature(config)

    if distributed_enabled(config):
        record_avalai_model_provenance(run_log, config, run_mode)
        record_worker_code_provenance(run_log, config, run_mode)

    # API Manager Selection 
    def _get_api_manager(provider_name):
        manager = api_managers.get(provider_name)
        if not manager:
            raise ValueError(f"CRITICAL ERROR: API Manager '{provider_name}' is missing! Did the API cell crash or fail to initialize?")
        return manager

    provider_for_adapt = config.get('API_PROVIDER_ADAPTATION', 'gemini')
    manager_for_adapt = _get_api_manager(provider_for_adapt)
    
    provider_for_solve = config.get('API_PROVIDER_SOLVER', 'gemini')
    manager_for_solve = _get_api_manager(provider_for_solve)
    
    # Specific Manager for Evaluation
    provider_for_eval = config.get('API_PROVIDER_EVALUATOR', 'gemini')
    manager_for_eval = _get_api_manager(provider_for_eval)

    # Specific Manager for Simplification
    provider_for_simp = config.get('API_PROVIDER_SIMPLIFICATION', provider_for_adapt)
    manager_for_simp = _get_api_manager(provider_for_simp)

    # --- LAYER 1: BASE EXECUTION PHASE ---
    if config.get('APPLY_LAYER1_BASE_EXECUTION', False):
        print("\n[PRE-PROCESSING] LAYER 1: BASE EXECUTION PHASE ENABLED")
        print("  Mode: API-driven data generation with persistent combined caching")
        
        # Get experiment name for combined cache file
        experiment_name = config.get('experiment_name', 'default_experiment')
        
        # Determine if Layer 1 should be force re-executed (bypass cache)
        # Can be set via parameter OR via config flag
        do_force_layer1_reexecution = force_layer1_reexecution or config.get('FORCE_LAYER1_REEXECUTION', False)
        
        if do_force_layer1_reexecution:
            logger.info(f"🔄 Layer 1 force reexecution enabled for query #{hard_list_idx} (ignoring cache)")
        
        # Get ground truth for this query safely
        ground_truth = None

        # 1. Primary: Use explicitly provided test solutions
        if hard_solutions and hard_list_idx < len(hard_solutions):
            ground_truth = hard_solutions[hard_list_idx]
        # 2. Secondary: Check if injected into exemplar_data
        elif 'ground_truths' in exemplar_data and hard_list_idx < len(exemplar_data['ground_truths']):
            ground_truth = exemplar_data['ground_truths'][hard_list_idx]
        # 3. Fallback: Only allow fallback to training corpus IF it's a leave-one-out evaluation
        elif 'solutions' in exemplar_data:
            # SAFEGUARD: Are we actually testing the training corpus against itself?
            if config.get('hard_questions_length') == len(exemplar_data['solutions']):
                ground_truth = exemplar_data['solutions'][hard_list_idx]
            else:
                raise ValueError(
                    f"CRITICAL DATA MISALIGNMENT: Trying to evaluate test question #{hard_list_idx} "
                    f"using training corpus solution #{hard_list_idx}. Provide 'hard_solutions' to fix this."
                )
        
        if not ground_truth:
            logger.warning(f"Layer 1 enabled but no ground truth available for query #{hard_list_idx}. Skipping Layer 1.")
        else:
            # Execute Layer 1 with experiment_name for combined cache
            layer1_state = run_layer1_base_execution(
                target_query_index=hard_list_idx,
                target_query=target_query,
                ground_truth_answer=ground_truth,
                embedding_model=embedding_model,
                exemplar_questions=exemplar_data['questions'],
                exemplar_solutions=exemplar_data.get('solutions', []),
                embedded_exemplars=exemplar_data['embeddings'],
                exemplar_data=exemplar_data,
                api_manager_solve=manager_for_solve,  # CHANGED: Use Solver for generation
                api_manager_eval=manager_for_eval,    # ADDED: Use Evaluator for judgments
                config=config,
                experiment_name=experiment_name,  # Pass experiment name for combined cache
                force_reexecution=do_force_layer1_reexecution  # Force re-execution if retry
            )
            
            # Store Layer 1 state in run_log for reference
            run_log['layer1_base_execution_state'] = layer1_state
            run_log['main_question_ccs'] = summarize_main_question_ccs(layer1_state, None)
            
            # --- FIXED: Handle LAYER1_ONLY_MODE correctly regardless of success/failure ---
            if config.get('LAYER1_ONLY_MODE', False) and not config.get(
                'APPLY_LAYER1_GROUPING', False
            ):
                overall_status = layer1_state.get('overall_status', 'FAILURE')
                
                print(f"\n[LAYER 1 COMPLETE] Layer 1 Only Mode is active. Status: {overall_status}. Pipeline execution halted.")
                
                # Assign the status from Layer 1 directly to the pipeline log
                run_log['pipeline_status'] = overall_status 
                run_log['execution_mode'] = 'layer1_only'
                
                logger.info(f"Layer 1 only mode: Query #{hard_list_idx} halted with status '{overall_status}'.")
                return run_log
            
            # Otherwise, continue with the main pipeline (if LAYER1_ONLY_MODE is False)
            logger.info(f"Layer 1 completed. Status: {layer1_state.get('overall_status')}. Proceeding with main pipeline.")

    # --- LAYER 1 GROUPING: INDEPENDENT FEW-SHOT COMBINATION RUN ---
    if config.get('APPLY_LAYER1_GROUPING', False):
        print("\n[PRE-PROCESSING] LAYER 1 GROUPING ENABLED")

        grouping_ground_truth = None
        if hard_solutions and hard_list_idx < len(hard_solutions):
            grouping_ground_truth = hard_solutions[hard_list_idx]
        elif (
            'ground_truths' in exemplar_data
            and hard_list_idx < len(exemplar_data['ground_truths'])
        ):
            grouping_ground_truth = exemplar_data['ground_truths'][hard_list_idx]
        elif (
            'solutions' in exemplar_data
            and config.get('hard_questions_length') == len(exemplar_data['solutions'])
        ):
            grouping_ground_truth = exemplar_data['solutions'][hard_list_idx]

        if not grouping_ground_truth:
            grouping_state = {
                "overall_status": "FAILURE",
                "error": (
                    f"No ground-truth solution is available for grouping query "
                    f"#{hard_list_idx}."
                ),
            }
        else:
            reusable_retrieved_set = None
            if 'layer1_base_execution_state' in run_log:
                reusable_retrieved_set = run_log['layer1_base_execution_state'].get(
                    'retrieved_set'
                )
            grouping_state = run_layer1_grouping(
                target_query_index=hard_list_idx,
                target_query=target_query,
                ground_truth_answer=grouping_ground_truth,
                embedding_model=embedding_model,
                exemplar_data=exemplar_data,
                api_manager_solve=manager_for_solve,
                api_manager_eval=manager_for_eval,
                config=config,
                retrieved_set=reusable_retrieved_set,
            )

        run_log['layer1_grouping_state'] = grouping_state
        run_log['main_question_ccs'] = summarize_main_question_ccs(
            run_log.get('layer1_base_execution_state'), grouping_state
        )
        stop_after_grouping = bool(
            config.get('LAYER1_GROUPING_ONLY_MODE', False)
            or (
                config.get('APPLY_LAYER1_BASE_EXECUTION', False)
                and config.get('LAYER1_ONLY_MODE', False)
            )
        )
        if stop_after_grouping:
            grouping_status = grouping_state.get('overall_status', 'FAILURE')
            statuses = [grouping_status]
            if 'layer1_base_execution_state' in run_log:
                statuses.append(
                    run_log['layer1_base_execution_state'].get(
                        'overall_status', 'FAILURE'
                    )
                )
            if all(status == 'SUCCESS' for status in statuses):
                run_log['pipeline_status'] = 'SUCCESS'
            elif any(status in {'SUCCESS', 'PARTIAL'} for status in statuses):
                run_log['pipeline_status'] = 'PARTIAL'
            else:
                run_log['pipeline_status'] = 'FAILURE'
            run_log['execution_mode'] = (
                'layer1_and_grouping_only'
                if 'layer1_base_execution_state' in run_log
                else 'layer1_grouping_only'
            )
            logger.info(
                "Layer-1 grouping-only query #%s finished with status %s.",
                hard_list_idx,
                run_log['pipeline_status'],
            )
            return run_log

    # BEST-OF-TRANSFORMATION Pre-processing (Enhancement to best-of-N) 
    if config.get('APPLY_BEST_OF_TRANSFORMATION', False):
        print("\n[PRE-PROCESSING] BEST-OF-TRANSFORMATION ENABLED")
        
        # Step 1: Retrieve initial samples for transformation analysis
        if config.get('USE_RETRIEVAL', True):
            retrieval_result = retrieve(
                target_query, embedding_model,
                exemplar_data['questions'], exemplar_data['embeddings'],
                top_k=config.get('TOP_N_CANDIDATES_RETRIEVAL', 3),
                question_to_index_map=exemplar_data.get('question_to_index')
            )
            
            if 'trace' in retrieval_result:
                run_log['execution_trace'].extend(retrieval_result.pop('trace'))
            
            if retrieval_result['status'] == 'SUCCESS':
                retrieved_indices = retrieval_result['retrieved_indices']
                
                # Step 2: Apply best-of-transformation to each retrieved sample
                transform_result = select_best_transformations(
                    retrieved_indices=retrieved_indices,
                    target_query=target_query,
                    exemplar_data=exemplar_data,
                    embedding_model=embedding_model,
                    api_manager_adapt=manager_for_adapt,
                    api_manager_solve=manager_for_solve,
                    api_manager_eval=manager_for_eval,
                    config=config
                )
                
                if 'trace' in transform_result:
                    run_log['execution_trace'].extend(transform_result.pop('trace'))
                
                run_log['steps_alternatives']['best_of_transformation'] = transform_result
                
                if transform_result['status'] == 'SUCCESS':
                    # NEW ARCHITECTURE: Centralized Pool with Per-Sample Selection
                    evaluation_contexts = transform_result.get('evaluation_contexts', {})
                    best_candidates = transform_result.get('best_candidates', [])
                    telemetry = transform_result.get('telemetry', {})
                    
                    # Store for downstream reference
                    run_log['best_of_transformation_evaluation_contexts'] = evaluation_contexts
                    run_log['best_of_transformation_candidates'] = best_candidates
                    run_log['best_of_transformation_telemetry'] = telemetry
                    
                    # Extract candidate texts for optional use in further processing
                    candidate_texts = [c['candidate_text'] for c in best_candidates]
                    candidate_scores = [c['validation_score'] for c in best_candidates]
                    
                    run_log['best_transformations'] = candidate_texts  # For backwards compatibility
                    run_log['transformation_scores'] = candidate_scores  # For backwards compatibility
                    
                    # Log the centralized pool architecture 
                    logger.info(
                        f"Best-of-Transformation centralized pool architecture completed successfully. "
                        f"Selected {len(best_candidates)} best candidates from {len(evaluation_contexts)} retrieved samples"
                    )
                    
                    # Log pool statistics per sample
                    selections = telemetry.get('selections', {})
                    for retrieved_idx, selection_info in selections.items():
                        logger.info(
                            f"  Sample #{retrieved_idx}: "
                            f"Pool size={selection_info.get('pool_size', 'N/A')}, "
                            f"Selected index={selection_info.get('selected_index', 'N/A')}, "
                            f"Score={selection_info.get('selected_score', 'N/A'):.3f}, "
                            f"Source={selection_info.get('selected_source', 'N/A')}"
                        )
                    

                    # Integrated Mirror Re-Ranking Stage (After Transformation)
                    if config.get('APPLY_MIRROR_RERANKING', False):
                        print("\n[INTEGRATION] UNIFIED MIRROR RE-RANKING ENABLED")
                        
                        # Extract indices from best candidates for re-ranking
                        candidate_indices_for_reranking = [c['retrieved_idx'] for c in best_candidates]
                        
                        logger.info(
                            f"Applying mirror re-ranking to {len(candidate_indices_for_reranking)} "
                            f"best-of-transformation candidates"
                        )
                        
                        reranking_result = apply_mirror_reranking(
                            target_query=target_query,
                            indices_to_rerank=candidate_indices_for_reranking,
                            exemplar_data=exemplar_data,
                            api_manager_solve=manager_for_solve, # CHANGED
                            api_manager_eval=manager_for_eval,   # CHANGED
                            config=config
                        )
                        
                        if 'trace' in reranking_result:
                            run_log['execution_trace'].extend(reranking_result.pop('trace'))
                        
                        run_log['steps_alternatives']['mirror_reranking'] = reranking_result
                        
                        if reranking_result['status'] == 'SUCCESS':
                            reranked_indices = reranking_result['reranked_indices']
                            ranking_scores = reranking_result['ranking_scores']
                            
                            # Update the best_candidates ordering based on re-ranking
                            # Create a mapping from retrieved_idx to candidate for reordering
                            candidate_map = {c['retrieved_idx']: c for c in best_candidates}
                            
                            # Reorder best_candidates according to re-ranked indices
                            reranked_candidates = [
                                candidate_map[idx] for idx in reranked_indices 
                                if idx in candidate_map
                            ]
                            
                            run_log['best_of_transformation_candidates'] = reranked_candidates
                            run_log['mirror_reranking_scores'] = ranking_scores
                            
                            logger.info(
                                f"Mirror re-ranking completed successfully. "
                                f"New order: {reranked_indices}"
                            )
                            
                            # Update best_transformations for downstream compatibility
                            run_log['best_transformations'] = [c['candidate_text'] for c in reranked_candidates]
                        else:
                            logger.warning(
                                f"Mirror re-ranking failed: {reranking_result.get('error')}, "
                                f"proceeding with original candidate order"
                            )
                else:
                    logger.warning("Best-of-Transformation pre-processing failed, proceeding with standard best-of-N")
                    run_log['best_of_transformation_candidates'] = None
                    run_log['best_transformations'] = None
            else:
                logger.warning("Retrieval failed during best-of-transformation pre-processing")
                run_log['best_transformations'] = None
        else:
            logger.warning("USE_RETRIEVAL is False, cannot apply best-of-transformation")
            run_log['best_transformations'] = None

    # ALTERNATIVE: Direct Mirror Re-Ranking After Retrieval (without Best-of-Transformation) 
    if config.get('APPLY_MIRROR_RERANKING', False) and not config.get('APPLY_BEST_OF_TRANSFORMATION', False):
        if config.get('USE_RETRIEVAL', True):
            print("\n[INTEGRATION] UNIFIED MIRROR RE-RANKING ENABLED (Direct After Retrieval)")
            
            retrieval_result = retrieve(
                target_query, embedding_model,
                exemplar_data['questions'], exemplar_data['embeddings'],
                top_k=config.get('TOP_N_CANDIDATES_RETRIEVAL', 3),
                question_to_index_map=exemplar_data.get('question_to_index')
            )
            
            if 'trace' in retrieval_result:
                run_log['execution_trace'].extend(retrieval_result.pop('trace'))
            
            if retrieval_result['status'] == 'SUCCESS':
                retrieved_indices = retrieval_result['retrieved_indices']
                
                logger.info(
                    f"Applying mirror re-ranking to {len(retrieved_indices)} retrieved samples"
                )
                
                reranking_result = apply_mirror_reranking(
                    target_query=target_query,
                    indices_to_rerank=retrieved_indices,
                    exemplar_data=exemplar_data,
                    api_manager_solve=manager_for_solve,
                    api_manager_eval=manager_for_eval, 
                    config=config
                )
                
                if 'trace' in reranking_result:
                    run_log['execution_trace'].extend(reranking_result.pop('trace'))
                
                run_log['steps_alternatives']['mirror_reranking'] = reranking_result
                
                if reranking_result['status'] == 'SUCCESS':
                    # Store re-ranked indices for downstream use
                    reranked_indices = reranking_result['reranked_indices']
                    ranking_scores = reranking_result['ranking_scores']
                    
                    run_log['retrieved_indices'] = reranked_indices
                    run_log['mirror_reranking_scores'] = ranking_scores
                    
                    logger.info(
                        f"Mirror re-ranking completed. Re-ranked indices: {reranked_indices}"
                    )
                else:
                    logger.warning(
                        f"Mirror re-ranking failed: {reranking_result.get('error')}, "
                        f"proceeding with original retrieved order"
                    )
            else:
                logger.warning("Retrieval failed during mirror re-ranking")
        else:
            logger.warning("USE_RETRIEVAL is False, cannot apply mirror re-ranking directly")

    # MODE: Reverse Validation (Analogical Consistency) 
    if config.get('APPLY_REVERSE_VALIDATION', False):
        print("\n[MODE] ANALOGICAL CONSISTENCY (REVERSE VALIDATION) ACTIVATED")
        # This mode replaces the standard solve flow entirely.
        consistency_result = solve_with_analogical_consistency(
            target_query=target_query,
            exemplar_data=exemplar_data,
            embedding_model=embedding_model,
            api_manager_solve=manager_for_solve,
            api_manager_eval=manager_for_eval, 
            config=config
        )
        
        # Aggregation: Extract trace
        if 'trace' in consistency_result:
            run_log['execution_trace'].extend(consistency_result.pop('trace'))
        
        run_log['steps']['solving'] = consistency_result
        
        if consistency_result['status'] == 'SUCCESS':
            run_log['pipeline_status'] = "SUCCESS"
        else:
            run_log['pipeline_status'] = f"FAILURE: {consistency_result.get('error')}"
            
        return run_log

    # Standard Pipeline Execution (with Parallel Benchmarking & Mirroring)
    
    # SETUP FULL PIPELINE RETRY LOGIC 
    full_retry_mode = config.get('APPLY_FULL_PIPELINE_RETRY', False)
    
    if full_retry_mode and run_mode == 'full':
        if config.get("DEFER_SOLVE_STEP", False):
            logger.warning("Disabling DEFER_SOLVE_STEP because FULL_PIPELINE_RETRY is On.")
            config['DEFER_SOLVE_STEP'] = False
            
        n_pipeline_iterations = config.get("N_PASS_ATTEMPTS", 1)
        # In full retry mode, each pass is independent, so solve n=1 each time
        n_solver_attempts_per_pass = 1 
        logger.info(f"Full Pipeline Retry Enabled: Running complete pipeline {n_pipeline_iterations} times.")
    else:
        n_pipeline_iterations = 1
        n_solver_attempts_per_pass = config.get("N_PASS_ATTEMPTS", 1) 

    aggregated_solution_attempts = []
    iteration_details = []
    final_pipeline_status = "PENDING"

    # PIPELINE ITERATION LOOP
    for iteration_idx in range(n_pipeline_iterations):
        if full_retry_mode:
            print(f"\n[FULL PIPELINE ITERATION] {iteration_idx + 1}/{n_pipeline_iterations}")
            
        pipeline_halted = False
        
        # Local container for this iteration's logs
        # Structure: { "primary": {step: val}, "group_0": {step: val}, ... }
        iter_log_strategies = {}
        master_sorted_indices = []
        validation_strategies = {}


        # PHASE 1: ACQUIRE & OPTIMIZE (Retrieve + Mirror)
        if run_mode in ['full', 'intermediate']:
            # -- Step 1: Retrieve --
            retrieved_indices_initial = []
            
            if config.get('USE_RETRIEVAL', True):
                print("\n[STEP 1] RETRIEVE")
                # Fast retrieval with O(1) self-match hash map
                retrieval_result = retrieve(
                    target_query=target_query, embedding_model=embedding_model,
                    exemplar_questions=exemplar_data['questions'], embedded_exemplars=exemplar_data['embeddings'],
                    top_k=config['TOP_N_CANDIDATES_RETRIEVAL'],
                    question_to_index_map=exemplar_data.get('question_to_index')
                )
                
                # Aggregation: Extract trace
                if 'trace' in retrieval_result:
                    run_log['execution_trace'].extend(retrieval_result.pop('trace'))

                if retrieval_result['status'] == 'FAILURE':
                    final_pipeline_status = "FAILURE: Retrieval failed."
                    logger.error(final_pipeline_status)
                    print("  -> Retrieval FAILED. Halting pipeline for this query.")
                    pipeline_halted = True
                else:
                    retrieved_indices_initial = retrieval_result['retrieved_indices']
                    print(f"  -> Retrieved indices: {retrieved_indices_initial}")

            else:
                print("\n[STEP 1] RETRIEVE SKIPPED (USE_RETRIEVAL is False).")

            # Step 2: Optimization (Mirroring)
            # This creates List 2 (Master), List 3 (Base), List 4 (Redundancy)
            
            master_sorted_indices = []
            validation_strategies = {} # Will hold {'base_filtering': [...], 'redundancy_filtering': [...]}

            if not pipeline_halted:
                if config.get("APPLY_MIRROR_AS_EVALUATOR", False) and retrieved_indices_initial:
                    print("\n[STEP 2] MIRROR OPTIMIZATION ACTIVE")
                    
                    mirror_result = optimize_demonstrations_via_mirroring(
                        target_query=target_query,
                        retrieved_indices=retrieved_indices_initial,
                        exemplar_data=exemplar_data,
                        api_manager_solve=manager_for_solve, # CHANGED
                        api_manager_eval=manager_for_eval,   # ADDED
                        config=config
                    )

                    # Capture Trace
                    if 'trace' in mirror_result:
                        run_log['execution_trace'].extend(mirror_result.pop('trace'))
                    
                    run_log['steps']['mirror_optimization'] = mirror_result

                    if mirror_result['status'] == 'SUCCESS':
                        # EXTRACT THE MASTER LIST (List 2)
                        master_sorted_indices = mirror_result.get('master_sorted_indices', [])
                        # EXTRACT VALIDATION LISTS (List 3 & 4)
                        validation_strategies = mirror_result.get('strategies', {})
                        print(f"  -> Optimization Complete. Master List Count: {len(master_sorted_indices)}")
                    else:
                        logger.warning("Mirroring failed. Fallback to standard retrieval.")
                        master_sorted_indices = retrieved_indices_initial
                else:
                    # No Mirroring: Master list is just the retrieval result
                    master_sorted_indices = retrieved_indices_initial


        # PHASE 2: FORK (Track A & Track B)
        execution_tasks = []

        if not pipeline_halted and run_mode != 'solve_only':
            
            # TRACK A: BENCHMARKING (Ranking Robustness) 

            
            if config.get("APPLY_MIRROR_AS_EVALUATOR", False):
                benchmark_groups = config.get("MIRROR_BENCHMARK_GROUPS", [])
                benchmark_n = config.get("MIRROR_BENCHMARK_SAMPLES_N", 10)
                
                print(f"\n[TRACK A] BENCHMARKING (N={benchmark_n})")
                
                for group_tuple in benchmark_groups:
                    strat_name = "group_" + "_".join(map(str, group_tuple))
                    
                    # Strictly slice Master List
                    strat_indices = []
                    valid_group = True
                    for ptr in group_tuple:
                        if ptr < len(master_sorted_indices):
                            strat_indices.append(master_sorted_indices[ptr])
                        else:
                            valid_group = False
                            break
                    
                    if valid_group:
                        # Add to execution queue
                        execution_tasks.append({
                            "name": strat_name,
                            "indices": strat_indices,
                            "n_samples": benchmark_n,
                            "type": "benchmark"
                        })
                    else:
                        logger.warning(f"Skipping benchmark group {group_tuple}: Not enough items in Master List.")

            # TRACK B: VALIDATION (Feature Check)
            # Operates on 'validation_strategies' (List 3 & List 4)
            # Logic: Use whole list.
            
            if validation_strategies:
                print("\n[TRACK B] FEATURE VALIDATION (N=1)")
                
                if config.get("MIRROR_EVALUATE_BASE_FILTERING", False):
                    indices = validation_strategies.get("base_filtering", [])
                    if indices:
                        execution_tasks.append({
                            "name": "base_filtering",
                            "indices": indices,
                            "n_samples": 1,
                            "type": "validation"
                        })
                
                if config.get("MIRROR_ENABLE_REDUNDANCY_FILTER", True):
                    indices = validation_strategies.get("redundancy_filtering", [])
                    if indices:
                         # This is often the "Primary" output if redundancy is on
                        execution_tasks.append({
                            "name": "redundancy_filtering",
                            "indices": indices,
                            "n_samples": 1,
                            "type": "validation"
                        })
            
            # FALLBACK / DEFAULT 
            # If no mirroring and no benchmarking, we just run the master list as "primary"
            if not execution_tasks:
                 execution_tasks.append({
                    "name": "primary",
                    "indices": master_sorted_indices,
                    "n_samples": n_solver_attempts_per_pass,
                    "type": "primary"
                })



        # PHASE 3: EXECUTE TASKS (Adapt -> Solve)
        # If running in solve_only mode, we need to load the intermediate state differently
        if run_mode == 'solve_only':
             # In solve_only mode, we assume the log contains the necessary keys.
             # We reconstruct the task list based on available data in the existing log.
             if 'steps' in run_log and 'final_exemplars' in run_log['steps']:
                 execution_tasks.append({'name': 'primary', 'type': 'primary', 'indices': [], 'n_samples': n_solver_attempts_per_pass})
             
             if 'benchmarks' in run_log:
                 for name, benchmark_data in run_log['benchmarks'].items():
                     if not isinstance(benchmark_data, dict) or 'final_exemplars' not in benchmark_data:
                         continue
                     # Attempt to recover N from the stored log or config
                     execution_tasks.append({'name': name, 'type': 'benchmark', 'indices': [], 'n_samples': config.get("MIRROR_BENCHMARK_SAMPLES_N", 10)})
            
             if 'steps_alternatives' in run_log:
                 for name, alternative_data in run_log['steps_alternatives'].items():
                     if not isinstance(alternative_data, dict) or 'final_exemplars' not in alternative_data:
                         continue
                     execution_tasks.append({'name': name, 'type': 'validation', 'indices': [], 'n_samples': 1})

        for task in execution_tasks:
            strat_name = task['name']
            indices = task['indices']
            n_samples_for_task = task['n_samples']
            task_type = task['type']
            
            print(f"\n--- Executing Strategy: {strat_name.upper()} (Type: {task_type}, N={n_samples_for_task}) ---")
            
            local_step_log = {} 
            current_exemplars_for_step = [] 
            
            # ADAPTATION PHASE 
            if run_mode in ['full', 'intermediate']:
                if config.get('USE_RETRIEVAL'):
                    if indices == [-1]: # Zero-shot
                        current_exemplars_for_step = []
                        local_step_log['status'] = "ZERO_SHOT"
                    elif config.get('APPLY_SIMPLIFICATION', False) and config.get('SIMPLIFY_RETRIEVED_SAMPLES', False):
                        # Simplification Workflow
                        simp_result = simplify_retrieved_samples(
                            retrieved_indices=indices,
                            exemplar_questions=exemplar_data['questions'],
                            exemplar_solutions=exemplar_data['solutions'],
                            api_manager=manager_for_simp,
                            config=config
                        )
                        if 'trace' in simp_result:
                            run_log['execution_trace'].extend(simp_result.pop('trace'))
                        local_step_log['simplification_of_samples'] = simp_result
                        current_exemplars_for_step.extend(simp_result.get('simplified_exemplars', []))
                    else:
                        # Standard Adapt
                        adapt_result = adapt(
                            target_query=target_query, 
                            retrieved_indices=indices,
                            exemplar_questions=exemplar_data['questions'], 
                            exemplar_solutions=exemplar_data['solutions'],
                            api_manager=manager_for_adapt, 
                            config=config
                        )
                        if 'trace' in adapt_result:
                            run_log['execution_trace'].extend(adapt_result.pop('trace'))
                        local_step_log['adaptation'] = adapt_result
                        current_exemplars_for_step.extend(adapt_result.get('adapted_texts', []))
                        
                        # --- REVERSE TRANSFORMATION (Alternative/Complementary Branch) ---
                        if config.get('APPLY_REVERSE_TRANSFORMATION', False):
                            print(f"    -> Applying Reverse Transformation to indices {indices}...")
                            
                            rt_result = reverse_transform_and_solve(
                                target_query=target_query,
                                retrieved_indices=indices,
                                exemplar_questions=exemplar_data['questions'],
                                exemplar_solutions=exemplar_data['solutions'],
                                api_manager=manager_for_solve,  # Using solver model for final answer generation
                                config=config
                            )
                            
                            if 'trace' in rt_result:
                                run_log['execution_trace'].extend(rt_result.pop('trace'))
                            local_step_log['reverse_transformation'] = rt_result
                            
                            # If reverse transformation is successful, use its solutions as exemplars for final solve
                            if rt_result['status'] == 'SUCCESS':
                                # RT already includes solving, so we extract the solution attempts
                                # Format them as exemplars for potential further use
                                current_exemplars_for_step.extend([
                                    f"Question: Original Query\nRationale and Answer: {sol}"
                                    if isinstance(sol, str) else f"Question: Original Query\nRationale and Answer: {sol.get('error_info', {})}"
                                    for sol in rt_result.get('solution_attempts', [])
                                ])
                                
                # Store Intermediate
                iter_log_strategies[strat_name] = local_step_log
                iter_log_strategies[strat_name]['final_exemplars'] = current_exemplars_for_step

                if run_mode == 'intermediate':
                    if task_type == 'benchmark':
                        run_log['benchmarks'][strat_name] = local_step_log.copy()
                    elif task_type == 'validation':
                        run_log['steps_alternatives'][strat_name] = local_step_log.copy()

            #  SOLVE PHASE 
            if run_mode in ['full', 'solve_only']:
                # Recover exemplars if in solve_only mode
                if run_mode == 'solve_only':
                    if strat_name in iter_log_strategies:
                        current_exemplars_for_step = iter_log_strategies[strat_name]['final_exemplars']
                    elif strat_name == 'primary' and 'steps' in run_log:
                        current_exemplars_for_step = run_log['steps'].get('final_exemplars', [])
                    elif task_type == 'benchmark' and 'benchmarks' in run_log:
                         # Attempt to recover from benchmarks log if structured correctly
                         current_exemplars_for_step = run_log['benchmarks'].get(strat_name, {}).get('final_exemplars', [])
                    elif task_type == 'validation' and 'steps_alternatives' in run_log:
                         current_exemplars_for_step = run_log['steps_alternatives'].get(strat_name, {}).get('final_exemplars', [])

                current_solver_config = config.copy()
                current_solver_config['N_PASS_ATTEMPTS'] = n_samples_for_task
                
                print(f"  -> Solving {strat_name} (N={n_samples_for_task})...")
                
                # Check if reverse transformation already provided solutions
                if config.get('APPLY_REVERSE_TRANSFORMATION', False) and 'reverse_transformation' in local_step_log:
                    rt_log = local_step_log.get('reverse_transformation', {})
                    if rt_log.get('status') == 'SUCCESS':
                        # Reverse transformation already solved the problem, use its result directly
                        print("  -> Using solution from Reverse Transformation step (skipping regular solve)...")
                        solve_result = {
                            'status': 'SUCCESS',
                            'solution_attempts': rt_log.get('solution_attempts', []),
                            'trace': []
                        }
                    else:
                        # Reverse transformation failed, proceed with normal solve
                        # BRANCH: Main Question Simplification
                        if config.get('APPLY_SIMPLIFICATION', False) and config.get('SIMPLIFY_MAIN_QUESTION', False):
                             solve_result = solve_via_main_simplification(
                                target_query=target_query,
                                final_exemplars=current_exemplars_for_step,
                                api_manager=manager_for_simp,
                                config=config
                            )
                        else:
                            solve_result = solve(
                                target_query=target_query, 
                                final_exemplars=current_exemplars_for_step,
                                api_manager=manager_for_solve, 
                                config=current_solver_config
                            )
                else:
                    # Normal solve path (no reverse transformation)
                    # BRANCH: Main Question Simplification
                    if config.get('APPLY_SIMPLIFICATION', False) and config.get('SIMPLIFY_MAIN_QUESTION', False):
                         solve_result = solve_via_main_simplification(
                            target_query=target_query,
                            final_exemplars=current_exemplars_for_step,
                            api_manager=manager_for_simp,
                            config=config
                        )
                    else:
                        solve_result = solve(
                            target_query=target_query, 
                            final_exemplars=current_exemplars_for_step,
                            api_manager=manager_for_solve, 
                            config=current_solver_config
                        )
                
                if 'trace' in solve_result:
                    run_log['execution_trace'].extend(solve_result.pop('trace'))

                # STORAGE LOGIC 
                if task_type == 'benchmark':
                    if 'benchmarks' not in run_log: run_log['benchmarks'] = {}
                    # Preserve deferred intermediate data while adding solve results.
                    if run_mode == 'solve_only':
                        combined_data = run_log['benchmarks'].get(strat_name, {}).copy()
                    else:
                        combined_data = local_step_log.copy()
                    combined_data.update(solve_result)
                    run_log['benchmarks'][strat_name] = combined_data
                    
                elif task_type == 'validation':
                    if 'steps_alternatives' not in run_log: run_log['steps_alternatives'] = {}
                    if run_mode == 'solve_only':
                        combined_data = run_log['steps_alternatives'].get(strat_name, {}).copy()
                    else:
                        combined_data = {}
                    combined_data['solving'] = solve_result
                    # Also copy intermediate steps
                    if strat_name in iter_log_strategies:
                        combined_data.update(iter_log_strategies[strat_name])
                    run_log['steps_alternatives'][strat_name] = combined_data
                        
                elif task_type == 'primary':
                    # Store in main 'steps'
                    run_log['steps']['solving'] = solve_result
                    if solve_result['status'] == 'SUCCESS':
                        final_pipeline_status = "SUCCESS"
                    else:
                        final_pipeline_status = "FAILURE"
                    
                    if 'solution_attempts' in solve_result:
                        aggregated_solution_attempts.extend(solve_result['solution_attempts'])

        # Update logs for iteration
        if full_retry_mode:
            iteration_details.append({
                "iteration": iteration_idx,
                "steps": iter_log_strategies,
                "primary_solve": run_log['steps'].get('solving', {})
            })
            # Update main steps from primary
            if "primary" in iter_log_strategies:
                 run_log['steps'].update(iter_log_strategies["primary"])
        else:
            # Update main steps from primary
            if "primary" in iter_log_strategies:
                run_log['steps'].update(iter_log_strategies["primary"])
            elif "redundancy_filtering" in iter_log_strategies:
                run_log['steps'].update(iter_log_strategies["redundancy_filtering"])

    # Final Aggregation
    if run_mode == 'intermediate' and final_pipeline_status == 'PENDING':
        final_pipeline_status = 'INTERMEDIATE_COMPLETE'

    run_log['pipeline_status'] = final_pipeline_status
    if full_retry_mode:
        run_log['full_pipeline_iterations_data'] = iteration_details
    
    # Consolidate all solution attempts (strings) for the evaluator
    all_solution_texts = [attempt for attempt in aggregated_solution_attempts if isinstance(attempt, str)]
    run_log['llm_final_solution_attempts_texts'] = all_solution_texts
    
    if 'solving' in run_log['steps'] and aggregated_solution_attempts:
        run_log['steps']['solving']['solution_attempts'] = aggregated_solution_attempts

    logger.info(f"--- Pipeline finished for Query #{hard_list_idx} with status: {run_log['pipeline_status']} ---")
    return run_log


def _log_query_index(run_log: Dict[str, Any]) -> Optional[int]:
    value = run_log.get("target_query_original_hard_list_idx")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# A question with an API call that failed for good (src/batching.py) is saved
# with this status, and a resumed run redoes it instead of skipping its log.
API_FAILURE_STATUS = "FAILED_API_ERRORS"


def _done_indices(run_logs: List[Dict[str, Any]]) -> set:
    """The questions a resumed run skips: every logged one but API failures."""
    return {
        log['target_query_original_hard_list_idx'] for log in run_logs
        if log.get('pipeline_status') != API_FAILURE_STATUS
    }


def _deferred_logs_by_index(run_logs: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Keep one log per question of a deferred run, in run-log order.

    Pending INTERMEDIATE_COMPLETE logs stay until their solve step replaces
    them. A solved log is never replaced by a pending duplicate, which older
    code appended when it reran phase 1 for questions it had already solved.
    """
    logs_by_index: Dict[int, Dict[str, Any]] = {}
    for log in run_logs:
        index = log['target_query_original_hard_list_idx']
        current = logs_by_index.get(index)
        if (
            current is not None
            and current.get('pipeline_status') != 'INTERMEDIATE_COMPLETE'
            and log.get('pipeline_status') == 'INTERMEDIATE_COMPLETE'
        ):
            continue
        logs_by_index[index] = log
    return logs_by_index


def _run_pipeline_items_in_batches(
    items: List[QuestionWorkItem],
    existing_logs: List[Dict[str, Any]],
    log_file_path: str,
    experiment_name: str,
    phase_name: str,
    run_mode: str,
    current_config: Dict[str, Any],
    embedding_model: SentenceTransformer,
    exemplar_data: Dict[str, Any],
    api_managers: Dict[str, Any],
    hard_solutions: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """Run a phase in fixed batches and commit logs/cache only at batch boundaries."""
    logs_by_index = {
        query_index: log for log in existing_logs
        if (query_index := _log_query_index(log)) is not None
    }
    unindexed_logs = [log for log in existing_logs if _log_query_index(log) is None]

    def worker(item: QuestionWorkItem) -> Dict[str, Any]:
        # The solve step updates its existing log in place, so it gets a copy:
        # if it raises, the commit still has the untouched pending log.
        return run_pipeline_for_single_query(
            hard_list_idx=item.index,
            target_query=item.question,
            config=current_config,
            embedding_model=embedding_model,
            exemplar_data=exemplar_data,
            api_managers=api_managers,
            run_mode=run_mode,
            existing_log=copy.deepcopy(item.existing_log),
            hard_solutions=hard_solutions,
        )

    def commit(results: List[QuestionResult], batch_id: str, batch_number: int) -> None:
        
        # --- NEW: Print a clean summary to the console! ---
        print(f"\n{'='*70}")
        print(f"[COMPLETED] BATCH {batch_number} [Phase: {phase_name.upper()}]")
        for result in results:
            q_idx = result.item.index
            
            # Safely get status without crashing
            if isinstance(result.value, dict):
                status_from_value = result.value.get("pipeline_status", "UNKNOWN")
            else:
                status_from_value = "UNKNOWN"
                
            status = result.terminal_status or status_from_value
            elapsed = round(result.elapsed_seconds, 2)
            
            # Add some nice color/icons based on status
            is_error = "FAIL" in status.upper() or "ERROR" in status.upper()
            icon = "[OK]" if "SUCCESS" in status else "[FAIL]" if is_error else "[PARTIAL]"
            
            print(f"  {icon} [Q#{q_idx}] Status: {status} ({elapsed}s)")
            
            # If the thread crashed, print the actual error message!
            if is_error and isinstance(result.value, dict) and "batch_error" in result.value:
                error_msg = result.value["batch_error"].get("message", "Unknown error")
                print(f"      ↳ ERROR DETAILS: {error_msg}")
            if isinstance(result.value, dict) and result.value.get("api_failures"):
                failure = result.value["api_failures"][0]
                print(
                    f"      ↳ {len(result.value['api_failures'])} API call(s) failed for good, e.g. "
                    f"{failure.get('error_type')}: {failure.get('error_message')}. "
                    "A rerun redoes this question."
                )

        print(f"{'='*70}\n")

        # (The rest of your original commit logic stays exactly the same)
        for result in results:
            run_log = result.value
            api_failures = run_log.get("api_failures")
            if (
                run_mode == "solve_only"
                and (run_log.get("pipeline_status") == "FAILED_WORKER_EXCEPTION" or api_failures)
                and result.item.existing_log is not None
            ):
                # A raised or incomplete solve step has no outcome to save, and
                # the pending log holds the costly intermediate results. It stays
                # pending with the error attached, so the next run retries its
                # solve step.
                errors = {key: run_log[key] for key in ("batch_error", "api_failures") if key in run_log}
                run_log = {**result.item.existing_log, **errors}
            elif api_failures:
                run_log["pipeline_status"] = API_FAILURE_STATUS
            run_log["batch_metadata"] = {
                "batch_id": batch_id,
                "phase": phase_name,
                "terminal_status": result.terminal_status,
                "elapsed_seconds": round(result.elapsed_seconds, 3),
            }
            logs_by_index[result.item.index] = run_log

        committed_logs = [logs_by_index[index] for index in sorted(logs_by_index)] + unindexed_logs
        if not save_json_atomic(committed_logs, log_file_path):
            raise RuntimeError(f"Could not commit batch {batch_id} run log: {log_file_path}")

        layer1_states = {
            result.item.index: result.value["layer1_base_execution_state"]
            for result in results
            if isinstance(result.value.get("layer1_base_execution_state"), dict)
        }
        
        if layer1_states:
            top_k = current_config.get("TOP_N_CANDIDATES_RETRIEVAL", 5)
            n_candidates = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N") or current_config.get("LAYER1_N_CANDIDATES") or top_k
            cache_dir = current_config.get("LAYER1_CACHE_DIR", current_config.get("RESULTS_DIR"))
            cache_path = _get_cache_path(
                cache_dir,
                _get_cache_filename(
                    top_k,
                    n_candidates,
                    experiment_name,
                    current_config.get("LAYER1_ZERO_SHOT_CANDIDATES_N", 0),
                ),
            )
            if not _save_cached_states_batch(cache_path, layer1_states, top_k, n_candidates, experiment_name, batch_id):
                raise RuntimeError(f"Could not commit Layer-1 cache for batch {batch_id}")

        try:
            periodic_batch_sync_check(batch_number - 1, current_config)
        except Exception as sync_error:
            manifest = current_config.get("_DISTRIBUTED_MANIFEST")
            if distributed_enabled(current_config) and isinstance(manifest, dict):
                try:
                    progress = _distributed_progress_for_experiment(
                        current_config, experiment_name, committed_logs, manifest
                    )
                    write_worker_status(
                        current_config,
                        "SYNC_ERROR",
                        manifest=manifest,
                        experiment_progress={experiment_name: progress},
                        message=(
                            "Local batch commit succeeded, but its remote checkpoint failed; "
                            "no later batch was started."
                        ),
                    )
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Could not write local distributed SYNC_ERROR status."
                    )
            raise sync_error

    BatchCoordinator(current_config, experiment_name, phase_name).run(items, worker, commit)
    return [logs_by_index[index] for index in sorted(logs_by_index)] + unindexed_logs


_WORKER_IDENTITY_KEYS = (
    "DISTRIBUTED_WORKER_ID", "RESULTS_DIR", "LAYER1_CACHE_DIR", "LOGS_DIR", "OUTPUTS_DIR",
    "_DISTRIBUTED_RUN_ROOT", "_DISTRIBUTED_WORKER_ROOT", "_DISTRIBUTED_MANIFEST_PATH",
    "_DISTRIBUTED_WORKER_STATUS_PATH",
)


def _move_log_files_out_of_worker_folders(global_config: Dict[str, Any]) -> None:
    """Point log files opened inside workers/worker-NNN/ to <run root>/notebook_logs/.

    The notebook opens its log files after configure_worker_paths, i.e. inside
    one worker's folder, and a sequential run deletes each finished worker's
    folder. Writing on into a deleted file would use disk that nothing shows,
    uploads or frees.
    """
    import logging as _logging
    from pathlib import Path

    run_root = Path(str(global_config.get("BASE_OUTPUT_DIR") or ".")).resolve() / "distributed_runs" / str(
        global_config["DISTRIBUTED_RUN_ID"])
    workers_root = str((run_root / "workers").resolve()) + os.sep
    safe_dir = run_root / "notebook_logs"
    loggers = [_logging.getLogger()] + [
        item for item in _logging.Logger.manager.loggerDict.values() if isinstance(item, _logging.Logger)
    ]
    for one_logger in loggers:
        for handler in list(one_logger.handlers):
            if not isinstance(handler, _logging.FileHandler):
                continue
            if not os.path.realpath(handler.baseFilename).startswith(workers_root):
                continue
            safe_dir.mkdir(parents=True, exist_ok=True)
            handler.acquire()
            try:
                if handler.stream:
                    handler.stream.close()
                handler.baseFilename = str(safe_dir / os.path.basename(handler.baseFilename))
                handler.stream = handler._open()
            finally:
                handler.release()
            print(f"Log file moved out of the worker folders: {handler.baseFilename}")


class _DiscardedResults(dict):
    """run_experiments' result dict for one worker of a sequential run: stores nothing."""

    def __setitem__(self, key, value):
        pass


def _usage_line(global_config: Dict[str, Any]) -> str:
    """Free disk under BASE_OUTPUT_DIR and this process's resident memory."""
    import shutil

    parts = []
    try:
        free = shutil.disk_usage(global_config.get("BASE_OUTPUT_DIR") or ".").free
        parts.append(f"disk free {free / 1024 ** 3:.1f} GiB")
    except OSError:
        pass
    try:
        import psutil
        parts.append(f"RAM used by this process {psutil.Process().memory_info().rss / 1024 ** 3:.2f} GiB")
    except Exception:
        pass
    return ", ".join(parts) or "usage unavailable"


def _release_worker_memory_and_disk(global_config: Dict[str, Any]) -> None:
    """Free one finished worker before the next one: its local shard and caches.

    Called only after the worker's final checkpoint was committed to Hugging
    Face AND verified there file by file (verify_distributed_worker_uploaded),
    so deleting the local worker directory loses nothing; only the shared
    manifest stays on disk.
    """
    import shutil

    worker_root = global_config.get("_DISTRIBUTED_WORKER_ROOT")
    if worker_root and os.path.isdir(worker_root):
        try:
            shutil.rmtree(worker_root)
            print(f"Removed the local copy of the finished worker: {worker_root}")
        except OSError as error:
            print(f"WARNING: could not fully remove {worker_root} (already on Hugging Face): {error}")
    # Per-question embeddings of the finished worker's questions, and the
    # answer bank loaded from its results folder (kept per path otherwise).
    from src import pipeline_steps
    from src.answer_bank import forget_answer_bank
    pipeline_steps._QUERY_EMBEDDING_CACHE.clear()
    forget_answer_bank(global_config)
    for key in (
        "_DISTRIBUTED_MANIFEST",
        "_DISTRIBUTED_ALLOWED_QUERY_INDICES",
        "_DISTRIBUTED_LAST_WORKER_STATE",
    ):
        global_config.pop(key, None)
    _release_process_memory()
    print(f"Worker released: {_usage_line(global_config)}.")


def _release_process_memory() -> None:
    """gc + malloc_trim (freed JSON heap pages back to the OS) + empty CUDA cache."""
    release_freed_memory()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _sequential_worker_ids(global_config: Dict[str, Any]) -> List[int]:
    """Worker ids for DISTRIBUTED_SEQUENTIAL_ALL_WORKERS, from DISTRIBUTED_SEQUENTIAL_WORKER_RANGE.

    None means every worker; [first, last] means first..last inclusive.
    """
    worker_count = int(global_config["DISTRIBUTED_WORKER_COUNT"])
    worker_range = global_config.get("DISTRIBUTED_SEQUENTIAL_WORKER_RANGE")
    if worker_range is None:
        return list(range(worker_count))
    if (
        not isinstance(worker_range, (list, tuple))
        or len(worker_range) != 2
        or not all(isinstance(value, int) and not isinstance(value, bool) for value in worker_range)
    ):
        raise DistributedExecutionError(
            "DISTRIBUTED_SEQUENTIAL_WORKER_RANGE must be None or [first, last] worker ids, "
            f"e.g. [5, 9]; got {worker_range!r}."
        )
    first, last = worker_range
    if not 0 <= first <= last < worker_count:
        raise DistributedExecutionError(
            f"DISTRIBUTED_SEQUENTIAL_WORKER_RANGE {list(worker_range)} must satisfy "
            f"0 <= first <= last <= {worker_count - 1} (DISTRIBUTED_WORKER_COUNT={worker_count})."
        )
    return list(range(first, last + 1))


def _run_distributed_workers_sequentially(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    hard_questions: List[str],
    embedding_model: SentenceTransformer,
    exemplar_data: Dict[str, Any],
    api_managers: Dict[str, Any],
    hard_solutions: Optional[List[str]],
) -> Dict[str, List[Dict]]:
    """Run workers of one distributed run, one after another, in this notebook.

    The workers are DISTRIBUTED_SEQUENTIAL_WORKER_RANGE [first, last] (both
    included), or every worker 0..WORKER_COUNT-1 when it is None.

    Each worker goes through the normal single-worker path (restore its shard
    from Hugging Face, resume, checkpoint every batch, write its final status).
    A worker whose remote status is already COMPLETE is skipped without
    downloading its shard. After a worker ends, its local files and in-memory
    state are released before the next worker is restored. The Kaggle session
    clock is shared, so no new worker starts after the soft time limit.
    The same worker id must not run in another notebook at the same time.
    """
    worker_count = int(global_config["DISTRIBUTED_WORKER_COUNT"])
    worker_ids = _sequential_worker_ids(global_config)
    # The worker id and its paths always change together; the notebook's own
    # values come back afterwards (also after an error).
    saved_identity = {
        key: global_config[key] for key in _WORKER_IDENTITY_KEYS if key in global_config
    }
    states: Dict[int, str] = {}
    _move_log_files_out_of_worker_folders(global_config)
    print(
        f"Sequential distributed run: workers {worker_ids[0]}..{worker_ids[-1]} "
        f"(of 0..{worker_count - 1}) of {global_config.get('DISTRIBUTED_RUN_ID')} "
        "will run one after another."
    )
    # Downloads through hf_xet may keep a chunk cache (up to 10 GB) under
    # ~/.cache; each shard is downloaded once, so the cache only costs disk.
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    global_config["_DISTRIBUTED_SEQUENTIAL_ACTIVE"] = True
    try:
        for worker_id in worker_ids:
            global_config["DISTRIBUTED_WORKER_ID"] = worker_id
            if stop_new_batches_due(global_config):
                print(
                    f"Soft Kaggle session limit reached; worker {worker_id} and later "
                    "are left for the next session."
                )
                break
            if remote_distributed_worker_state(global_config) == "COMPLETE":
                states[worker_id] = "COMPLETE"
                print(f"Worker {worker_id} is already COMPLETE on Hugging Face; skipping it.")
                continue
            print(f"\n===== Sequential distributed run: starting worker {worker_id}/{worker_count - 1} =====")
            run_experiments(
                experiment_configs, global_config, hard_questions, embedding_model,
                exemplar_data, api_managers, hard_solutions,
            )
            state = global_config.get("_DISTRIBUTED_LAST_WORKER_STATE")
            if state is None:
                raise DistributedExecutionError(
                    f"Worker {worker_id} returned without writing its final status."
                )
            states[worker_id] = state
            # Delete nothing until the Hub holds exactly the local files. A
            # mismatch (e.g. a log line written after the final sync) gets one
            # more upload; a second mismatch stops here and keeps the files.
            try:
                verify_distributed_worker_uploaded(global_config)
            except DistributedSyncError as error:
                print(f"Upload check failed ({error}); uploading worker {worker_id} again.")
                sync_workspace_to_hub(global_config)
                verify_distributed_worker_uploaded(global_config)
            _release_worker_memory_and_disk(global_config)
            if state == "PAUSED_TIME_LIMIT":
                break
    finally:
        global_config.pop("_DISTRIBUTED_SEQUENTIAL_ACTIVE", None)
        for key in _WORKER_IDENTITY_KEYS:
            if key in saved_identity:
                global_config[key] = saved_identity[key]
            else:
                global_config.pop(key, None)
    summary = ", ".join(f"worker {wid}={state}" for wid, state in sorted(states.items()))
    pending = [wid for wid in worker_ids if states.get(wid) != "COMPLETE"]
    print(f"Sequential distributed run finished: {summary or 'no worker ran'}.")
    if pending:
        print(
            f"Not complete yet: workers {pending}. Rerun this notebook with the same "
            "run id to continue them."
        )
    else:
        if len(worker_ids) == worker_count:
            print("Every worker is COMPLETE; run the finalizer notebook next.")
        else:
            print(
                f"Workers {worker_ids[0]}..{worker_ids[-1]} are COMPLETE; run the finalizer "
                "once the other workers are COMPLETE too."
            )
    global_config["_DISTRIBUTED_SEQUENTIAL_WORKER_STATES"] = states
    return {}


def run_experiments(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    hard_questions: List[str],
    embedding_model: SentenceTransformer,
    exemplar_data: Dict[str, Any],
    api_managers: Dict[str, Any],
    hard_solutions: Optional[List[str]] = None
) -> Dict[str, List[Dict]]:
    """
    Orchestrates running multiple experiments with different configurations.
    Supports both standard and cross-experiment deferred execution modes.
    """
    logger = logging.getLogger(__name__)
    # A sequential multi-worker run discards the returned logs, so keeping each
    # finished experiment's full logs here would only hold RAM until the end.
    all_results = (
        _DiscardedResults() if global_config.get("_DISTRIBUTED_SEQUENTIAL_ACTIVE") else {}
    )
    distributed_manifest: Optional[Dict[str, Any]] = None
    distributed_experiment_configs = list(experiment_configs)

    for exp_overrides in experiment_configs:
        effective_config = _merge_experiment_config(global_config, exp_overrides)
        _reject_removed_feature_flags(effective_config)
    _require_target_questions(hard_questions)
    _check_api_routing(experiment_configs, global_config, api_managers)
    _require_standard_pipeline_managers(experiment_configs, global_config, api_managers)
    _check_api_batching(experiment_configs, global_config, api_managers)
    _check_exemplar_corpus(experiment_configs, global_config, exemplar_data, hard_questions)

    if distributed_enabled(global_config):
        if global_config.get("DISTRIBUTED_FINALIZER_MODE", False):
            raise DistributedExecutionError(
                "DISTRIBUTED_FINALIZER_MODE=True cannot call run_experiments; call "
                "finalize_distributed_experiments instead."
            )
        if (
            global_config.get("DISTRIBUTED_SEQUENTIAL_ALL_WORKERS", False)
            and not global_config.get("_DISTRIBUTED_SEQUENTIAL_ACTIVE", False)
        ):
            return _run_distributed_workers_sequentially(
                experiment_configs, global_config, hard_questions, embedding_model,
                exemplar_data, api_managers, hard_solutions,
            )
        distributed_manifest = _prepare_distributed_worker(
            global_config,
            experiment_configs,
            hard_questions,
            hard_solutions,
            exemplar_data,
        )
    
    # ADDED THIS LINE TO MAKE THE SAFEGUARD WORK 
    global_config['hard_questions_length'] = len(hard_questions)

    # SPECIAL CASE: Transformation Dataset Construction
    transformation_ds_configs = [
        exp for exp in experiment_configs
        if _merge_experiment_config(global_config, exp).get(
            "APPLY_TRANSFORMATION_DATASET_CONSTRUCTION"
        )
    ]
    experiment_configs = [
        exp for exp in experiment_configs
        if not _merge_experiment_config(global_config, exp).get(
            "APPLY_TRANSFORMATION_DATASET_CONSTRUCTION"
        )
    ]

    if transformation_ds_configs:
        logger.info(
            "Found %s Transformation Dataset Construction config(s); running them now.",
            len(transformation_ds_configs),
        )
        from src.transformation_dataset_builder import build_transformation_dataset

        for exp_overrides in transformation_ds_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get(
                "experiment_name", "transformation_dataset_construction"
            )
            logger.info("--- Transformation Dataset Construction '%s' starting ---", exp_name)

            ds_results = build_transformation_dataset(
                hard_questions=hard_questions,
                hard_solutions=hard_solutions,
                exemplar_data=exemplar_data,
                embedding_model=embedding_model,
                api_managers=api_managers,
                config=current_config,
            )
            all_results[exp_name] = ds_results
            logger.info("--- Transformation Dataset Construction '%s' finished ---", exp_name)

    if not experiment_configs:
        if distributed_manifest is not None:
            _finalize_distributed_worker_status(
                global_config, distributed_experiment_configs, distributed_manifest
            )
        return all_results
        
    # SPECIAL CASE: Core-Preserving Simplification Phase 1 & Phase 2
    phase1_configs = [
        exp for exp in experiment_configs
        if _merge_experiment_config(global_config, exp).get("APPLY_CORE_SIMP_PHASE1")
    ]
    phase2_configs = [
        exp for exp in experiment_configs
        if _merge_experiment_config(global_config, exp).get("APPLY_CORE_SIMP_PHASE2")
    ]
    
    # Update normal_configs to exclude Phase 1 and Phase 2 configs from the standard pipeline
    experiment_configs = [
        exp for exp in experiment_configs
        if not (
            _merge_experiment_config(global_config, exp).get("APPLY_CORE_SIMP_PHASE1")
            or _merge_experiment_config(global_config, exp).get("APPLY_CORE_SIMP_PHASE2")
        )
    ]


    # EXECUTE PHASE 1: Build the Donor Dataset
    if phase1_configs:
        logger.info(f"Found {len(phase1_configs)} Core Simplification Phase 1 config(s); running them now.")
        from src.core_simplification import execute_core_simplification_phase1
        
        for exp_overrides in phase1_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get("experiment_name", "core_simp_phase1")
            
            logger.info(f"--- Core Simplification Phase 1 '{exp_name}' starting ---")
            
            solver_mgr = api_managers.get(current_config.get("API_PROVIDER_SOLVER", "gemini"))
            eval_mgr = api_managers.get(current_config.get("API_PROVIDER_EVALUATOR", "gemini"))
            
            full_logs = execute_core_simplification_phase1(
                hard_questions=hard_questions,
                hard_solutions=hard_solutions,
                exemplar_data=exemplar_data,
                api_manager_solve=solver_mgr,
                api_manager_eval=eval_mgr,
                config=current_config,
            )

            dataset_filename = current_config.get("CORE_SIMP_DATASET_NAME", "core_simp_dataset.json")
            dataset_path = os.path.join(current_config['RESULTS_DIR'], dataset_filename)
            successful_samples = load_json(dataset_path) or []

            all_results[exp_name] = full_logs
            logger.info(f"--- Phase 1 '{exp_name}' finished. Saved {len(successful_samples)} verified samples. ---")

    # EXECUTE PHASE 2: Analogical Evaluation (The 3 Branches)
    if phase2_configs and distributed_manifest is None:
        logger.info(f"Found {len(phase2_configs)} Core Simplification Phase 2 config(s); running them now.")
        from src.core_simplification_layer2 import execute_core_simplification_phase2
        
        for exp_overrides in phase2_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get("experiment_name", "core_simp_phase2")
            
            logger.info(f"--- Core Simplification Phase 2 '{exp_name}' starting ---")
            
            phase2_results = execute_core_simplification_phase2(
                hard_questions=hard_questions,
                hard_solutions=hard_solutions,
                exemplar_data=exemplar_data,
                embedding_model=embedding_model,
                api_managers=api_managers,
                config=current_config
            )
            
            all_results[exp_name] = phase2_results
            logger.info(f"--- Phase 2 '{exp_name}' finished. ---")
    elif phase2_configs:
        logger.info(
            "Core Simplification Phase 2 is deferred until the finalizer has "
            "strictly merged all Phase 1 donor shards."
        )

    # SPECIAL CASE: Merging Dataset Construction
    merging_ds_configs = [
        exp for exp in experiment_configs
        if _merge_experiment_config(global_config, exp).get(
            "APPLY_MERGING_DATASET_CONSTRUCTION"
        )
    ]
    # Update experiment_configs to exclude merging configs from the standard pipeline
    experiment_configs = [
        exp for exp in experiment_configs
        if not _merge_experiment_config(global_config, exp).get(
            "APPLY_MERGING_DATASET_CONSTRUCTION"
        )
    ]

    if merging_ds_configs:
        logger.info(f"Found {len(merging_ds_configs)} Merging Dataset Construction config(s); running them now.")
        # We will create this file in the next step!
        from src.merging_dataset_builder import build_merging_dataset
        
        for exp_overrides in merging_ds_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get("experiment_name", "merging_dataset_construction")
            
            logger.info(f"--- Merging Dataset Construction '{exp_name}' starting ---")
            
            # Pass everything to the new dataset builder
            ds_results = build_merging_dataset(
                hard_questions=hard_questions,
                hard_solutions=hard_solutions,
                exemplar_data=exemplar_data,
                embedding_model=embedding_model,
                api_managers=api_managers,
                config=current_config
            )
            
            all_results[exp_name] = ds_results
            logger.info(f"--- Merging Dataset Construction '{exp_name}' finished. ---")

    # If there are no normal experiments left to run, return early
    if not experiment_configs:
        if distributed_manifest is not None:
            _finalize_distributed_worker_status(
                global_config, distributed_experiment_configs, distributed_manifest
            )
        return all_results
        
        
    is_cross_experiment_defer_enabled = any(
        exp.get('DEFER_SOLVE_STEP', False) for exp in experiment_configs
    )

    if is_cross_experiment_defer_enabled:
        logger.info("Cross-experiment deferred mode is ENABLED. Running in two phases.")
        print("\n" + "#"*25 + " PHASE 1: EXECUTING INTERMEDIATE STEPS FOR ALL EXPERIMENTS " + "#"*25)
        
        # PHASE 1: Intermediate Steps for ALL experiments 
        for exp_overrides in experiment_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get("experiment_name", "unnamed_experiment")
            
            # Only run intermediate steps for experiments that are actually deferred
            if not current_config.get('DEFER_SOLVE_STEP', False):
                logger.warning(f"Experiment '{exp_name}' does not have DEFER_SOLVE_STEP enabled. It will be SKIPPED in this run.")
                continue

            logger.info(f"########## Starting Phase 1 (Intermediate) for Experiment: {exp_name} ##########")
            log_file_path = os.path.join(global_config['RESULTS_DIR'], f"{exp_name}_run_log.json")

            # A pending log needs only its solve step and a solved log is done,
            # so phase 1 skips every question that already has a log, except
            # one saved with API calls that failed for good.
            run_logs = list(_deferred_logs_by_index(load_json(log_file_path) or []).values())
            completed_intermediate_indices = _done_indices(run_logs)
            queries_to_process = [(idx, q) for idx, q in enumerate(hard_questions) if idx not in completed_intermediate_indices]

            if queries_to_process:
                if current_config.get("BATCH_PROCESSING_ENABLED", False):
                    run_logs = _run_pipeline_items_in_batches(
                        items=[QuestionWorkItem(index=index, question=question) for index, question in queries_to_process],
                        existing_logs=run_logs,
                        log_file_path=log_file_path,
                        experiment_name=exp_name,
                        phase_name="intermediate",
                        run_mode="intermediate",
                        current_config=current_config,
                        embedding_model=embedding_model,
                        exemplar_data=exemplar_data,
                        api_managers=api_managers,
                        hard_solutions=hard_solutions,
                    )
                else:
                    for loop_idx, (original_idx, query_text) in enumerate(tqdm(queries_to_process, desc=f"{exp_name} - Phase 1: Intermediate")):
                        intermediate_log = run_pipeline_for_single_query(
                            hard_list_idx=original_idx, target_query=query_text, config=current_config,
                            embedding_model=embedding_model, exemplar_data=exemplar_data, api_managers=api_managers,
                            run_mode='intermediate', hard_solutions=hard_solutions,
                        )
                        run_logs.append(intermediate_log)
                        save_json(run_logs, log_file_path)
                        if 'layer1_base_execution_state' in intermediate_log:
                            l1_state = intermediate_log['layer1_base_execution_state']
                            t_k = current_config.get("TOP_N_CANDIDATES_RETRIEVAL", 5)
                            n_cands = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
                            if n_cands is None: n_cands = current_config.get("LAYER1_N_CANDIDATES")
                            if n_cands is None: n_cands = t_k
                            c_dir = current_config.get("LAYER1_CACHE_DIR", current_config.get("RESULTS_DIR"))
                            c_file = _get_cache_filename(
                                t_k, n_cands, exp_name,
                                current_config.get("LAYER1_ZERO_SHOT_CANDIDATES_N", 0)
                            )
                            _save_cached_state(_get_cache_path(c_dir, c_file), original_idx, l1_state, t_k, n_cands, exp_name)
                        periodic_sync_check(loop_idx, current_config)
            else:
                logger.info(f"All intermediate steps for '{exp_name}' are already complete.")

        print("\n" + "#"*25 + " PHASE 1 COMPLETE " + "#"*25)
        print("\n" + "#"*25 + " PHASE 2: EXECUTING FINAL SOLVE STEPS FOR ALL EXPERIMENTS " + "#"*25)

        # --- PHASE 2: Final Solving Steps for ALL experiments ---
        for exp_overrides in experiment_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get("experiment_name", "unnamed_experiment")

            # Only run solve steps for experiments that are deferred
            if not current_config.get('DEFER_SOLVE_STEP', False):
                continue
            
            logger.info(f"########## Starting Phase 2 (Solving) for Experiment: {exp_name} ##########")
            log_file_path = os.path.join(global_config['RESULTS_DIR'], f"{exp_name}_run_log.json")

            intermediate_logs = load_json(log_file_path) or []
            # Pending logs stay in every save until solved, so a phase 2 that
            # stops early leaves them for the next run.
            logs_map = _deferred_logs_by_index(intermediate_logs)
            logs_to_solve = [log for log in logs_map.values() if log.get('pipeline_status') == 'INTERMEDIATE_COMPLETE']

            if logs_to_solve:
                if current_config.get("BATCH_PROCESSING_ENABLED", False):
                    final_logs = _run_pipeline_items_in_batches(
                        items=[QuestionWorkItem(index=log['target_query_original_hard_list_idx'], question=log['target_query_text'], existing_log=log) for log in logs_to_solve],
                        existing_logs=list(logs_map.values()),
                        log_file_path=log_file_path,
                        experiment_name=exp_name,
                        phase_name="solve",
                        run_mode="solve_only",
                        current_config=current_config,
                        embedding_model=embedding_model,
                        exemplar_data=exemplar_data,
                        api_managers=api_managers,
                        hard_solutions=hard_solutions,
                    )
                else:
                    for loop_idx, log_to_solve in enumerate(tqdm(logs_to_solve, desc=f"{exp_name} - Phase 2: Solving")):
                        original_idx = log_to_solve['target_query_original_hard_list_idx']
                        query_text = log_to_solve['target_query_text']
                        completed_log = run_pipeline_for_single_query(
                            hard_list_idx=original_idx, target_query=query_text, config=current_config,
                            embedding_model=embedding_model, exemplar_data=exemplar_data, api_managers=api_managers,
                            run_mode='solve_only', existing_log=log_to_solve, hard_solutions=hard_solutions,
                        )
                        logs_map[original_idx] = completed_log
                        save_json(list(logs_map.values()), log_file_path)
                        periodic_sync_check(loop_idx, current_config)
                    final_logs = list(logs_map.values())
            else:
                 logger.info(f"All solve steps for '{exp_name}' are already complete.")
                 final_logs = intermediate_logs
            
            save_json(final_logs, log_file_path)
            all_results[exp_name] = final_logs
            logger.info(f"########## Finished Experiment: {exp_name} ##########")

            # --- AUTOMATIC LAYER 2 EXECUTION ---
            if (
                current_config.get('APPLY_LAYER2_ANALYSIS', False)
                and distributed_manifest is None
            ):
                print("\n" + "#"*25 + f" STARTING LAYER 2 ANALYSIS FOR: {exp_name} " + "#"*25)
                
                layer2_cfg = current_config.get('LAYER2_CONFIG', {})
                l2_out_dir = os.path.join(global_config['RESULTS_DIR'], f"{exp_name}_layer2_analytics")
                
                top_k_val = current_config.get('TOP_N_CANDIDATES_RETRIEVAL', 3)
                n_cand_val = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
                if n_cand_val is None: n_cand_val = current_config.get("LAYER1_N_CANDIDATES")
                if n_cand_val is None: n_cand_val = top_k_val
                
                solver_mgr = api_managers.get(current_config.get("API_PROVIDER_SOLVER", "gemini"))
                eval_mgr = api_managers.get(current_config.get("API_PROVIDER_EVALUATOR", "gemini"))
                
                run_layer2_complete_pipeline(
                    layer1_cache_dir=global_config.get('LAYER1_CACHE_DIR', global_config['RESULTS_DIR']),
                    layer2_output_dir=l2_out_dir,
                    experiment_name=exp_name,
                    api_manager_solve=solver_mgr,
                    api_manager_eval=eval_mgr,
                    layer2_config_dict=layer2_cfg,
                    top_k=top_k_val,
                    n_candidates=n_cand_val,
                    global_config=current_config,
                    exemplar_data=exemplar_data,       
                    hard_questions=hard_questions,      
                    hard_solutions=hard_solutions
                )
                
                print("#"*25 + f" LAYER 2 ANALYSIS COMPLETE FOR: {exp_name} " + "#"*25)
            # -----------------------------------

        print("\n" + "#"*25 + " PHASE 2 COMPLETE. ALL EXPERIMENTS FINISHED. " + "#"*25)

    else:
        # Original Mode: Run each experiment sequentially
        logger.info("Deferred mode is DISABLED. Running experiments sequentially.")
        for exp_overrides in experiment_configs:
            current_config = _merge_experiment_config(global_config, exp_overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            exp_name = current_config.get("experiment_name", "unnamed_experiment")
            logger.info(f"########## Starting Experiment: {exp_name} ##########")
            log_file_path = os.path.join(global_config['RESULTS_DIR'], f"{exp_name}_run_log.json")
            
            # This logic handles both standard (non-deferred) and single-experiment deferred runs
            if not current_config.get('DEFER_SOLVE_STEP', False):
                # --- Standard Mode: Run query-by-query ---
                logger.info(f"Running '{exp_name}' in standard (query-by-query) mode.")
                run_logs = load_json(log_file_path) or []
                if not isinstance(run_logs, list):
                    raise DistributedExecutionError(f"Malformed run log: {log_file_path}")
                if distributed_manifest is not None:
                    progress = _distributed_progress_for_experiment(
                        current_config, exp_name, run_logs, distributed_manifest
                    )
                    completed_indices = set(progress["successful_indices"])
                    allowed_indices = set(global_config["_DISTRIBUTED_ALLOWED_QUERY_INDICES"])
                    queries_to_process = [
                        (idx, hard_questions[idx]) for idx in sorted(allowed_indices)
                        if idx not in completed_indices
                    ]
                    logger.info(
                        "Worker %s resume for '%s': assigned=%s successful=%s remaining=%s",
                        global_config["DISTRIBUTED_WORKER_ID"],
                        exp_name,
                        progress["assigned"],
                        progress["successful"],
                        progress["remaining"],
                    )
                else:
                    # Preserve the legacy single-notebook resume behavior.
                    completed_indices = _done_indices(run_logs)
                    queries_to_process = [
                        (idx, q) for idx, q in enumerate(hard_questions)
                        if idx not in completed_indices
                    ]
                
                if not queries_to_process:
                    logger.info(f"All queries for '{exp_name}' are already processed. Skipping LLM execution.")
                elif current_config.get("BATCH_PROCESSING_ENABLED", False):
                    logger.info("Running '%s' in synchronized batch mode.", exp_name)
                    run_logs = _run_pipeline_items_in_batches(
                        items=[QuestionWorkItem(index=index, question=question) for index, question in queries_to_process],
                        existing_logs=run_logs,
                        log_file_path=log_file_path,
                        experiment_name=exp_name,
                        phase_name="full",
                        run_mode="full",
                        current_config=current_config,
                        embedding_model=embedding_model,
                        exemplar_data=exemplar_data,
                        api_managers=api_managers,
                        hard_solutions=hard_solutions,
                    )
                else:
                    for loop_idx, (original_idx, query_text) in enumerate(tqdm(queries_to_process, desc=f"Running {exp_name}")):
                        single_run_log = run_pipeline_for_single_query(
                            hard_list_idx=original_idx, target_query=query_text, config=current_config,
                            embedding_model=embedding_model, exemplar_data=exemplar_data, api_managers=api_managers,
                            run_mode='full',
                            hard_solutions=hard_solutions  # <--- ADDED FIXED PARAMETER
                        )
                        run_logs.append(single_run_log)
                        save_json(run_logs, log_file_path)
                        
                        # Save Layer 1 Cache Synchronously
                        if 'layer1_base_execution_state' in single_run_log:
                            l1_state = single_run_log['layer1_base_execution_state']
                            t_k = current_config.get("TOP_N_CANDIDATES_RETRIEVAL", 5)
                            n_cands = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
                            if n_cands is None: n_cands = current_config.get("LAYER1_N_CANDIDATES")
                            if n_cands is None: n_cands = t_k
                            c_dir = current_config.get("LAYER1_CACHE_DIR", current_config.get("RESULTS_DIR"))
                            c_file = _get_cache_filename(
                                t_k, n_cands, exp_name,
                                current_config.get("LAYER1_ZERO_SHOT_CANDIDATES_N", 0)
                            )
                            _save_cached_state(_get_cache_path(c_dir, c_file), original_idx, l1_state, t_k, n_cands, exp_name)
                        
                        periodic_sync_check(loop_idx, current_config)
                

                final_logs = run_logs

            else:
                # Single-Experiment Deferred Mode 
                logger.info(f"Running '{exp_name}' in single-experiment deferred solve mode.")
                print(f"\n--- {exp_name}: STARTING PHASE 1 of 2 (Intermediate Steps) ---")
                # A pending log needs only its solve step and a solved log is done,
                # so phase 1 skips every question that already has a log, except
                # one saved with API calls that failed for good.
                run_logs = list(_deferred_logs_by_index(load_json(log_file_path) or []).values())
                completed_intermediate_indices = _done_indices(run_logs)
                queries_to_process = [(idx, q) for idx, q in enumerate(hard_questions) if idx not in completed_intermediate_indices]

                if queries_to_process:
                    if current_config.get("BATCH_PROCESSING_ENABLED", False):
                        run_logs = _run_pipeline_items_in_batches(
                            items=[QuestionWorkItem(index=index, question=question) for index, question in queries_to_process],
                            existing_logs=run_logs,
                            log_file_path=log_file_path,
                            experiment_name=exp_name,
                            phase_name="intermediate",
                            run_mode="intermediate",
                            current_config=current_config,
                            embedding_model=embedding_model,
                            exemplar_data=exemplar_data,
                            api_managers=api_managers,
                            hard_solutions=hard_solutions,
                        )
                    else:
                        for loop_idx, (original_idx, query_text) in enumerate(tqdm(queries_to_process, desc=f"{exp_name} - Phase 1: Intermediate")):
                            intermediate_log = run_pipeline_for_single_query(
                                hard_list_idx=original_idx, target_query=query_text, config=current_config,
                                embedding_model=embedding_model, exemplar_data=exemplar_data, api_managers=api_managers,
                                run_mode='intermediate', hard_solutions=hard_solutions,
                            )
                            run_logs.append(intermediate_log)
                            save_json(run_logs, log_file_path)
                            if 'layer1_base_execution_state' in intermediate_log and intermediate_log['layer1_base_execution_state'].get('_needs_saving'):
                                l1_state = intermediate_log['layer1_base_execution_state']
                                t_k = current_config.get("TOP_N_CANDIDATES_RETRIEVAL", 5)
                                n_cands = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
                                if n_cands is None: n_cands = current_config.get("LAYER1_N_CANDIDATES")
                                if n_cands is None: n_cands = t_k
                                c_dir = current_config.get("LAYER1_CACHE_DIR", current_config.get("RESULTS_DIR"))
                                c_file = _get_cache_filename(
                                    t_k, n_cands, exp_name,
                                    current_config.get("LAYER1_ZERO_SHOT_CANDIDATES_N", 0)
                                )
                                _save_cached_state(_get_cache_path(c_dir, c_file), original_idx, l1_state, t_k, n_cands, exp_name)
                            periodic_sync_check(loop_idx, current_config)
                else:
                    logger.info(f"All intermediate steps for '{exp_name}' are already complete.")

                print(f"\n--- {exp_name}: STARTING PHASE 2 of 2 (Final Solving) ---")
                intermediate_logs = load_json(log_file_path) or run_logs
                # Pending logs stay in every save until solved, so a phase 2 that
                # stops early leaves them for the next run.
                logs_map = _deferred_logs_by_index(intermediate_logs)
                logs_to_solve = [log for log in logs_map.values() if log.get('pipeline_status') == 'INTERMEDIATE_COMPLETE']

                if logs_to_solve:
                    if current_config.get("BATCH_PROCESSING_ENABLED", False):
                        final_logs = _run_pipeline_items_in_batches(
                            items=[QuestionWorkItem(index=log['target_query_original_hard_list_idx'], question=log['target_query_text'], existing_log=log) for log in logs_to_solve],
                            existing_logs=list(logs_map.values()),
                            log_file_path=log_file_path,
                            experiment_name=exp_name,
                            phase_name="solve",
                            run_mode="solve_only",
                            current_config=current_config,
                            embedding_model=embedding_model,
                            exemplar_data=exemplar_data,
                            api_managers=api_managers,
                            hard_solutions=hard_solutions,
                        )
                    else:
                        for loop_idx, log_to_solve in enumerate(tqdm(logs_to_solve, desc=f"{exp_name} - Phase 2: Solving")):
                            original_idx = log_to_solve['target_query_original_hard_list_idx']
                            query_text = log_to_solve['target_query_text']
                            completed_log = run_pipeline_for_single_query(
                                hard_list_idx=original_idx, target_query=query_text, config=current_config,
                                embedding_model=embedding_model, exemplar_data=exemplar_data, api_managers=api_managers,
                                run_mode='solve_only', existing_log=log_to_solve, hard_solutions=hard_solutions,
                            )
                            logs_map[original_idx] = completed_log
                            save_json(list(logs_map.values()), log_file_path)
                            periodic_sync_check(loop_idx, current_config)
                        final_logs = list(logs_map.values())
                else:
                    logger.info(f"All solve steps for '{exp_name}' are already complete.")
                    final_logs = intermediate_logs
            
            save_json(final_logs, log_file_path)
            all_results[exp_name] = final_logs
            logger.info(f"########## Finished Experiment: {exp_name} ##########")

            if (
                current_config.get('APPLY_LAYER2_ANALYSIS', False)
                and distributed_manifest is None
            ):
                print("\n" + "#"*25 + f" STARTING LAYER 2 ANALYSIS FOR: {exp_name} " + "#"*25)
                
                layer2_cfg = current_config.get('LAYER2_CONFIG', {})
                l2_out_dir = os.path.join(global_config['RESULTS_DIR'], f"{exp_name}_layer2_analytics")
                
                top_k_val = current_config.get('TOP_N_CANDIDATES_RETRIEVAL', 3)
                n_cand_val = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
                if n_cand_val is None: n_cand_val = current_config.get("LAYER1_N_CANDIDATES")
                if n_cand_val is None: n_cand_val = top_k_val
                
                # Fetch the correct API managers to pass into Layer 2
                solver_mgr = api_managers.get(current_config.get("API_PROVIDER_SOLVER", "gemini"))
                eval_mgr = api_managers.get(current_config.get("API_PROVIDER_EVALUATOR", "gemini"))
                
                run_layer2_complete_pipeline(
                    layer1_cache_dir=global_config.get('LAYER1_CACHE_DIR', global_config['RESULTS_DIR']),
                    layer2_output_dir=l2_out_dir,
                    experiment_name=exp_name,
                    api_manager_solve=solver_mgr,       
                    api_manager_eval=eval_mgr,          
                    layer2_config_dict=layer2_cfg,
                    top_k=top_k_val,
                    n_candidates=n_cand_val,
                    global_config=current_config,
                    exemplar_data=exemplar_data,       
                    hard_questions=hard_questions,      
                    hard_solutions=hard_solutions
                )
                print("#"*25 + f" LAYER 2 ANALYSIS COMPLETE FOR: {exp_name} " + "#"*25)
            elif current_config.get('APPLY_LAYER2_ANALYSIS', False):
                logger.info(
                    "Layer 2 for '%s' is deferred until all worker shards pass strict merge.",
                    exp_name,
                )

        print("\n" + "#"*25 + " PHASE 2 COMPLETE. ALL EXPERIMENTS FINISHED. " + "#"*25)
        
    if distributed_manifest is not None:
        _finalize_distributed_worker_status(
            global_config, distributed_experiment_configs, distributed_manifest
        )
    return all_results


class _ReleasedEmbeddings:
    """Stands in for the corpus embedding matrix once the finalizer released it.

    The finalizer reads the matrix only through the manifest's corpus
    fingerprint, which uses its shape. Layer 2 and Core Simplification Phase 2
    read corpus questions and solutions, never the matrix, so keeping several
    GB of embeddings in RAM there buys nothing.
    """

    def __init__(self, shape: Any, dtype: Any = None) -> None:
        self.shape = tuple(int(size) for size in shape)
        self.dtype = dtype

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __getitem__(self, _key: Any) -> Any:
        raise RuntimeError(
            "The corpus embedding matrix was released by finalize_distributed_experiments "
            "(the finalizer needs only its shape). Reload the assets cell to use it again."
        )

    def __repr__(self) -> str:
        return f"<released embeddings shape={self.shape}>"


def _path_size(path: Any) -> int:
    """Bytes under a file or directory (0 when it is gone)."""
    from pathlib import Path

    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*") if path.is_dir() else ():
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def _finalizer_usage_line(global_config: Dict[str, Any]) -> str:
    """Like _usage_line, plus what BASE_OUTPUT_DIR holds (Kaggle's working-disk quota)."""
    used = _path_size(global_config.get("BASE_OUTPUT_DIR") or ".")
    return f"BASE_OUTPUT_DIR holds {used / 1024 ** 3:.2f} GiB, {_usage_line(global_config)}"


def _remove_for_finalizer(path: Any, reason: str) -> int:
    import shutil
    from pathlib import Path

    path = Path(path)
    size = _path_size(path)
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()
        else:
            return 0
    except OSError as error:
        print(f"WARNING: finalizer could not remove {path}: {error}")
        return 0
    print(f"Finalizer freed {size / 1024 ** 2:.1f} MiB: {path} ({reason}).")
    return size


def _free_finalizer_disk(global_config: Dict[str, Any]) -> None:
    """Delete local files the finalizer never reads, before it downloads anything.

    The Hub copy decides everything in a finalizer, so these are only stale or
    unrelated local copies: this run's worker folders (shards come back one
    worker at a time during the merge), outputs of an earlier local merge
    (re-merged or re-downloaded), leftover staging folders, and the local
    folders of other distributed runs (each one lives on the Hub).
    Layer-2/Phase-2 progress files under merged/ are kept.
    """
    from pathlib import Path

    run_id = str(global_config["DISTRIBUTED_RUN_ID"])
    runs_root = Path(str(global_config.get("BASE_OUTPUT_DIR") or ".")).resolve() / "distributed_runs"
    run_root = runs_root / run_id
    _move_log_files_out_of_worker_folders(global_config)
    freed = 0
    if (run_root / "workers").is_dir():
        freed += _remove_for_finalizer(run_root / "workers", "local worker shards; the Hub copy is merged")
    for staging in list(run_root.glob(".finalizer-download-*")) + list(run_root.glob(".merged.staging")):
        freed += _remove_for_finalizer(staging, "staging left by an interrupted finalizer")
    merged_root = run_root / "merged"
    marker = load_json(str(merged_root / "MERGE_COMPLETE.json")) if (merged_root / "MERGE_COMPLETE.json").is_file() else None
    if isinstance(marker, dict):
        for relative in marker.get("output_files") or []:
            target = (merged_root / str(relative)).resolve()
            if merged_root.resolve() in target.parents and target.is_file():
                freed += _remove_for_finalizer(target, "earlier merge output; re-merged or re-downloaded")
        freed += _remove_for_finalizer(merged_root / "MERGE_COMPLETE.json", "earlier merge marker")
    if runs_root.is_dir():
        for other in sorted(runs_root.iterdir()):
            if other.name == run_id or not other.is_dir():
                continue
            if (other / "manifest.json").is_file() or (other / "workers").is_dir():
                freed += _remove_for_finalizer(other, "another distributed run; its data is on the Hub")
    print(f"Finalizer disk cleanup freed {freed / 1024 ** 3:.2f} GiB; {_finalizer_usage_line(global_config)}.")


def _release_finalizer_memory(
    global_config: Dict[str, Any],
    exemplar_data: Dict[str, Any],
    embedding_model: Any,
    *,
    keep_embedding_model: bool,
    free_disk: bool,
) -> None:
    """Drop what the finalizer no longer needs once the manifest was validated.

    The corpus embedding matrix (only its shape was needed) is replaced in
    place by a stand-in, and its re-downloadable .npy file is deleted; the
    embedding model leaves the GPU when no Phase 2 will encode with it.
    """
    from pathlib import Path

    embeddings = exemplar_data.get("embeddings") if isinstance(exemplar_data, dict) else None
    shape = getattr(embeddings, "shape", None)
    if shape is not None and not isinstance(embeddings, _ReleasedEmbeddings):
        exemplar_data["embeddings"] = _ReleasedEmbeddings(shape, getattr(embeddings, "dtype", None))
        size = getattr(embeddings, "nbytes", 0) or 0
        del embeddings
        print(f"Finalizer released the corpus embedding matrix from RAM ({size / 1024 ** 3:.2f} GiB, "
              "shape kept for the manifest check). If the notebook still holds it in another "
              "variable, `del` that variable too.")
    if free_disk:
        path = global_config.get("EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH")
        try:
            from src.corpus_filter import embedding_preset
            source = embedding_preset(global_config).get("embedding_source")
        except Exception:
            source = None
        if path and os.path.isfile(path):
            resolved = Path(path).resolve()
            writable_roots = [
                Path(str(global_config[key])).resolve()
                for key in ("BASE_OUTPUT_DIR", "DATA_DIR", "EMBEDDINGS_DIR") if global_config.get(key)
            ]
            inside = any(root == resolved.parent or root in resolved.parents for root in writable_roots)
            if source and inside:
                _remove_for_finalizer(resolved, "corpus embeddings; downloaded again when needed")
            else:
                print(f"Finalizer kept the corpus embedding file {path} "
                      f"({_path_size(path) / 1024 ** 3:.2f} GiB): it cannot be downloaded again automatically.")
    if embedding_model is not None and not keep_embedding_model:
        try:
            embedding_model.to("cpu")
            print("Finalizer moved the embedding model off the GPU (no Core Simplification Phase 2 to run).")
        except Exception:
            pass
    try:
        from src import pipeline_steps
        pipeline_steps._QUERY_EMBEDDING_CACHE.clear()
    except Exception:
        pass
    _release_process_memory()
    print(f"Finalizer memory released: {_finalizer_usage_line(global_config)}.")


def finalize_distributed_experiments(
    experiment_configs: List[Dict[str, Any]],
    global_config: Dict[str, Any],
    hard_questions: List[str],
    exemplar_data: Dict[str, Any],
    api_managers: Dict[str, Any],
    hard_solutions: Optional[List[str]] = None,
    run_layer2: bool = True,
    embedding_model: Optional[SentenceTransformer] = None,
) -> Dict[str, Any]:
    """Download, strictly merge, publish, and optionally run Layer 2 once.

    Run this in one final notebook only after all worker notebooks report
    ``COMPLETE``.  Missing/offline/forgotten workers produce a clear error and
    no canonical merge marker is published.
    """
    if not distributed_enabled(global_config):
        raise DistributedExecutionError(
            "finalize_distributed_experiments requires DISTRIBUTED_EXECUTION_ENABLED=True."
        )
    _validate_distributed_scope(global_config, experiment_configs, hard_solutions)
    if run_layer2 and embedding_model is None and any(
        _merge_experiment_config(global_config, overrides).get(
            "APPLY_CORE_SIMP_PHASE2", False
        )
        for overrides in experiment_configs
    ):
        raise DistributedExecutionError(
            "Core Simplification Phase 2 finalization requires embedding_model."
        )
    effective_configs = [
        _merge_experiment_config(global_config, overrides) for overrides in experiment_configs
    ]
    needs_layer2 = run_layer2 and any(
        config.get("APPLY_LAYER2_ANALYSIS", False) for config in effective_configs
    )
    needs_phase2 = run_layer2 and any(
        config.get("APPLY_CORE_SIMP_PHASE2", False) for config in effective_configs
    )
    # Kaggle gives the finalizer ~19 GiB of working disk and ~30 GB of RAM, so
    # it first deletes local copies it never reads, then downloads only small
    # control files; worker shards arrive one worker at a time in the merge.
    free_disk = bool(global_config.get("DISTRIBUTED_FINALIZER_FREE_DISK", True))
    print(f"Finalizer starting: {_finalizer_usage_line(global_config)}.")
    if free_disk:
        _free_finalizer_disk(global_config)
    paths = configure_worker_paths(global_config)
    run_root = download_distributed_run_for_merge(global_config)

    # Completed shards are validated against the immutable worker manifest.
    # The finalizer may run newer code, but data and experiment identity stay strict.
    allow_model_rotation = True
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    global_config["_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"] = (
        resolve_code_fingerprint(project_root)
    )
    manifest_path = os.path.join(run_root, "manifest.json")
    expected_manifest = load_json(manifest_path)
    if not isinstance(expected_manifest, dict):
        raise DistributedExecutionError(
            f"Malformed authoritative distributed manifest: {manifest_path}"
        )
    manifest_config = dict(global_config)
    manifest_config["DISTRIBUTED_CODE_FINGERPRINT"] = expected_manifest.get(
        "code_fingerprint"
    )
    requested_manifest = _build_requested_distributed_manifest(
        manifest_config, experiment_configs, hard_questions, hard_solutions, exemplar_data
    )
    model_changes = validate_manifest_compatibility(
        expected_manifest,
        requested_manifest,
        allow_model_rotation=allow_model_rotation,
    )
    if expected_manifest["code_fingerprint"] != global_config[
        "_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"
    ]:
        logging.getLogger(__name__).warning(
            "Finalizer code differs from worker code for run %s; worker artifacts "
            "remain bound to the immutable manifest.",
            expected_manifest["run_id"],
        )
    _announce_authorized_model_rotation(model_changes, context="finalizer")
    # The corpus fingerprint above was the last use of the embedding matrix.
    _release_finalizer_memory(
        global_config, exemplar_data, embedding_model,
        keep_embedding_model=needs_phase2, free_disk=free_disk,
    )

    merged_root = os.path.join(run_root, "merged")
    marker_path = os.path.join(merged_root, "MERGE_COMPLETE.json")
    published_marker = load_json(marker_path) if os.path.isfile(marker_path) else None
    if global_config.get("DISTRIBUTED_FINALIZER_REUSE_MERGE", True) and merge_marker_matches(
        run_root, published_marker
    ):
        # A restarted finalizer (Layer 2 runs for hours, Kaggle stops at 12 h)
        # reuses the published merge of exactly these worker statuses instead
        # of downloading and merging every shard again.
        merge_result = {
            "manifest": expected_manifest,
            "completion": published_marker,
            "marker_path": marker_path,
            "reused": True,
        }
        print(
            f"Reusing the published merge of run {expected_manifest['run_id']} "
            "(same manifest and worker statuses); worker shards are not downloaded."
        )
        if needs_layer2 or needs_phase2:
            download_distributed_merged_results(global_config)
    else:
        worker_files = merge_input_files(expected_manifest)

        def fetch_worker(worker_id, _worker_root, relative_files):
            download_distributed_worker_files(global_config, worker_id, relative_files)

        def release_worker(worker_id, worker_root):
            # Only the downloaded shard files go: the finalizer's own worker
            # folder may hold files this session still writes to.
            for relative in worker_files:
                try:
                    os.remove(os.path.join(str(worker_root), *relative.split("/")))
                except FileNotFoundError:
                    pass
            print(f"Finalizer merged worker {worker_id}: {_finalizer_usage_line(global_config)}.")

        merge_result = merge_distributed_run(
            run_root, output_dir=merged_root,
            fetch_worker=fetch_worker, release_worker=release_worker,
        )
        sync_distributed_merged_results(global_config, merged_root)
        if needs_layer2 or needs_phase2:
            # Layer-2/Phase-2 progress of an earlier finalizer session; the
            # fresh merge outputs are not replaced by older published copies.
            completion = merge_result.get("completion", {}) if isinstance(merge_result, dict) else {}
            download_distributed_merged_results(
                global_config,
                skip=list(completion.get("output_files", [])) + ["MERGE_COMPLETE.json"],
            )
    _release_process_memory()
    print(
        f"Strict merge complete for run {expected_manifest['run_id']}: "
        f"{expected_manifest['question_count']} questions across "
        f"{expected_manifest['worker_count']} workers; {_finalizer_usage_line(global_config)}."
    )

    layer2_results: Dict[str, Any] = {}
    layer2_status: Dict[str, Any] = {}
    core_simplification_layer2_results: Dict[str, Any] = {}
    core_simplification_layer2_status: Dict[str, Any] = {}
    if run_layer2:
        start_worker_session(global_config)
        deadline_keys = (
            "DISTRIBUTED_EXECUTION_ENABLED",
            "_DISTRIBUTED_STOP_NEW_BATCH_MONOTONIC",
            "_DISTRIBUTED_API_DEADLINE_MONOTONIC",
        )
        for manager in api_managers.values():
            manager_config = getattr(manager, "config", None)
            if isinstance(manager_config, dict):
                manager_config.update({key: global_config[key] for key in deadline_keys})
        merged_results_dir = os.path.join(merged_root, "results")
        for overrides in experiment_configs:
            current_config = _merge_experiment_config(global_config, overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            if not current_config.get("APPLY_LAYER2_ANALYSIS", False):
                continue
            current_config["RESULTS_DIR"] = merged_results_dir
            current_config["LAYER1_CACHE_DIR"] = merged_results_dir
            current_config["DISTRIBUTED_FINALIZER_MODE"] = True
            current_config["_DISTRIBUTED_MERGED_ROOT"] = merged_root
            current_config["_DISTRIBUTED_LAYER2_SYNC_ONLY"] = True
            experiment_name = current_config.get("experiment_name", "unnamed_experiment")
            top_k = current_config.get("TOP_N_CANDIDATES_RETRIEVAL", 3)
            n_candidates = current_config.get("LAYER1_ONE_SHOT_CANDIDATES_N")
            if n_candidates is None:
                n_candidates = current_config.get("LAYER1_N_CANDIDATES")
            if n_candidates is None:
                n_candidates = top_k
            output_dir = os.path.join(
                merged_results_dir, f"{experiment_name}_layer2_analytics"
            )
            solver_manager = api_managers.get(
                current_config.get("API_PROVIDER_SOLVER", "gemini")
            )
            evaluator_manager = api_managers.get(
                current_config.get("API_PROVIDER_EVALUATOR", "gemini")
            )
            layer2_result = run_layer2_complete_pipeline(
                layer1_cache_dir=merged_results_dir,
                layer2_output_dir=output_dir,
                experiment_name=experiment_name,
                api_manager_solve=solver_manager,
                api_manager_eval=evaluator_manager,
                layer2_config_dict=current_config.get("LAYER2_CONFIG", {}),
                top_k=top_k,
                n_candidates=n_candidates,
                global_config=current_config,
                exemplar_data=exemplar_data,
                hard_questions=hard_questions,
                hard_solutions=hard_solutions,
            )
            layer2_results[experiment_name] = layer2_result
            result_rows = layer2_result[0] if isinstance(layer2_result, tuple) else None
            completed_indices = set()
            for row in result_rows or []:
                value = (
                    row.get("target_query_idx")
                    if isinstance(row, dict)
                    else getattr(row, "target_query_idx", None)
                )
                try:
                    completed_indices.add(int(value))
                except (TypeError, ValueError):
                    continue
            missing_indices = sorted(set(range(len(hard_questions))) - completed_indices)
            if not missing_indices:
                state = "COMPLETE"
            elif stop_new_batches_due(global_config):
                state = "PAUSED_TIME_LIMIT"
            else:
                state = "INCOMPLETE"
            status_payload = {
                "state": state,
                "run_id": expected_manifest["run_id"],
                "manifest_sha256": expected_manifest["manifest_sha256"],
                "runtime_code_fingerprint": global_config[
                    "_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"
                ],
                "experiment_name": experiment_name,
                "expected_query_count": len(hard_questions),
                "completed_query_count": len(completed_indices),
                "missing_query_indices": missing_indices,
            }
            status_path = os.path.join(output_dir, "distributed_layer2_status.json")
            if not save_json_atomic(status_payload, status_path):
                raise DistributedExecutionError(
                    f"Could not save distributed Layer-2 status: {status_path}"
                )
            layer2_status[experiment_name] = status_payload
            # Layer 2 parses the whole merged Layer-1 cache; return those pages
            # before the next experiment parses its own.
            _release_process_memory()

        for overrides in experiment_configs:
            current_config = _merge_experiment_config(global_config, overrides)
            api_managers = bind_api_managers(api_managers, current_config)
            if not current_config.get("APPLY_CORE_SIMP_PHASE2", False):
                continue
            current_config["RESULTS_DIR"] = merged_results_dir
            current_config["DISTRIBUTED_FINALIZER_MODE"] = True
            current_config["_DISTRIBUTED_MERGED_ROOT"] = merged_root
            current_config["_DISTRIBUTED_LAYER2_SYNC_ONLY"] = True
            experiment_name = current_config.get(
                "experiment_name", "core_simp_phase2"
            )
            from src.core_simplification_layer2 import (
                execute_core_simplification_phase2,
            )

            phase2_result = execute_core_simplification_phase2(
                hard_questions=hard_questions,
                hard_solutions=hard_solutions,
                exemplar_data=exemplar_data,
                embedding_model=embedding_model,
                api_managers=api_managers,
                config=current_config,
            )
            core_simplification_layer2_results[experiment_name] = phase2_result
            expected_indices = set(
                current_config.get("_CORE_SIMP_PHASE2_EXPECTED_TEST_INDICES", [])
            )
            completed_indices = {
                int(result["test_idx"])
                for result in phase2_result
                if isinstance(result, dict) and "test_idx" in result
            }
            missing_indices = sorted(expected_indices - completed_indices)
            if not missing_indices:
                state = "COMPLETE"
            elif stop_new_batches_due(global_config):
                state = "PAUSED_TIME_LIMIT"
            else:
                state = "INCOMPLETE"
            status_payload = {
                "state": state,
                "run_id": expected_manifest["run_id"],
                "manifest_sha256": expected_manifest["manifest_sha256"],
                "runtime_code_fingerprint": global_config[
                    "_DISTRIBUTED_RUNTIME_CODE_FINGERPRINT"
                ],
                "experiment_name": experiment_name,
                "expected_test_count": len(expected_indices),
                "completed_test_count": len(completed_indices & expected_indices),
                "missing_test_indices": missing_indices,
            }
            status_path = os.path.join(
                merged_results_dir,
                f"{experiment_name}_core_simplification_layer2_status.json",
            )
            if not save_json_atomic(status_payload, status_path):
                raise DistributedExecutionError(
                    f"Could not save Core Simplification Layer-2 status: {status_path}"
                )
            core_simplification_layer2_status[experiment_name] = status_payload

        if layer2_results or core_simplification_layer2_results:
            sync_distributed_merged_results(global_config, merged_root)

    return {
        "run_root": run_root,
        "merged_root": merged_root,
        "merge": merge_result,
        "layer2": layer2_results,
        "layer2_status": layer2_status,
        "core_simplification_layer2": core_simplification_layer2_results,
        "core_simplification_layer2_status": core_simplification_layer2_status,
        "worker_paths": paths,
    }
