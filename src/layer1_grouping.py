"""Generate and evaluate few-shot candidates for every requested retrieval group.

This is deliberately separate from :mod:`src.layer1_base_execution`, whose
candidate set downstream readers (Layer 2, the adaptive pipeline) expect to hold
only zero- and one-shot candidates.  It never calculates evaluator baselines; a
run that also enables Layer 1 has them there.  Groups are drawn from the
``N = min(LAYER1_GROUPING_TOP_N, K)`` retrieved samples most similar to the
target (``N = K`` when the limit is None).  For a retrieval set of size K and
configured group sizes S, its generation cost is
``G = sum(comb(N, s) for s in S)`` solver calls plus the same number of
target-answer evaluations.  With ``LAYER1_GROUPING_MIRROR_EVALUATION`` every
group candidate is also cross-evaluated exactly like a Layer-1 candidate
(Step D: every retrieved sample as evaluator, ``MIRROR_N_OPTIMIZATION`` runs
each), which adds ``G * K * MIRROR_N_OPTIMIZATION`` solver calls and as many
evaluations.
"""

from __future__ import annotations

import itertools
import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.api_routing import is_pool, pool_label
from src.evaluation import evaluate_single_answer_with_llm
from src.parallel_utils import run_parallel_api_calls
from src.prompts import EXEMPLAR_FORMAT, MIRROR_EXEMPLAR_FORMAT, PROMPT_TEMPLATES, template_for_question
from src.utils import create_trace_entry

# Per-example layout of each grouping template; any other template uses EXEMPLAR_FORMAT.
_EXEMPLAR_FORMATS = {"mirror_hypothesis_gen_multi_shot_v1": MIRROR_EXEMPLAR_FORMAT}


def normalize_group_sizes(value: Any, retrieved_count: int) -> List[int]:
    """Validate, deduplicate, and sort configured group sizes."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("LAYER1_GROUP_SIZES must be a list of integers.")
    if retrieved_count < 2:
        raise ValueError(
            "Layer-1 grouping requires at least two available retrieved samples."
        )

    normalized: List[int] = []
    for raw_size in value:
        if isinstance(raw_size, bool) or not isinstance(raw_size, (int, np.integer)):
            raise ValueError("Every LAYER1_GROUP_SIZES entry must be an integer.")
        size = int(raw_size)
        if size < 2 or size > retrieved_count:
            raise ValueError(
                "Every LAYER1_GROUP_SIZES entry must be between 2 and the number "
                "of samples groups are drawn from (the retrieved count, or "
                f"LAYER1_GROUPING_TOP_N when smaller: {retrieved_count}); got {size}."
            )
        if size not in normalized:
            normalized.append(size)
    if not normalized:
        raise ValueError("LAYER1_GROUP_SIZES cannot be empty.")
    return sorted(normalized)


def select_grouping_pool(
    retrieved_set: Sequence[Dict[str, Any]], top_n: Any = None
) -> List[int]:
    """Retrieval positions of the samples that groups are drawn from.

    ``top_n`` (``LAYER1_GROUPING_TOP_N``) keeps only the ``top_n`` samples most
    similar to the target question (highest similarity score, earlier retrieval
    position on ties); ``None`` keeps every retrieved sample, as does a value
    above the retrieved count.  The positions are returned in retrieval order and
    still index the full retrieved set, so candidate ids and evaluators are
    unchanged by the limit.
    """
    count = len(retrieved_set)
    if top_n is None:
        return list(range(count))
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)):
        raise ValueError("LAYER1_GROUPING_TOP_N must be None or an integer.")
    if int(top_n) < 2:
        raise ValueError(
            f"LAYER1_GROUPING_TOP_N must be at least 2 (a group has two or more "
            f"samples); got {top_n}."
        )
    ranked = sorted(
        range(count),
        key=lambda position: (
            -float(retrieved_set[position].get("similarity_score") or 0.0),
            position,
        ),
    )
    return sorted(ranked[: int(top_n)])


def enumerate_retrieval_groups(
    retrieved_set: Sequence[Dict[str, Any]],
    group_sizes: Sequence[int],
    pool_positions: Optional[Sequence[int]] = None,
) -> List[Tuple[int, ...]]:
    """Return every position-based combination in deterministic order.

    ``pool_positions`` (see :func:`select_grouping_pool`) restricts the
    combinations to those retrieval positions; by default every retrieved
    sample is used.
    """
    positions = (
        range(len(retrieved_set)) if pool_positions is None else sorted(pool_positions)
    )
    return [
        combination
        for size in group_sizes
        for combination in itertools.combinations(positions, size)
    ]


def _question_to_index_map(exemplar_questions: Sequence[str]) -> Dict[str, List[int]]:
    mapping: Dict[str, List[int]] = {}
    for index, question in enumerate(exemplar_questions):
        mapping.setdefault(question, []).append(index)
    return mapping


def _retrieved_set_from_result(
    retrieval_result: Dict[str, Any], exemplar_questions: Sequence[str]
) -> List[Dict[str, Any]]:
    indices = retrieval_result.get("retrieved_indices", [])
    scores = retrieval_result.get("retrieved_similarity_scores", [])
    return [
        {
            "corpus_index": int(corpus_index),
            "question": exemplar_questions[corpus_index],
            "similarity_score": float(scores[position]),
            "retrieval_position": position,
        }
        for position, corpus_index in enumerate(indices)
    ]


def _validate_retrieved_set(
    retrieved_set: Sequence[Dict[str, Any]], exemplar_data: Dict[str, Any]
) -> List[Dict[str, Any]]:
    questions = exemplar_data.get("questions", [])
    solutions = exemplar_data.get("solutions", [])
    normalized: List[Dict[str, Any]] = []
    for position, item in enumerate(retrieved_set):
        corpus_index = int(item["corpus_index"])
        if corpus_index < 0 or corpus_index >= len(questions) or corpus_index >= len(solutions):
            raise ValueError(
                f"Retrieved corpus index {corpus_index} has no matching question/solution."
            )
        score = item.get("similarity_score")
        normalized.append(
            {
                "corpus_index": corpus_index,
                "question": str(item.get("question") or questions[corpus_index]),
                "similarity_score": float(score or 0.0),
                "retrieval_position": position,
            }
        )
    return normalized


def build_group_prompt(
    target_query: str,
    member_indices: Sequence[int],
    exemplar_data: Dict[str, Any],
    config: Dict[str, Any],
) -> str:
    """Build one few-shot prompt containing exactly the selected exemplars."""
    template_name = config.get(
        "LAYER1_GROUPING_PROMPT_TEMPLATE", "layer1_grouping_solver_v1"
    )
    exemplar_format = _EXEMPLAR_FORMATS.get(template_name, EXEMPLAR_FORMAT)
    # A multiple-choice question (GPQA, MMLU-Pro) gets the template's multiple-choice variant, if it has one.
    template = PROMPT_TEMPLATES.get(template_for_question(template_name, config))
    if template is None:
        raise ValueError(f"Unknown LAYER1_GROUPING_PROMPT_TEMPLATE: {template_name!r}")

    questions = exemplar_data.get("questions", [])
    solutions = exemplar_data.get("solutions", [])
    examples = []
    for corpus_index in member_indices:
        if corpus_index < 0 or corpus_index >= len(questions) or corpus_index >= len(solutions):
            raise ValueError(
                f"Grouping member {corpus_index} has no matching question/solution."
            )
        examples.append(
            exemplar_format.format(
                question=questions[corpus_index], solution=solutions[corpus_index]
            )
        )
    return template.format(
        examples_block="\n\n".join(examples), main_question_text=target_query
    )


def _solver_model_name(config: Dict[str, Any]) -> str:
    if is_pool(config, config.get("API_PROVIDER_SOLVER")):
        return pool_label(config["API_PROVIDER_SOLVER"])
    provider = str(config.get("API_PROVIDER_SOLVER", "gemini")).strip().lower()
    key_by_provider = {
        "gemini": "GEMINI_MODEL_NAME_FINAL_SOLVER",
        "avalai": "AVALAI_MODEL_NAME_FINAL_SOLVER",
        "openrouter": "OPENROUTER_MODEL_NAME_FINAL_SOLVER",
        "kaggle": "KAGGLE_MODEL_NAME_FINAL_SOLVER",
        "ollama": "OLLAMA_MODEL_NAME_FINAL_SOLVER",
    }
    if provider not in key_by_provider:
        raise ValueError(f"Unsupported solver provider for Layer-1 grouping: {provider!r}")
    return config[key_by_provider[provider]]


def _candidate_id(size: int, positions: Iterable[int]) -> str:
    return f"group_s{size}_p" + "-".join(str(position) for position in positions)


# Layer 1's zero-shot candidates are sampled at this temperature
# (src/layer1_base_execution.py); the groups' CCS attempts use it too by default,
# so the zero-shot CCS and the few-shot CCS are measured the same way.
ZERO_SHOT_TEMPERATURE = 0.7


def grouping_ccs_attempts(config: Dict[str, Any]) -> int:
    """``LAYER1_GROUPING_CCS_N``: extra solves per group for its CCS (None/0 = off)."""
    value = config.get("LAYER1_GROUPING_CCS_N")
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"LAYER1_GROUPING_CCS_N must be None or an integer >= 0; got {value!r}.")
    return int(value)


def grouping_ccs_temperature(config: Dict[str, Any]) -> float:
    """``LAYER1_GROUPING_CCS_TEMPERATURE`` (None = the zero-shot candidates' temperature)."""
    value = config.get("LAYER1_GROUPING_CCS_TEMPERATURE")
    return ZERO_SHOT_TEMPERATURE if value is None else float(value)


def ccs_from_labels(labels: Iterable[Optional[Dict[str, Any]]], n_attempts: int) -> Dict[str, Any]:
    """Correctness consistency score: correct attempts / attempts made.

    An attempt that failed to generate or to be judged counts as wrong, as in
    Layer 1's base CCS; ``n_judged`` says how many were actually judged.
    """
    labels = list(labels)
    judged = [label for label in labels if label and label.get("evaluation_status") == "SUCCESS"]
    correct = sum(1 for label in judged if label.get("is_correct") is True)
    return {
        "n_attempts": int(n_attempts),
        "n_judged": len(judged),
        "n_correct": correct,
        "ccs": (correct / n_attempts) if n_attempts else None,
    }


def _label_for(labels: Dict[Any, Any], key: Any) -> Optional[Dict[str, Any]]:
    # JSON turns Layer 1's integer candidate keys into strings.
    if key in labels:
        return labels[key]
    return labels.get(str(key))


def summarize_main_question_ccs(
    layer1_state: Optional[Dict[str, Any]],
    grouping_state: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """One question's dataset-construction record, built from the run-log states.

    R1 and R2 are the two retrieved samples most similar to the main question
    (retrieval positions 0 and 1). The record holds:

    - ``zero_shot``: the main question's CCS without examples (Layer 1's
      zero-shot candidates, one judged attempt each);
    - ``one_shot_R1`` / ``one_shot_R2``: the main question solved once with R1
      and once with R2 as the in-context example (Layer 1's one-shot candidates);
    - ``two_shot_R1_R2``: the main question solved with R1 and R2 together — the
      single candidate (``candidate_is_correct``) and, with
      ``LAYER1_GROUPING_CCS_N``, its CCS over that many attempts.

    Nothing is called here; a missing piece is reported as ``None``.
    """
    layer1_state = layer1_state or {}
    grouping_state = grouping_state or {}
    retrieved = layer1_state.get("retrieved_set") or grouping_state.get("retrieved_set") or []
    summary: Dict[str, Any] = {"schema_version": 1}

    for name, position in (("R1", 0), ("R2", 1)):
        item = retrieved[position] if position < len(retrieved) else None
        summary[name] = None if item is None else {
            "retrieval_position": position,
            "corpus_index": int(item["corpus_index"]),
            "similarity_score": item.get("similarity_score"),
        }

    candidates = layer1_state.get("candidate_set") or {}
    labels = layer1_state.get("ground_truth_labels") or {}
    zs_ids = sorted(
        (key for key in candidates if str(key).startswith("zs_")),
        key=lambda key: int(str(key)[3:]),
    )
    summary["zero_shot"] = (
        dict(ccs_from_labels((_label_for(labels, key) for key in zs_ids), len(zs_ids)),
             candidate_ids=[str(key) for key in zs_ids])
        if zs_ids else None
    )

    for name in ("R1", "R2"):
        ref = summary[name]
        candidate = None if ref is None else _label_for(candidates, ref["corpus_index"])
        if candidate is None:
            summary[f"one_shot_{name}"] = None
            continue
        label = _label_for(labels, ref["corpus_index"]) or {}
        summary[f"one_shot_{name}"] = {
            "candidate_id": str(ref["corpus_index"]),
            "is_correct": label.get("is_correct"),
            "evaluation_status": label.get("evaluation_status"),
        }

    pair_id = _candidate_id(2, (0, 1))
    pair = (grouping_state.get("candidate_set") or {}).get(pair_id)
    if pair is None:
        summary["two_shot_R1_R2"] = None
    else:
        label = (grouping_state.get("ground_truth_labels") or {}).get(pair_id) or {}
        summary["two_shot_R1_R2"] = {
            "candidate_id": pair_id,
            "candidate_is_correct": label.get("is_correct"),
            "evaluation_status": label.get("evaluation_status"),
            **((grouping_state.get("ccs") or {}).get(pair_id)
               or {"n_attempts": 0, "n_judged": 0, "n_correct": 0, "ccs": None}),
        }
    return summary


def run_layer1_grouping(
    target_query_index: int,
    target_query: str,
    ground_truth_answer: str,
    embedding_model: Any,
    exemplar_data: Dict[str, Any],
    api_manager_solve: Any,
    api_manager_eval: Any,
    config: Dict[str, Any],
    retrieved_set: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generate all configured retrieval combinations and label their answers."""
    logger = logging.getLogger(__name__)
    trace: List[Dict[str, Any]] = []
    mirror_evaluation = bool(config.get("LAYER1_GROUPING_MIRROR_EVALUATION", False))
    ccs_n = grouping_ccs_attempts(config)
    ccs_temperature = grouping_ccs_temperature(config)
    state: Dict[str, Any] = {
        "metadata": {
            "query_index": target_query_index,
            "schema_version": "1.0",
            "timestamp": time.time(),
            "config_snapshot": {
                "TOP_N_CANDIDATES_RETRIEVAL": config.get(
                    "TOP_N_CANDIDATES_RETRIEVAL", 5
                ),
                "LAYER1_GROUP_SIZES": list(config.get("LAYER1_GROUP_SIZES", [2])),
                "LAYER1_GROUPING_TOP_N": config.get("LAYER1_GROUPING_TOP_N"),
                "LAYER1_GROUPING_PROMPT_TEMPLATE": config.get(
                    "LAYER1_GROUPING_PROMPT_TEMPLATE", "layer1_grouping_solver_v1"
                ),
                "LAYER1_GROUPING_TEMPERATURE": config.get(
                    "LAYER1_GROUPING_TEMPERATURE", 0.0
                ),
                "LAYER1_GROUPING_MIRROR_EVALUATION": mirror_evaluation,
                "MIRROR_N_OPTIMIZATION": config.get("MIRROR_N_OPTIMIZATION"),
            },
        },
        "target_query_data": {
            "query_text": target_query,
            "ground_truth_answer": ground_truth_answer,
            "query_index": target_query_index,
        },
        "retrieved_set": [],
        "candidate_set": {},
        "ground_truth_labels": {},
        "execution_trace": trace,
        "step_statuses": {
            "retrieval": "PENDING",
            "group_generation": "PENDING",
            "ground_truth_evaluation": "PENDING",
        },
    }
    if mirror_evaluation:
        state["cross_evaluation_matrix"] = {}
        state["step_statuses"]["cross_evaluation"] = "PENDING"
    if ccs_n:
        # Only then, so a state without CCS attempts is unchanged.
        state["metadata"]["config_snapshot"]["LAYER1_GROUPING_CCS_N"] = ccs_n
        state["metadata"]["config_snapshot"]["LAYER1_GROUPING_CCS_TEMPERATURE"] = ccs_temperature
        state["ccs_attempts"] = {}
        state["ccs"] = {}
        state["step_statuses"]["ccs_attempts"] = "PENDING"

    try:
        if retrieved_set is None:
            # Keep schema/combination helpers importable in lightweight offline
            # environments that do not load sentence-transformers.
            from src.pipeline_steps import retrieve

            questions = exemplar_data.get("questions", [])
            retrieval_result = retrieve(
                target_query,
                embedding_model,
                questions,
                exemplar_data["embeddings"],
                top_k=int(config.get("TOP_N_CANDIDATES_RETRIEVAL", 5)),
                question_to_index_map=exemplar_data.get("question_to_index")
                or _question_to_index_map(questions),
            )
            trace.extend(retrieval_result.get("trace", []))
            state["step_statuses"]["retrieval"] = retrieval_result.get(
                "status", "FAILURE"
            )
            if retrieval_result.get("status") != "SUCCESS":
                state["overall_status"] = "FAILURE"
                state["error"] = retrieval_result.get("error", "Retrieval failed.")
                return state
            active_retrieved_set = _retrieved_set_from_result(
                retrieval_result, questions
            )
        else:
            active_retrieved_set = _validate_retrieved_set(retrieved_set, exemplar_data)
            state["step_statuses"]["retrieval"] = "REUSED"

        state["retrieved_set"] = active_retrieved_set
        # Groups come from the LAYER1_GROUPING_TOP_N nearest samples only; the
        # whole retrieved set stays the evaluator set for mirror evaluation.
        pool_positions = select_grouping_pool(
            active_retrieved_set, config.get("LAYER1_GROUPING_TOP_N")
        )
        group_sizes = normalize_group_sizes(
            config.get("LAYER1_GROUP_SIZES", [2]), len(pool_positions)
        )
        combinations = enumerate_retrieval_groups(
            active_retrieved_set, group_sizes, pool_positions
        )
        state["metadata"]["grouping_pool_positions"] = pool_positions
        state["metadata"]["grouping_pool_corpus_indices"] = [
            active_retrieved_set[position]["corpus_index"] for position in pool_positions
        ]
        state["metadata"]["effective_group_sizes"] = group_sizes
        state["metadata"]["expected_candidate_count"] = len(combinations)

        model_name = _solver_model_name(config)
        temperature = float(config.get("LAYER1_GROUPING_TEMPERATURE", 0.0))

        def generation_task(positions: Tuple[int, ...]):
            members = [active_retrieved_set[position] for position in positions]
            member_indices = [member["corpus_index"] for member in members]
            prompt = build_group_prompt(
                target_query, member_indices, exemplar_data, config
            )
            response = api_manager_solve.generate_content(
                prompt, model_name, temperature=temperature, avalai_role="final_solver"
            )
            candidate_id = _candidate_id(len(positions), positions)
            trace_entry = create_trace_entry(
                "layer1_grouping",
                f"generate_{candidate_id}",
                {"prompt": prompt, "member_indices": member_indices},
                response,
                {"model": model_name, "temperature": temperature},
            )
            return candidate_id, positions, members, response, trace_entry

        tasks = [
            (lambda positions=positions: generation_task(positions))
            for positions in combinations
        ]
        generation_results = run_parallel_api_calls(tasks, config)
        successful_generation = 0
        for candidate_id, positions, members, response, trace_entry in generation_results:
            trace.append(trace_entry)
            success = response.get("status") == "SUCCESS" and bool(response.get("text"))
            successful_generation += int(success)
            scores = [float(member.get("similarity_score") or 0.0) for member in members]
            state["candidate_set"][candidate_id] = {
                "candidate_id": candidate_id,
                "candidate_text": response.get("text") if success else None,
                "source_exemplar_indices": [member["corpus_index"] for member in members],
                "source_retrieval_positions": list(positions),
                "group_size": len(positions),
                "similarity_scores": scores,
                "similarity_sum": float(sum(scores)),
                "generation_status": "SUCCESS" if success else "FAILURE",
            }

        expected = len(combinations)
        state["step_statuses"]["group_generation"] = (
            "SUCCESS"
            if successful_generation == expected
            else "PARTIAL"
            if successful_generation
            else "FAILURE"
        )

        if mirror_evaluation:
            # Layer 1's Step D for the group candidates: the same prompt,
            # temperature, evaluators, and runs, keyed by candidate id.
            from src.pipeline_steps import _evaluate_mirror_consistency

            try:
                state["cross_evaluation_matrix"] = _evaluate_mirror_consistency(
                    target_query=target_query,
                    hypotheses={
                        candidate_id: candidate["candidate_text"]
                        for candidate_id, candidate in state["candidate_set"].items()
                        if candidate["generation_status"] == "SUCCESS"
                    },
                    validation_indices=[
                        member["corpus_index"] for member in active_retrieved_set
                    ],
                    exemplar_data=exemplar_data,
                    api_manager_solve=api_manager_solve,
                    api_manager_eval=api_manager_eval,
                    config=config,
                    trace_accumulator=trace,
                )
                state["step_statuses"]["cross_evaluation"] = "SUCCESS"
            except Exception as exc:
                logger.error(
                    "Layer-1 grouping cross-evaluation failed: %s", exc, exc_info=True
                )
                state["step_statuses"]["cross_evaluation"] = "FAILURE"

        if ccs_n:
            # The group's CCS on the main question: the same few-shot prompt
            # solved LAYER1_GROUPING_CCS_N more times at the zero-shot
            # candidates' temperature, each attempt judged against the ground
            # truth below. The candidate above (and its mirror row) is unchanged.
            def ccs_task(positions: Tuple[int, ...], attempt: int):
                members = [active_retrieved_set[position] for position in positions]
                member_indices = [member["corpus_index"] for member in members]
                prompt = build_group_prompt(
                    target_query, member_indices, exemplar_data, config
                )
                response = api_manager_solve.generate_content(
                    prompt, model_name, temperature=ccs_temperature,
                    avalai_role="final_solver",
                )
                candidate_id = _candidate_id(len(positions), positions)
                trace_entry = create_trace_entry(
                    "layer1_grouping",
                    f"ccs_{candidate_id}_attempt_{attempt}",
                    {"prompt": prompt, "member_indices": member_indices},
                    response,
                    {"model": model_name, "temperature": ccs_temperature},
                )
                return candidate_id, attempt, response, trace_entry

            ccs_tasks = [
                (lambda positions=positions, attempt=attempt: ccs_task(positions, attempt))
                for positions in combinations
                for attempt in range(ccs_n)
            ]
            for candidate_id in (_candidate_id(len(p), p) for p in combinations):
                state["ccs_attempts"][candidate_id] = [None] * ccs_n
            for candidate_id, attempt, response, trace_entry in run_parallel_api_calls(
                ccs_tasks, config
            ):
                trace.append(trace_entry)
                success = response.get("status") == "SUCCESS" and bool(response.get("text"))
                state["ccs_attempts"][candidate_id][attempt] = {
                    "attempt": attempt,
                    "candidate_text": response.get("text") if success else None,
                    "generation_status": "SUCCESS" if success else "FAILURE",
                    "is_correct": None,
                    "evaluation_status": "PENDING" if success else "EMPTY_CANDIDATE",
                }

        def evaluation_task(key: Any, candidate_text: str):
            result = evaluate_single_answer_with_llm(
                model_answer=candidate_text,
                ground_truth=ground_truth_answer,
                api_manager=api_manager_eval,
                config=config,
                target_index=target_query_index,
            )
            return key, result

        # One judging pool for the candidates and the CCS attempts:
        # key ("candidate", id) or ("ccs", id, attempt).
        evaluation_tasks = []
        for candidate_id, candidate in state["candidate_set"].items():
            text = candidate.get("candidate_text")
            if text:
                evaluation_tasks.append(
                    lambda key=("candidate", candidate_id), text=text: evaluation_task(
                        key, text
                    )
                )
            else:
                state["ground_truth_labels"][candidate_id] = {
                    "is_correct": None,
                    "evaluation_status": "EMPTY_CANDIDATE",
                }
        for candidate_id, attempts in state.get("ccs_attempts", {}).items():
            for record in attempts:
                if record and record["candidate_text"]:
                    evaluation_tasks.append(
                        lambda key=("ccs", candidate_id, record["attempt"]),
                        text=record["candidate_text"]: evaluation_task(key, text)
                    )

        successful_evaluations = 0
        successful_ccs_evaluations = 0
        for key, result in run_parallel_api_calls(evaluation_tasks, config):
            label = {
                "is_correct": result.get("is_correct"),
                "evaluation_status": result.get("status", "FAILURE"),
            }
            ok = int(result.get("status") == "SUCCESS")
            if key[0] == "candidate":
                state["ground_truth_labels"][key[1]] = label
                successful_evaluations += ok
            else:
                state["ccs_attempts"][key[1]][key[2]].update(label)
                successful_ccs_evaluations += ok

        state["step_statuses"]["ground_truth_evaluation"] = (
            "SUCCESS"
            if successful_evaluations == expected
            else "PARTIAL"
            if successful_evaluations
            else "FAILURE"
        )
        if ccs_n:
            for candidate_id, attempts in state["ccs_attempts"].items():
                state["ccs"][candidate_id] = ccs_from_labels(attempts, ccs_n)
            expected_ccs = expected * ccs_n
            state["step_statuses"]["ccs_attempts"] = (
                "SUCCESS"
                if successful_ccs_evaluations == expected_ccs
                else "PARTIAL"
                if successful_ccs_evaluations
                else "FAILURE"
            )
        statuses = state["step_statuses"].values()
        state["overall_status"] = (
            "SUCCESS"
            if all(status in {"SUCCESS", "REUSED"} for status in statuses)
            else "PARTIAL"
            if successful_generation or successful_evaluations
            else "FAILURE"
        )
        return state
    except Exception as exc:
        logger.error("Layer-1 grouping failed: %s", exc, exc_info=True)
        state["overall_status"] = "FAILURE"
        state["error"] = str(exc)
        return state


__all__ = [
    "build_group_prompt",
    "ccs_from_labels",
    "grouping_ccs_attempts",
    "summarize_main_question_ccs",
    "enumerate_retrieval_groups",
    "normalize_group_sizes",
    "run_layer1_grouping",
    "select_grouping_pool",
]
