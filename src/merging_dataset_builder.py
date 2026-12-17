# src/merging_dataset_builder.py

import os
import logging
from tqdm import tqdm
from typing import Dict, Any, List

from src.utils import save_json, save_json_atomic, load_json
from src.api_batching import batch_refusals
from src.hf_sync import periodic_sync_check, periodic_batch_sync_check
from src.batching import BatchCoordinator, QuestionWorkItem, QuestionResult
from src.pipeline_steps import retrieve
from src.prompts import (
    create_final_reasoning_prompt,
    create_final_reasoning_prompt_simple,
    EXEMPLAR_FORMAT
)
from src.evaluation import evaluate_single_answer_with_llm
from src.api_manager import model_name_for
from src.benchmark_data import benchmark_name_for_target_index
from src.distributed_execution import (
    apply_distributed_run_log_contract,
    distributed_enabled,
)
from src.parallel_utils import run_parallel_api_calls

logger = logging.getLogger(__name__)

_COMPLETED_STATUSES = {"SUCCESS", "REJECTED"}


def _result_completed(result: Dict[str, Any]) -> bool:
    return str(result.get("status", "")).upper() in _COMPLETED_STATUSES

def _get_model_name(api_manager: Any, config: Dict[str, Any]) -> str:
    """Helper to extract the correct solver model name based on the API manager."""
    return model_name_for(api_manager, config, "final_solver")

def _ccs_summary(attempts: List[Dict[str, Any]], n_attempts: int) -> Dict[str, Any]:
    """Correct attempts / attempts made; a failed generation or judgment counts as wrong."""
    judged = [a for a in attempts if a.get("evaluation_status") == "SUCCESS"]
    correct = sum(1 for a in judged if a.get("is_correct") is True)
    return {
        "n_attempts": int(n_attempts),
        "n_judged": len(judged),
        "n_correct": correct,
        "ccs": (correct / n_attempts) if n_attempts else None,
    }


def process_single_question(
    target_query: str,
    ground_truth: str,
    exemplar_data: Dict[str, Any],
    embedding_model: Any,
    api_manager_solve: Any,
    api_manager_eval: Any,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Executes Phase 1 and Phase 2 of the Merging dataset construction logic.

    Every question's log keeps the whole record, accepted or not: R1 and R2
    (the two most similar retrieved samples), every zero-shot ("base") and
    two-shot (R1 + R2) CCS attempt with its judgment, and the main question
    solved once with R1 and once with R2 (``q_r1`` / ``q_r2``, judged too).
    ``main_question_ccs`` summarizes them in the same layout as Layer 1's
    run-log field. Acceptance and the dataset entry are unchanged: accepted
    when the two-shot CCS beats the base CCS (or is > 0 without the base
    check); the label is the first correct two-shot answer.
    """
    model_name = _get_model_name(api_manager_solve, config)

    # Load specific configs
    ccs_n = max(1, int(config.get("MERGING_DS_CCS_N", 5)))
    temperature = config.get("MERGING_DS_TEMPERATURE", 0.7)
    use_base_check = config.get("MERGING_DS_BASE_CHECK", True)

    result_log = {
        "status": "PENDING",
        "target_query": target_query,
        "few_shot_ccs": 0.0,
        "base_ccs": 0.0,
        "retrieved": [],
        "base_ccs_attempts": [],
        "few_shot_ccs_attempts": [],
        "q_r1": None,
        "q_r2": None,
        "main_question_ccs": None,
        "dataset_entry": None,
        "error_info": None
    }

    # =========================================================================
    # STEP 0: RETRIEVAL (Get R1 and R2)
    # =========================================================================
    retrieval_res = retrieve(
        target_query=target_query,
        embedding_model=embedding_model,
        exemplar_questions=exemplar_data['questions'],
        embedded_exemplars=exemplar_data['embeddings'],
        top_k=2, # We specifically need exactly 2 retrieved samples
        question_to_index_map=exemplar_data.get('question_to_index')
    )

    if retrieval_res['status'] != 'SUCCESS' or len(retrieval_res['retrieved_indices']) < 2:
        result_log['status'] = "FAILURE"
        result_log['error_info'] = "Failed to retrieve 2 exemplars."
        return result_log

    idx_r1, idx_r2 = retrieval_res['retrieved_indices'][:2]
    scores = list(retrieval_res.get('retrieved_similarity_scores') or [])
    result_log['retrieved'] = [
        {
            "name": name,
            "retrieval_position": position,
            "corpus_index": int(index),
            "similarity_score": float(scores[position]) if position < len(scores) else None,
            "question": exemplar_data['questions'][index],
        }
        for position, (name, index) in enumerate((("R1", idx_r1), ("R2", idx_r2)))
    ]

    r1_text = EXEMPLAR_FORMAT.format(question=exemplar_data['questions'][idx_r1], solution=exemplar_data['solutions'][idx_r1])
    r2_text = EXEMPLAR_FORMAT.format(question=exemplar_data['questions'][idx_r2], solution=exemplar_data['solutions'][idx_r2])

    # =========================================================================
    # PHASE 1 + 2: every solve of the main question (independent calls)
    # =========================================================================
    # Two-shot CCS (R1 + R2) and base CCS: ccs_n attempts each. Q|R1 and Q|R2:
    # one solve each. One shared task list keeps QUESTION_PARALLEL_MAX_WORKERS
    # as the cap for the whole question rather than multiplying worker pools.
    prompt_target = create_final_reasoning_prompt(target_query, [r1_text, r2_text], config)
    prompt_base = (
        create_final_reasoning_prompt_simple(target_query, config)
        if use_base_check
        else None
    )
    prompt_r1 = create_final_reasoning_prompt(target_query, [r1_text], config)
    prompt_r2 = create_final_reasoning_prompt(target_query, [r2_text], config)

    def run_attempt(prompt: str, group: str, attempt_index: int) -> Dict[str, Any]:
        """Run one independent generation/evaluation pair."""
        resp = api_manager_solve.generate_content(
            prompt, model_name, temperature, avalai_role="final_solver"
        )
        generated = resp.get('status') == 'SUCCESS' and bool(resp.get('text'))
        record = {
            "group": group,
            "attempt_index": attempt_index,
            "response": resp,
            "text": resp.get('text') if generated else None,
            "generation_status": "SUCCESS" if generated else "FAILURE",
            "is_correct": None,
            "evaluation_status": "EMPTY_CANDIDATE",
        }
        if generated:
            eval_res = evaluate_single_answer_with_llm(
                resp.get('text', ''), ground_truth, api_manager_eval, config
            )
            record["evaluation_status"] = eval_res.get('status', 'FAILURE')
            if record["evaluation_status"] == 'SUCCESS':
                record["is_correct"] = bool(eval_res.get('is_correct'))
        return record

    tasks = [
        lambda attempt_index=i: run_attempt(prompt_target, "few_shot", attempt_index)
        for i in range(ccs_n)
    ]
    if use_base_check:
        tasks.extend(
            lambda attempt_index=i: run_attempt(prompt_base, "base", attempt_index)
            for i in range(ccs_n)
        )
    tasks.append(lambda: run_attempt(prompt_r1, "q_r1", 0))
    tasks.append(lambda: run_attempt(prompt_r2, "q_r2", 0))

    results = run_parallel_api_calls(tasks, config)

    def logged(record: Dict[str, Any]) -> Dict[str, Any]:
        return {key: record[key] for key in (
            "attempt_index", "text", "generation_status", "is_correct", "evaluation_status")}

    few_shot_results = sorted(
        (r for r in results if r["group"] == "few_shot"), key=lambda r: r["attempt_index"])
    base_results = sorted(
        (r for r in results if r["group"] == "base"), key=lambda r: r["attempt_index"])
    q_r1 = next(r for r in results if r["group"] == "q_r1")
    q_r2 = next(r for r in results if r["group"] == "q_r2")

    result_log['few_shot_ccs_attempts'] = [logged(r) for r in few_shot_results]
    result_log['base_ccs_attempts'] = [logged(r) for r in base_results]
    result_log['q_r1'] = logged(q_r1)
    result_log['q_r2'] = logged(q_r2)

    few_shot_summary = _ccs_summary(few_shot_results, ccs_n)
    few_shot_ccs = few_shot_summary["ccs"]
    result_log['few_shot_ccs'] = few_shot_ccs

    base_ccs = 0.0
    base_summary = None
    if use_base_check:
        base_summary = _ccs_summary(base_results, ccs_n)
        base_ccs = base_summary["ccs"]
        result_log['base_ccs'] = base_ccs

    def one_shot(record: Dict[str, Any], position: int) -> Dict[str, Any]:
        return {
            "corpus_index": result_log['retrieved'][position]["corpus_index"],
            "is_correct": record["is_correct"],
            "evaluation_status": record["evaluation_status"],
        }

    result_log['main_question_ccs'] = {
        "schema_version": 1,
        "R1": {k: result_log['retrieved'][0][k] for k in ("retrieval_position", "corpus_index", "similarity_score")},
        "R2": {k: result_log['retrieved'][1][k] for k in ("retrieval_position", "corpus_index", "similarity_score")},
        "zero_shot": base_summary,
        "one_shot_R1": one_shot(q_r1, 0),
        "one_shot_R2": one_shot(q_r2, 1),
        "two_shot_R1_R2": few_shot_summary,
    }

    # An unjudged attempt would leave the record (and maybe the acceptance)
    # incomplete; the question is retried rather than saved as done.
    unfinished = [
        r for r in results
        if r["generation_status"] != "SUCCESS" or r["evaluation_status"] != "SUCCESS"
    ]
    if unfinished:
        result_log['status'] = "FAILURE"
        result_log['error_info'] = (
            f"{len(unfinished)} of {len(results)} main-question solves were not generated or judged."
        )
        return result_log

    # 1C. Check Acceptance Criteria
    accepted = False
    if use_base_check:
        if few_shot_ccs > base_ccs:
            accepted = True
    else:
        if few_shot_ccs > 0:
            accepted = True

    if not accepted:
        result_log['status'] = "REJECTED"
        result_log['error_info'] = f"Failed criteria. Few-Shot CCS: {few_shot_ccs}, Base CCS: {base_ccs}"
        return result_log

    # Pick the first correct answer as our label (Q_target)
    label_target = next(r["text"] for r in few_shot_results if r["is_correct"])

    # We do NOT filter on Q_R1 / Q_R2 correctness. We take them exactly as generated.
    q_r1_solution = q_r1['text']
    q_r2_solution = q_r2['text']

    # =========================================================================
    # PHASE 3: DATASET ASSEMBLY
    # =========================================================================
    # We construct the simulated few-shot examples using the same main question,
    # but pairing it with the two different generated solutions.
    fake_exemplar_1 = EXEMPLAR_FORMAT.format(question=target_query, solution=q_r1_solution)
    fake_exemplar_2 = EXEMPLAR_FORMAT.format(question=target_query, solution=q_r2_solution)

    # Use the existing prompt creator to perfectly format the final fine-tuning input
    # This ensures it exactly matches the structure the LLM will see in production
    dataset_input_prompt = create_final_reasoning_prompt(target_query, [fake_exemplar_1, fake_exemplar_2], config)

    result_log['status'] = "SUCCESS"
    result_log['dataset_entry'] = {
        "input_prompt": dataset_input_prompt,
        "label": label_target
    }

    return result_log

def build_merging_dataset(
    hard_questions: List[str],
    hard_solutions: List[str],
    exemplar_data: Dict[str, Any],
    embedding_model: Any,
    api_managers: Dict[str, Any],
    config: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Main orchestrator for building the Merging fine-tuning dataset.
    Handles progress tracking, saving/loading state, and iterating over queries.
    """
    logger.info("Starting Merging Dataset Construction.")
    
    # Get the appropriate API managers based on config
    solver_mgr = api_managers.get(config.get("API_PROVIDER_SOLVER", "gemini"))
    eval_mgr = api_managers.get(config.get("API_PROVIDER_EVALUATOR", "gemini"))
    
    exp_name = config.get("experiment_name", "merging_dataset_construction")
    
    # Set up file paths
    results_dir = config.get("RESULTS_DIR")
    dataset_filename = config.get("MERGING_DS_OUTPUT_FILENAME", "merging_fine_tuning_dataset.json")
    
    dataset_path = os.path.join(results_dir, dataset_filename)
    log_file_path = os.path.join(results_dir, f"{exp_name}_run_log.json")
    
    # Load existing progress to resume safely
    successful_dataset = load_json(dataset_path) or []
    full_logs = load_json(log_file_path) or []
    
    completed_indices = {
        log.get("original_index")
        for log in full_logs
        if "original_index" in log and _result_completed(log)
    }
    
    queries_to_process = [(idx, q) for idx, q in enumerate(hard_questions) if idx not in completed_indices]
    if distributed_enabled(config):
        owned_indices = set(config.get("_DISTRIBUTED_ALLOWED_QUERY_INDICES", []))
        queries_to_process = [
            (index, query)
            for index, query in queries_to_process
            if index in owned_indices
        ]
    
    if not queries_to_process:
        if distributed_enabled(config):
            if not os.path.exists(dataset_path) and not save_json_atomic(
                successful_dataset, dataset_path
            ):
                raise RuntimeError("Failed to initialize merging dataset shard")
            if not os.path.exists(log_file_path) and not save_json_atomic(
                full_logs, log_file_path
            ):
                raise RuntimeError("Failed to initialize merging run-log shard")
        logger.info(f"All queries for '{exp_name}' are already processed. Returning existing results.")
        return full_logs

    if config.get("BATCH_PROCESSING_ENABLED", False):
        ground_truths = {}
        for original_idx, query in queries_to_process:
            gt = None
            if hard_solutions and original_idx < len(hard_solutions):
                gt = hard_solutions[original_idx]
            elif 'ground_truths' in exemplar_data and original_idx < len(exemplar_data['ground_truths']):
                gt = exemplar_data['ground_truths'][original_idx]
            elif 'solutions' in exemplar_data and len(exemplar_data['solutions']) == len(hard_questions):
                gt = exemplar_data['solutions'][original_idx]
            if gt:
                ground_truths[original_idx] = gt
            else:
                logger.warning("Skipping index %s: No ground truth available.", original_idx)

        unindexed_logs = [log for log in full_logs if "original_index" not in log]
        logs_by_index = {
            log["original_index"]: log
            for log in full_logs
            if "original_index" in log
        }
        unindexed_dataset = [
            entry
            for entry in successful_dataset
            if "original_index" not in entry.get("metadata", {})
        ]
        dataset_by_index = {
            entry["metadata"]["original_index"]: entry
            for entry in successful_dataset
            if "original_index" in entry.get("metadata", {})
        }

        def ordered_logs() -> List[Dict[str, Any]]:
            return unindexed_logs + [
                logs_by_index[index] for index in sorted(logs_by_index)
            ]

        def ordered_dataset() -> List[Dict[str, Any]]:
            return unindexed_dataset + [
                dataset_by_index[index] for index in sorted(dataset_by_index)
            ]

        def worker(item: QuestionWorkItem) -> Dict[str, Any]:
            item_config = config.copy()
            item_config["_TARGET_BENCHMARK_FOR_QUERY"] = benchmark_name_for_target_index(
                config, item.index
            )
            result = process_single_question(
                target_query=item.question, ground_truth=ground_truths[item.index], exemplar_data=exemplar_data,
                embedding_model=embedding_model, api_manager_solve=solver_mgr, api_manager_eval=eval_mgr, config=item_config,
            )
            result["original_index"] = item.index
            if distributed_enabled(config):
                apply_distributed_run_log_contract(
                    result,
                    index=item.index,
                    question=item.question,
                    completed=_result_completed(result),
                )
            return result
        def commit(results: List[QuestionResult], _batch_id: str, batch_number: int) -> None:
            for result in results:
                value = result.value
                value.setdefault("original_index", result.item.index)
                value.setdefault("target_query", result.item.question)
                logs_by_index[result.item.index] = value
                if value.get("status") == "SUCCESS" and value.get("dataset_entry"):
                    entry = value["dataset_entry"]
                    entry["metadata"] = {"original_index": result.item.index, "few_shot_ccs": value.get("few_shot_ccs"), "base_ccs": value.get("base_ccs")}
                    dataset_by_index[result.item.index] = entry

            # Save the dataset first. If the log commit is interrupted, the
            # index map de-duplicates successful entries when that batch retries.
            if not save_json_atomic(ordered_dataset(), dataset_path):
                raise RuntimeError("Failed to commit merging dataset")
            if not save_json_atomic(ordered_logs(), log_file_path):
                raise RuntimeError("Failed to commit merging run logs")
            periodic_batch_sync_check(batch_number - 1, config)
        BatchCoordinator(config, exp_name, "merging").run(
            [QuestionWorkItem(index=index, question=query) for index, query in queries_to_process if index in ground_truths], worker, commit
        )
        return ordered_logs()

    for loop_idx, (original_idx, query) in enumerate(tqdm(queries_to_process, desc=f"Merging DS: {exp_name}")):
        
        # Safely extract ground truth
        gt = None
        if hard_solutions and original_idx < len(hard_solutions):
            gt = hard_solutions[original_idx]
        elif 'ground_truths' in exemplar_data and original_idx < len(exemplar_data['ground_truths']):
            gt = exemplar_data['ground_truths'][original_idx]
        elif 'solutions' in exemplar_data and len(exemplar_data['solutions']) == len(hard_questions):
            gt = exemplar_data['solutions'][original_idx]
            
        if not gt:
            logger.warning(f"Skipping index {original_idx}: No ground truth available.")
            continue
            
        # Process the single query
        refusal_mark = batch_refusals.mark()
        res = process_single_question(
            target_query=query,
            ground_truth=gt,
            exemplar_data=exemplar_data,
            embedding_model=embedding_model,
            api_manager_solve=solver_mgr,
            api_manager_eval=eval_mgr,
            config=config
        )
        # A refused provider batch fails every later call for its model, and
        # the saved log would mark this question done, so the run stops instead.
        batch_refusals.raise_if_refused(since=refusal_mark)

        # Add tracking metadata
        res['original_index'] = original_idx
        full_logs.append(res)
        
        # If accepted, add to the actual dataset file
        if res.get('status') == 'SUCCESS' and res.get('dataset_entry'):
            entry = res['dataset_entry']
            # Attach metadata to the final dataset entry for traceability
            entry['metadata'] = {
                "original_index": original_idx,
                "few_shot_ccs": res['few_shot_ccs'],
                "base_ccs": res['base_ccs']
            }
            successful_dataset.append(entry)
            
            # Save dataset progressively
            save_json(successful_dataset, dataset_path)
            print(f"\n   🌟 [ACCEPTED] Merging Dataset Size: {len(successful_dataset)}")
            
        # Save run logs progressively
        save_json(full_logs, log_file_path)
        periodic_sync_check(loop_idx, config)
        
    logger.info(f"Merging Dataset Construction Complete. Total valid dataset samples: {len(successful_dataset)}")
    return full_logs
