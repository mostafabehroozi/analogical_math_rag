"""Does the retrieval corpus help a benchmark? Zero-shot vs one-shot with the most similar vs a random example.

For every (benchmark, corpus) pair and every benchmark question, one answer (pass@1) per arm:

* ``zero_shot``        - the question alone (``mirror_hypothesis_gen_zero_shot_*`` template);
* ``one_shot_similar`` - one solved example: the corpus row nearest to the question (top-1 by the saved
  embeddings), as question + worked solution (``mirror_hypothesis_gen_*`` one-shot template);
* ``one_shot_random``  - the same prompt with a corpus row drawn at random (seeded per question and repeat).

If ``one_shot_similar`` beats ``one_shot_random``, the *relatedness* of the example helps, not just having one;
if both beat ``zero_shot``, any example helps. The gain is also reported by similarity level (does it grow
with the top-1 similarity?), per domain, and without questions whose nearest row is a near-copy.

Answers are multiple-choice letters judged by rules (src/multiple_choice.py), so no judge model is called.
Every answer is appended to a JSONL file as soon as it arrives; a rerun skips what is already there and retries
failed calls, so a stopped run resumes where it stopped.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.benchmark_data import load_multiple_choice_rows, select_positions
from src.duplicate_guard import text_similarity
from src.multiple_choice import evaluate_choice
from src.prompts import create_mirror_hypothesis_oneshot_prompt, create_mirror_hypothesis_zeroshot_prompt
from src.science_corpora import (
    ScienceCorpus, embedded_query_text, exemplar_solution, load_benchmark_vectors, load_corpus_embeddings,
    top_k_neighbours,
)

ARMS = ("zero_shot", "one_shot_similar", "one_shot_random")
VECTOR_SET = {"gpqa": "gpqa", "gpqa_main": "gpqa", "gpqa_diamond": "gpqa", "mmlu_pro": "mmlu_pro"}
DEFAULT_SETTINGS: Dict[str, Any] = {
    "arms": list(ARMS),
    "repeats": 1,                    # answers per question and arm (pass@1 each); >1 averages them
    "embedding_model": "Qwen3-Embedding-0.6B",
    "query_variant": "instructed",   # saved query vectors: "instructed" (Qwen3 query format), "plain", "question"
    "neighbours": 5,                 # nearest rows kept per question (reported; the similar arm uses the first)
    "skip_copies": False,            # True: the similar arm uses the nearest row that is not a near-copy
    "copy_text_threshold": 0.55,     # text similarity (src/duplicate_guard.py) at or above which a row is a copy
    "exemplar_max_chars": 12000,     # a longer worked solution keeps its start and end ("[...]" in between)
    "seed": 42,
    "temperature": 0.0,
    "max_attempts": 3,               # a failed call is retried in later rounds / reruns up to this many times
    "chunk_size": 60,                # calls per round; results are saved after every round
}


# --- planning ----------------------------------------------------------------------------------------------
def pair_name(pair: Mapping[str, Any]) -> str:
    return f"{pair['benchmark']}__{pair['corpus']}"


def _settings(settings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    merged = {**DEFAULT_SETTINGS, **(settings or {})}
    unknown = set(merged["arms"]) - set(ARMS)
    if unknown:
        raise ValueError(f"Unknown arm(s) {sorted(unknown)}; expected {ARMS}.")
    return merged


def random_exemplar(pair: str, question_id: Any, repeat: int, corpus_size: int, seed: int) -> int:
    """The random arm's corpus row for one question and repeat (the same on every run)."""
    return random.Random(f"random-exemplar:{pair}:{question_id}:{repeat}:{seed}").randrange(corpus_size)


def prepare_pair(pair: Mapping[str, Any], settings: Mapping[str, Any], local_dir: str, *,
                 download_fn: Optional[Callable[..., str]] = None,
                 load_dataset_fn: Optional[Callable[..., Any]] = None,
                 log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Everything one pair needs before any model call: questions, neighbours, random rows, example texts.

    ``pair``: ``{"benchmark": "gpqa", "corpus": "Nemotron-Science-v1", "sample": None}`` (``sample`` = a
    count, share or "15%" of the benchmark's questions, seeded; None = all).

    ``corpus`` may join several corpora with "+" (e.g. "Nemotron-Science-v1+OpenScienceReasoning-2"): they are
    searched as one pool (all embedded with the same model and recipe, so their scores compare), the similar arm
    takes the best row of any of them and the random arm a row drawn uniformly from all of them. A row is then
    numbered in the joined pool (the second corpus starts after the first one's last row) and every example
    names the corpus it came from.
    """
    cfg = _settings(settings)
    benchmark, corpus_name = pair["benchmark"], pair["corpus"]
    name = pair_name(pair)
    if benchmark not in VECTOR_SET:
        raise ValueError(f"No saved query vectors for {benchmark!r}; expected one of {list(VECTOR_SET)}.")

    rows = load_multiple_choice_rows(benchmark, load_dataset_fn, download_fn=download_fn)
    positions = select_positions(benchmark, len(rows), pair.get("sample"), cfg["seed"])
    rows = [rows[i] for i in positions]
    log(f"[{name}] {len(rows)} questions" + (f" (sample {pair.get('sample')!r})" if pair.get("sample") else ""))

    vectors, vector_rows, vector_info = load_benchmark_vectors(
        VECTOR_SET[benchmark], cfg["embedding_model"], local_dir, variant=cfg["query_variant"],
        download_fn=download_fn)
    id_key = "record_id" if VECTOR_SET[benchmark] == "gpqa" else "question_id"
    by_id = {str(entry[id_key]): i for i, entry in enumerate(vector_rows)}
    missing = [row["id"] for row in rows if str(row["id"]) not in by_id]
    if missing:
        raise ValueError(f"[{name}] {len(missing)} questions have no saved vector (first: {missing[:5]}).")
    vector_index = [by_id[str(row["id"])] for row in rows]
    mismatched = [row["id"] for row, v in zip(rows, vector_index)
                  if _sha1(embedded_query_text(row["question"], row["stem"], cfg["query_variant"]))
                  != vector_rows[v]["text_sha1"]]
    if mismatched:
        raise ValueError(
            f"[{name}] {len(mismatched)} of {len(rows)} questions differ from the text their saved vector was "
            f"made from (first ids: {mismatched[:5]}); the question text or option order changed.")
    other_letters = [row["id"] for row, v in zip(rows, vector_index)
                     if vector_rows[v].get("answer") not in (None, row["answer"])]
    if other_letters:
        raise ValueError(f"[{name}] correct letters differ from the saved rows for ids {other_letters[:5]}.")
    queries = vectors[vector_index]
    log(f"[{name}] all {len(rows)} questions match their saved {vector_info['name']} vectors (sha1)")

    parts = corpus_name.split("+")
    matrices, manifests, offsets, total = [], [], [], 0
    k = int(cfg["neighbours"])
    found_index, found_score = [], []
    t0 = time.time()
    for part in parts:
        matrix, manifest = load_corpus_embeddings(part, cfg["embedding_model"], local_dir, download_fn=download_fn)
        index, score = top_k_neighbours(queries, matrix, k=k)
        matrices.append(matrix)
        manifests.append(manifest)
        offsets.append(total)
        found_index.append(index + total)
        found_score.append(score)
        total += len(matrix)
    neighbour_index, neighbour_score = np.concatenate(found_index, 1), np.concatenate(found_score, 1)
    order = np.argsort(-neighbour_score, axis=1, kind="stable")[:, :k]
    neighbour_index = np.take_along_axis(neighbour_index, order, 1)
    neighbour_score = np.take_along_axis(neighbour_score, order, 1)
    log(f"[{name}] nearest {k} of {total:,} corpus rows found in {time.time() - t0:.0f} s; "
        f"top-1 similarity median {np.median(neighbour_score[:, 0]):.3f}")

    def locate(global_row: int) -> Tuple[int, int]:
        """(part, row in that corpus) of a row of the joined pool."""
        part = int(np.searchsorted(offsets, global_row, side="right") - 1)
        return part, int(global_row - offsets[part])

    repeats = int(cfg["repeats"])
    random_rows = {(str(row["id"]), r): random_exemplar(name, row["id"], r, total, cfg["seed"])
                   for row in rows for r in range(repeats)}
    needed = set(int(i) for i in neighbour_index.ravel()) | set(random_rows.values())
    t0 = time.time()
    texts: Dict[int, Dict[str, str]] = {}
    for p, part in enumerate(parts):
        mine = {locate(g)[1]: g for g in needed if locate(g)[0] == p}
        if not mine:
            continue
        corpus = ScienceCorpus(part, local_dir, download_fn=download_fn)
        for local, text in corpus.rows(sorted(mine)).items():
            texts[mine[local]] = {**text, "corpus": part}
    log(f"[{name}] {len(texts):,} example rows read from {corpus_name} in {time.time() - t0:.0f} s "
        "(every question checked against its embedded sha1)")
    used = set(random_rows.values())

    questions = []
    for qpos, row in enumerate(rows):
        neighbours = []
        for rank, (index, score) in enumerate(zip(neighbour_index[qpos], neighbour_score[qpos])):
            corpus_question = texts[int(index)]["question"]
            # A corpus copy usually carries its own options: compare with and without the benchmark's options.
            copy = max(text_similarity(row["stem"], corpus_question),
                       text_similarity(row["question"], corpus_question))
            neighbours.append({"rank": rank, "row": int(index), "similarity": float(score),
                               "corpus": texts[int(index)]["corpus"],
                               "text_similarity": round(float(copy), 4),
                               "copy": bool(copy >= cfg["copy_text_threshold"])})
        similar = neighbours[0]
        if cfg["skip_copies"]:
            similar = next((n for n in neighbours if not n["copy"]), neighbours[-1])
        used.add(similar["row"])
        randoms = {}
        for r in range(repeats):
            index = random_rows[(str(row["id"]), r)]
            part, local = locate(index)
            randoms[r] = {"row": index, "corpus": parts[part],
                          "similarity": float(np.dot(queries[qpos], np.asarray(matrices[part][local], np.float32)))}
        meta = {k: row[k] for k in ("domain", "subdomain", "in_main", "in_diamond", "category", "src") if k in row}
        questions.append({"id": row["id"], "question": row["question"], "stem": row["stem"],
                          "answer": row["answer"], "n_options": row["n_options"], "options": row["options"],
                          "meta": meta, "neighbours": neighbours, "similar": similar, "random": randoms})
    # Rows shown in a prompt keep their worked solution; the other neighbours only their question (RAM).
    texts = {index: (text if index in used else {"question": text["question"], "corpus": text["corpus"]})
             for index, text in texts.items()}
    return {"name": name, "benchmark": benchmark, "corpus": corpus_name, "questions": questions, "texts": texts,
            "settings": cfg, "query_vectors": vector_info["name"],
            "corpus_manifest": [{k: m.get(k) for k in ("rows", "dim", "text", "source_revision")} for m in manifests]}


def _sha1(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# --- prompts and calls -------------------------------------------------------------------------------------
def build_prompt(plan: Mapping[str, Any], question: Mapping[str, Any], arm: str, repeat: int,
                 config: Mapping[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """(prompt, the example used or None) for one question, arm and repeat."""
    cfg = {**config, "_TARGET_BENCHMARK_FOR_QUERY": plan["benchmark"]}
    if arm == "zero_shot":
        return create_mirror_hypothesis_zeroshot_prompt(question["question"], cfg), None
    example = question["similar"] if arm == "one_shot_similar" else question["random"][repeat]
    text = plan["texts"][example["row"]]
    solution = exemplar_solution(text["reasoning"], text["answer"], plan["settings"]["exemplar_max_chars"])
    return create_mirror_hypothesis_oneshot_prompt(question["question"], text["question"], solution, cfg), example


def result_key(pair: str, arm: str, question_id: Any, repeat: int) -> str:
    return f"{pair}|{arm}|{question_id}|{repeat}"


SETTINGS_IN_FINGERPRINT = ("embedding_model", "query_variant", "skip_copies", "copy_text_threshold",
                           "exemplar_max_chars", "seed", "temperature")


def settings_fingerprint(plan: Mapping[str, Any], model_name: str) -> str:
    """What makes two answers comparable: the model, the pair, the examples' settings and the templates."""
    from src.prompts import PROMPT_TEMPLATES

    cfg = plan["settings"]
    templates = [PROMPT_TEMPLATES[n] for n in ("mirror_hypothesis_gen_zero_shot_mcq_v1", "mirror_hypothesis_gen_mcq_v1")]
    payload = {"model": model_name, "pair": plan["name"], **{k: cfg.get(k) for k in SETTINGS_IN_FINGERPRINT},
               "templates": _sha1("\n".join(templates))}
    return _sha1(json.dumps(payload, sort_keys=True))[:12]


def check_fingerprints(plans: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
                       model_name: str) -> None:
    """Refuse to add answers to a results file whose earlier answers were made with other settings."""
    for plan in plans:
        expected = settings_fingerprint(plan, model_name)
        other = {r.get("settings_id") for r in results.values()
                 if r.get("pair") == plan["name"] and r.get("status") == "SUCCESS"} - {expected}
        if other:
            raise ValueError(
                f"{plan['name']}: the results file already holds answers made with other settings "
                f"(model, embedding/query settings, example length, seed or prompt templates; ids {sorted(map(str, other))} "
                f"vs {expected}). Use a new RUN_NAME for the new settings, or restore the old ones.")


def load_results(path: str) -> Dict[str, Dict[str, Any]]:
    """The newest record per key from a results JSONL file (later lines win; a torn last line is skipped)."""
    out: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[record["key"]] = record
    return out


def _append(path: str, records: Iterable[Mapping[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            torn = handle.read(1) != b"\n"
        if torn:  # a write cut off by a crash: start the next record on its own line
            with open(path, "a", encoding="utf-8") as handle:
                handle.write("\n")
    with open(path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def pending_tasks(plans: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
                  max_attempts: Optional[int] = None,
                  session_attempts: Optional[Mapping[str, int]] = None) -> List[Tuple[int, int, str, int]]:
    """(plan, question, arm, repeat) without an answer yet.

    A failed call counts against ``max_attempts`` only within one run (``session_attempts``); a new run of the
    cell retries it again, so an outage never drops questions for good. Ordered repeat by repeat, question by
    question, all arms of a question together, so a stopped run leaves every arm with the same questions.
    """
    tasks = []
    for p, plan in enumerate(plans):
        cfg = plan["settings"]
        for repeat in range(int(cfg["repeats"])):
            for q, question in enumerate(plan["questions"]):
                for arm in cfg["arms"]:
                    key = result_key(plan["name"], arm, question["id"], repeat)
                    old = results.get(key)
                    if old and old["status"] == "SUCCESS":
                        continue
                    if max_attempts is not None and session_attempts and session_attempts.get(key, 0) >= max_attempts:
                        continue
                    tasks.append((p, q, arm, repeat))
    return tasks


def run_experiment(plans: Sequence[Mapping[str, Any]], api_manager: Any, model_name: str,
                   config: Mapping[str, Any], results_path: str, *,
                   run_parallel: Callable[[List[Callable[[], Any]], Mapping[str, Any]], List[Any]],
                   on_round: Optional[Callable[[], None]] = None, log: Callable[[str], None] = print,
                   max_rounds: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
    """Answer every pending (pair, arm, question, repeat); append each result to ``results_path``.

    ``run_parallel(tasks, config)`` runs the calls (src/parallel_utils.run_parallel_api_calls);
    ``on_round()`` is called after every saved round (e.g. to upload the results file).
    """
    results = load_results(results_path)
    check_fingerprints(plans, results, model_name)
    fingerprints = [settings_fingerprint(plan, model_name) for plan in plans]
    settings = plans[0]["settings"] if plans else DEFAULT_SETTINGS
    max_attempts, chunk = int(settings["max_attempts"]), int(settings["chunk_size"])
    session_attempts: Dict[str, int] = {}
    rounds = 0
    while True:
        tasks = pending_tasks(plans, results, max_attempts, session_attempts)
        if not tasks or (max_rounds is not None and rounds >= max_rounds):
            break
        batch, rounds = tasks[:chunk], rounds + 1
        t0 = time.time()

        def call(task: Tuple[int, int, str, int]) -> Dict[str, Any]:
            p, q, arm, repeat = task
            plan, question = plans[p], plans[p]["questions"][task[1]]
            prompt, example = build_prompt(plan, question, arm, repeat, config)
            started = time.time()
            response = api_manager.generate_content(prompt, model_name, plan["settings"]["temperature"],
                                                    avalai_role="final_solver")
            while isinstance(response, list):
                response = response[0] if response else {"status": "FAILURE"}
            text = response.get("text") if isinstance(response, dict) else None
            ok = isinstance(response, dict) and response.get("status") == "SUCCESS" and bool(text)
            key = result_key(plan["name"], arm, question["id"], repeat)
            record = {
                "key": key, "pair": plan["name"], "benchmark": plan["benchmark"], "corpus": plan["corpus"],
                "arm": arm, "question_id": question["id"], "repeat": repeat, "model": model_name,
                "example_row": example["row"] if example else None,
                "example_corpus": example.get("corpus") if example else None,
                "example_similarity": example["similarity"] if example else None,
                "prompt_chars": len(prompt), "seconds": round(time.time() - started, 2),
                "attempts": results.get(key, {}).get("attempts", 0) + 1, "settings_id": fingerprints[p],
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if ok:
                verdict = evaluate_choice(text, question["answer"], question["n_options"], question.get("options"))
                record.update(status="SUCCESS", response=text, chosen=verdict["chosen"],
                              answer=question["answer"], is_correct=bool(verdict["is_correct"]),
                              judge_method=verdict["judge_method"])
            else:
                record.update(status="API_FAILURE", response=None, chosen=None, answer=question["answer"],
                              is_correct=None, error=str((response or {}).get("error_message")
                                                         if isinstance(response, dict) else response)[:500])
            return record

        records = run_parallel([lambda t=t: call(t) for t in batch], config)
        _append(results_path, records)
        for record in records:
            session_attempts[record["key"]] = session_attempts.get(record["key"], 0) + 1
        for record in records:
            results[record["key"]] = record
        done = sum(1 for r in results.values() if r["status"] == "SUCCESS")
        failed = sum(1 for r in records if r["status"] != "SUCCESS")
        log(f"round {rounds}: {len(records)} answers in {time.time() - t0:.0f} s ({failed} failed); "
            f"{done} answered in total, {len(tasks) - len(records)} still to do")
        if on_round:
            on_round()
        if records and failed == len(records):
            sample = next((r.get("error") for r in records if r.get("error")), "")
            log(f"STOPPED: every call of round {rounds} failed (e.g. {sample!r}). Fix the provider and run this "
                "cell again; answered questions are kept and failed ones are retried.")
            break
    return results


# --- report ------------------------------------------------------------------------------------------------
def wilson(successes: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (b, c = discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _bootstrap_ci(values: np.ndarray, seed: int = 0, n: int = 2000) -> Tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def question_table(plans: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]]):
    """One row per (pair, question, arm): mean correctness over the answered repeats, plus the question's facts."""
    import pandas as pd

    rows = []
    for plan in plans:
        for question in plan["questions"]:
            for arm in plan["settings"]["arms"]:
                got = [results.get(result_key(plan["name"], arm, question["id"], r))
                       for r in range(int(plan["settings"]["repeats"]))]
                got = [g for g in got if g and g["status"] == "SUCCESS"]
                if not got:
                    continue
                meta = question["meta"]
                rows.append({
                    "pair": plan["name"], "question_id": question["id"], "arm": arm,
                    "correct": float(np.mean([g["is_correct"] for g in got])), "answers": len(got),
                    "no_letter": float(np.mean([g["judge_method"] == "choice_not_found" for g in got])),
                    "top1_similarity": question["neighbours"][0]["similarity"],
                    "top1_copy": question["neighbours"][0]["copy"],
                    "example_similarity": float(np.mean([g["example_similarity"] for g in got]))
                    if arm != "zero_shot" else None,
                    # GPQA domain / MMLU-Pro category, one column for both
                    "group": meta.get("domain", meta.get("category")),
                    **meta,
                })
    return pd.DataFrame(rows)


REPORT_KEYS = ("accuracy", "paired", "by_similarity_level", "by_group", "without_copies", "similarity", "missing")


def summarize(plans: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
              similarity_bins: int = 5) -> Dict[str, Any]:
    """Accuracy per arm, paired differences, gain by similarity level, per domain, without copies, gaps.

    ``accuracy`` has two numbers per arm: over every question it answered, and over the questions answered in
    every arm (``common_*``: the fair comparison; differs only while answers are missing).
    """
    import pandas as pd

    table = question_table(plans, results)
    out: Dict[str, Any] = {"questions": table, "copies": {}}
    for key in REPORT_KEYS:
        out[key] = pd.DataFrame()
    expected = {(plan["name"], arm): len(plan["questions"]) for plan in plans for arm in plan["settings"]["arms"]}
    answered = table.groupby(["pair", "arm"]).size().to_dict() if not table.empty else {}
    out["missing"] = pd.DataFrame([{"pair": pair, "arm": arm, "questions": n, "answered": answered.get((pair, arm), 0),
                                    "missing": n - answered.get((pair, arm), 0)}
                                   for (pair, arm), n in expected.items()])
    out["copies"] = {plan["name"]: int(sum(q["neighbours"][0]["copy"] for q in plan["questions"])) for plan in plans}
    if table.empty:
        return out
    wide = table.pivot_table(index=["pair", "question_id"], columns="arm", values="correct")
    facts = table.drop_duplicates(["pair", "question_id"]).set_index(["pair", "question_id"])
    arms = [a for a in ARMS if a in wide.columns]
    complete = wide.dropna(subset=arms)  # questions answered in every arm: the paired comparison

    accuracy = []
    for pair, block in table.groupby("pair"):
        common = complete.xs(pair, level="pair") if pair in complete.index.get_level_values("pair") else None
        for arm in arms:
            part = block[block["arm"] == arm]
            low, high = wilson(part["correct"].sum(), len(part))
            entry = {"pair": pair, "arm": arm, "questions": len(part), "accuracy": part["correct"].mean(),
                     "ci95_low": low, "ci95_high": high, "no_letter_rate": part["no_letter"].mean()}
            if common is not None and len(common):
                c_low, c_high = wilson(common[arm].sum(), len(common))
                entry.update(common_questions=len(common), common_accuracy=common[arm].mean(),
                             common_ci95_low=c_low, common_ci95_high=c_high)
            accuracy.append(entry)
    out["accuracy"] = pd.DataFrame(accuracy)

    paired = []
    for (a, b) in (("one_shot_similar", "zero_shot"), ("one_shot_random", "zero_shot"),
                   ("one_shot_similar", "one_shot_random")):
        if a not in arms or b not in arms:
            continue
        for pair, block in complete.groupby(level="pair"):
            diff = (block[a] - block[b]).to_numpy()
            low, high = _bootstrap_ci(diff)
            # McNemar on each question's majority answer (with repeats=1, simply right/wrong)
            first, second = block[a] > 0.5, block[b] > 0.5
            only_first, only_second = int((first & ~second).sum()), int((~first & second).sum())
            paired.append({"pair": pair, "comparison": f"{a} - {b}", "questions": len(diff),
                           "difference": diff.mean(), "ci95_low": low, "ci95_high": high,
                           "only_first_right": only_first, "only_second_right": only_second,
                           "mcnemar_p": mcnemar_p(only_first, only_second)})
    out["paired"] = pd.DataFrame(paired)

    by_level = []
    for pair, block in complete.groupby(level="pair"):
        sims = facts.loc[block.index, "top1_similarity"]
        labels = pd.qcut(sims.rank(method="first"), q=min(similarity_bins, len(block)), labels=False).to_numpy()
        for level in sorted(set(labels)):
            members = block[labels == level]
            level_sims = sims[labels == level]
            entry = {"pair": pair, "similarity_level": int(level) + 1, "questions": len(members),
                     "top1_similarity_from": float(level_sims.min()), "top1_similarity_to": float(level_sims.max())}
            for arm in arms:
                entry[arm] = members[arm].mean()
            if "one_shot_similar" in arms and "zero_shot" in arms:
                entry["gain_similar_vs_zero"] = entry["one_shot_similar"] - entry["zero_shot"]
            if "one_shot_similar" in arms and "one_shot_random" in arms:
                entry["gain_similar_vs_random"] = entry["one_shot_similar"] - entry["one_shot_random"]
            by_level.append(entry)
    out["by_similarity_level"] = pd.DataFrame(by_level)

    if table["group"].notna().any():
        out["by_group"] = (table.groupby(["pair", "group", "arm"])["correct"].agg(["mean", "count"])
                           .unstack("arm"))
    if "in_diamond" in table.columns:
        out["by_gpqa_subset"] = {
            subset: table[table[flag].fillna(False).astype(bool)].groupby(["pair", "arm"])["correct"].mean().unstack()
            for subset, flag in (("diamond", "in_diamond"), ("main", "in_main"))}
    no_copy = table[~table["top1_copy"].astype(bool)]
    out["without_copies"] = no_copy.groupby(["pair", "arm"])["correct"].agg(["mean", "count"]).unstack("arm")
    examples = table[table["arm"] != "zero_shot"]
    if not examples.empty:
        out["similarity"] = (examples.groupby(["pair", "arm"])["example_similarity"].describe()
                             [["mean", "25%", "50%", "75%"]])
    return out
