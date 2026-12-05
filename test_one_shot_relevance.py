"""Multiple-choice benchmarks (GPQA, MMLU-Pro), science corpora and the one-shot relevance experiment."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from src import benchmark_data, one_shot_relevance as osr, science_corpora
from src.evaluation import evaluate_single_answer_with_llm
from src.multiple_choice import evaluate_choice, extract_choice_letter, option_count, with_options
from src.prompts import (
    PROMPT_TEMPLATES, create_mirror_hypothesis_oneshot_prompt, create_mirror_hypothesis_zeroshot_prompt,
    template_for_question,
)


# --- answer letters ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,letter", [
    ("Rationale:\nblah\n\nFinal Answer:\nB", "B"),
    ("Final Answer: (C)", "C"),
    ("**Final Answer:** **D**", "D"),
    ("Final Answer:\n[A]", "A"),
    ("Final Answer: C) 42 J", "C"),
    ("so the energy is 3 eV.\n\nFinal Answer:\n\\boxed{B}", "B"),
    ("Final Answer: The correct option is (D) because", "D"),
    ("A force acts ... The answer is B.", "B"),
    ("... therefore option C is right.", "C"),
    ("B", "B"),
    ("(A)", "A"),
    ("Answer: \\boxed{\\text{C}}", "C"),
    ("Final answer: A force of 3 N acts", None),
    ("I cannot tell.", None),
    ("", None),
])
def test_extract_choice_letter(text, letter):
    assert extract_choice_letter(text, 4) == letter


def test_extract_choice_letter_respects_option_count_and_uses_last_marker():
    assert extract_choice_letter("Final Answer: E", 4) is None
    assert extract_choice_letter("Final Answer: E", 10) == "E"
    assert extract_choice_letter("The answer is A... wait. Final Answer: D", 4) == "D"


def test_with_options_and_option_count():
    text = with_options(" What? ", ["x", " y ", "z"])
    assert text == "What?\n\nA) x\nB) y\nC) z"
    assert option_count(text) == 3


def test_evaluate_choice():
    assert evaluate_choice("Final Answer: B", "B")["is_correct"] is True
    wrong = evaluate_choice("Final Answer: C", "B")
    assert wrong["is_correct"] is False and wrong["chosen"] == "C"
    missing = evaluate_choice("no idea", "B")
    assert missing["is_correct"] is False and missing["judge_method"] == "choice_not_found"


def test_evaluator_uses_rules_for_multiple_choice_and_llm_otherwise():
    class Boom:
        provider_name = "kaggle"

        def generate_content(self, *a, **k):
            raise AssertionError("no judge call for a multiple-choice question")

    config = {"_TARGET_BENCHMARK_FOR_QUERY": "gpqa", "KAGGLE_MODEL_NAME_EVALUATOR": "m"}
    result = evaluate_single_answer_with_llm("Final Answer: D", "D", Boom(), config)
    assert result["is_correct"] is True and result["status"] == "SUCCESS"

    # A retrieved example's worked solution in a GPQA run (mirror steps) is not a letter: the LLM judge decides.
    class Judge:
        provider_name = "kaggle"

        def generate_content(self, *a, **k):
            return {"status": "SUCCESS", "text": "Evaluation: true"}

    judged = evaluate_single_answer_with_llm("x = 2", "Reasoning ... so x = 2.", Judge(),
                                             {**config, "DEFAULT_EVALUATOR_TEMPERATURE": 0.0})
    assert judged["is_correct"] is True and "judge_method" not in judged

    class Judge:
        provider_name = "kaggle"
        calls = 0

        def generate_content(self, *a, **k):
            Judge.calls += 1
            return {"status": "SUCCESS", "text": "Evaluation: true"}

    math_config = {"_TARGET_BENCHMARK_FOR_QUERY": "math500", "KAGGLE_MODEL_NAME_EVALUATOR": "m",
                   "DEFAULT_EVALUATOR_TEMPERATURE": 0.0}
    assert evaluate_single_answer_with_llm("x = 2", "2", Judge(), math_config)["is_correct"] is True
    assert Judge.calls == 1


# --- prompts -----------------------------------------------------------------------------------------------
def test_templates_switch_to_multiple_choice_variants_only_for_mcq_benchmarks():
    math_cfg, mcq_cfg = {"_TARGET_BENCHMARK_FOR_QUERY": "math500"}, {"_TARGET_BENCHMARK_FOR_QUERY": "mmlu_pro"}
    assert template_for_question("mirror_hypothesis_gen_v1", math_cfg) == "mirror_hypothesis_gen_v1"
    assert template_for_question("mirror_hypothesis_gen_v1", mcq_cfg) == "mirror_hypothesis_gen_mcq_v1"
    assert template_for_question("layer1_grouping_solver_v1", mcq_cfg) == "layer1_grouping_solver_mcq_v1"
    assert template_for_question("final_solver_v2", mcq_cfg) == "final_solver_v2"  # no variant: unchanged
    for name in ("mirror_hypothesis_gen_multi_shot_mcq_v1", "layer1_grouping_solver_mcq_v1"):
        PROMPT_TEMPLATES[name].format(examples_block="E", main_question_text="Q")
    assert create_mirror_hypothesis_zeroshot_prompt("Q?", math_cfg) == \
        PROMPT_TEMPLATES["mirror_hypothesis_gen_zero_shot_v1"].format(target_query="Q?")
    zero = create_mirror_hypothesis_zeroshot_prompt("Q?\n\nA) 1\nB) 2", mcq_cfg)
    assert "multiple-choice" in zero and "letter of the correct option" in zero and "mathematician" not in zero
    one = create_mirror_hypothesis_oneshot_prompt("Q?", "EQ", "ES", mcq_cfg)
    assert "EQ" in one and "ES" in one and "letter of the correct option" in one
    assert create_mirror_hypothesis_oneshot_prompt("Q?", "EQ", "ES", math_cfg) == \
        PROMPT_TEMPLATES["mirror_hypothesis_gen_v1"].format(exemplar_question="EQ", exemplar_solution="ES",
                                                            target_query="Q?")


def test_benchmarks_registered():
    for name in ("gpqa", "gpqa_main", "gpqa_diamond", "mmlu_pro"):
        assert name in benchmark_data.SUPPORTED_BENCHMARKS
        assert benchmark_data.is_multiple_choice_benchmark(name)
    assert not benchmark_data.is_multiple_choice_benchmark("math500")
    assert "gpqa" not in benchmark_data.HUGGINGFACE_BENCHMARK_SPECS  # fine-tuning test benchmarks unchanged


def test_mmlu_pro_rows():
    data = {"question_id": [7, 9], "question": ["Q1 ", "Q2"], "options": [["a", "b", "c"], ["x", "y"]],
            "answer": ["C", "A"], "category": ["law", "physics"], "src": ["s1", "s2"]}
    rows = benchmark_data.load_multiple_choice_rows("mmlu_pro", lambda *a, **k: data)
    assert rows[0]["question"] == "Q1\n\nA) a\nB) b\nC) c" and rows[0]["answer"] == "C"
    assert rows[1]["n_options"] == 2 and rows[1]["category"] == "physics"
    q, gt, ids = benchmark_data.load_external_benchmark_rows("mmlu_pro", lambda *a, **k: data)
    assert gt == ["C", "A"] and ids == [7, 9]


# --- neighbours ------------------------------------------------------------------------------------------
def test_top_k_neighbours_matches_brute_force():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(1000, 16)).astype(np.float16)
    queries = rng.normal(size=(7, 16)).astype(np.float32)
    index, scores = science_corpora.top_k_neighbours(queries, matrix, k=3, block_rows=128)
    full = queries @ matrix.astype(np.float32).T
    expected = np.argsort(-full, axis=1)[:, :3]
    assert (index == expected).all()
    assert np.allclose(scores, np.take_along_axis(full, expected, axis=1), atol=1e-4)


def test_exemplar_solution_cut_keeps_answer():
    text = science_corpora.exemplar_solution("r" * 1000, "The Best Answer is C.", 200)
    assert len(text) <= 200 and text.endswith("The Best Answer is C.") and "[...]" in text
    assert science_corpora.exemplar_solution("short", "A", 200) == "short\n\nA"


# --- whole experiment on a fake GPQA + fake Nemotron ---------------------------------------------------
def _sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


@pytest.fixture
def fake_world(tmp_path, monkeypatch):
    """GPQA (3 questions), a 40-row Nemotron-like corpus and their saved vectors, served by a fake download."""
    model, dim, n = "TinyEmb", 8, 40
    rng = np.random.default_rng(1)
    files = {}
    head = "Answer the following multiple choice question."
    corpus_q = [f"Corpus question {i} about topic {i % 5}" for i in range(n)]
    lines = []
    for i in range(n):
        lines.append(json.dumps({"uuid": f"u{i}", "messages": [
            {"role": "user", "content": f"{head}\n\n{corpus_q[i]}"},
            {"role": "assistant", "reasoning_content": f"reason {i}", "content": f"Answer: {'ABCD'[i % 4]}"}]}))
    files["data/MCQ.jsonl"] = ("\n".join(lines) + "\n").encode()
    table = pd.DataFrame({"idx": range(n), "split": ["MCQ"] * n, "split_idx": range(n),
                          "uuid": [f"u{i}" for i in range(n)], "text_sha1": [_sha1(q) for q in corpus_q]})
    rows_path = tmp_path / "rows.parquet"
    table.to_parquet(rows_path)
    files["corpus/Nemotron-Science-v1_rows.parquet"] = rows_path.read_bytes()
    files["corpus/Nemotron-Science-v1_cleaning.json"] = json.dumps(
        {"removed_first_paragraphs": {head: n}, "removed_last_paragraphs": {}}).encode()
    matrix = rng.normal(size=(n, dim)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    emb_path = tmp_path / "emb.npy"
    np.save(emb_path, matrix.astype(np.float16))
    files[f"embeddings/{model}/embedding_Nemotron-Science-v1_full_chain_with_{model}.npy"] = emb_path.read_bytes()
    files[f"embeddings/{model}/Nemotron-Science-v1_full_chain_{model}_manifest.json"] = json.dumps(
        {"rows": n, "dim": dim, "status": "complete"}).encode()

    gpqa = pd.DataFrame({
        "Record ID": ["r1", "r2", "r3"], "Question": [f"GPQA question {i} about topic {i}" for i in range(3)],
        "Correct Answer": ["right1", "right2", "right3"], "Incorrect Answer 1": ["w1", "w2", "w3"],
        "Incorrect Answer 2": ["v1", "v2", "v3"], "Incorrect Answer 3": ["u1", "u2", "u3"],
        "High-level domain": ["Physics", "Chemistry", "Biology"], "Subdomain": ["a", "b", "c"]})
    for subset, keep in (("extended", [0, 1, 2]), ("main", [0, 1]), ("diamond", [1])):
        path = tmp_path / f"{subset}.csv"
        gpqa.iloc[keep].to_csv(path, index=False)
        files[benchmark_data.GPQA_SOURCE["files"][subset]] = path.read_bytes()
    gpqa_rows = benchmark_data.load_multiple_choice_rows(
        "gpqa", download_fn=lambda repo, f, **k: str(tmp_path / {v: s for s, v in
                                                                benchmark_data.GPQA_SOURCE["files"].items()}[f])
        + ".csv")
    queries = matrix[[3, 17, 29]] + 0.05 * rng.normal(size=(3, dim)).astype(np.float32)  # near rows 3, 17, 29
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    vec_path = tmp_path / "q.npy"
    np.save(vec_path, queries.astype(np.float16))
    files[f"benchmark_embeddings/{model}/gpqa_instructed.npy"] = vec_path.read_bytes()
    files[f"benchmark_embeddings/{model}/gpqa_instructed_rows.json"] = json.dumps([
        {"record_id": r["id"], "answer": r["answer"],
         "text_sha1": _sha1(science_corpora.embedded_query_text(r["question"], r["stem"], "instructed"))}
        for r in gpqa_rows]).encode()
    files[f"benchmark_embeddings/{model}/manifest.json"] = json.dumps({"model": model, "dim": dim, "benchmarks": {
        "gpqa_instructed": {"rows": 3, "file": "gpqa_instructed.npy",
                            "rows_file": "gpqa_instructed_rows.json"}}}).encode()

    def download(repo, path, repo_type=None, revision=None, local_dir=None):
        out = os.path.join(local_dir or str(tmp_path / "dl"), path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):  # like hf_hub_download: an existing file is reused (it may be memory-mapped)
            return out
        with open(out, "wb") as handle:
            handle.write(files[path])
        return out

    monkeypatch.setitem(science_corpora.SCIENCE_CORPORA["Nemotron-Science-v1"], "rows", n)
    return {"download": download, "model": model, "dir": str(tmp_path / "work"), "gpqa_rows": gpqa_rows}


class FakeModel:
    """Answers correctly whenever the prompt holds a solved example whose question mentions the same topic."""
    provider_name = "kaggle"

    def __init__(self, fail_first=0):
        self.prompts, self.fail_first = [], fail_first

    def generate_content(self, prompt, model_name, temperature=None, avalai_role=None):
        self.prompts.append(prompt)
        if self.fail_first > 0:
            self.fail_first -= 1
            return {"status": "ERROR", "text": None, "error_message": "busy"}
        return {"status": "SUCCESS", "text": "Rationale:\n...\n\nFinal Answer:\nA"}


def test_experiment_end_to_end_with_resume(fake_world, tmp_path):
    settings = {"embedding_model": fake_world["model"], "neighbours": 3, "chunk_size": 4, "repeats": 2,
                "max_attempts": 3}
    plan = osr.prepare_pair({"benchmark": "gpqa", "corpus": "Nemotron-Science-v1"}, settings, fake_world["dir"],
                            download_fn=fake_world["download"], log=lambda *_: None)
    assert [q["similar"]["row"] for q in plan["questions"]] == [3, 17, 29]
    assert plan["texts"][3]["question"] == "Corpus question 3 about topic 3"  # instruction paragraph removed
    assert set(plan["questions"][0]["random"]) == {0, 1}

    prompt, example = osr.build_prompt(plan, plan["questions"][0], "one_shot_similar", 0, {})
    assert "Corpus question 3 about topic 3" in prompt and "reason 3" in prompt and example["row"] == 3
    assert "letter of the correct option" in prompt
    zero, none = osr.build_prompt(plan, plan["questions"][0], "zero_shot", 0, {})
    assert none is None and "Corpus question" not in zero and "GPQA question 0" in zero

    results_path = str(tmp_path / "results.jsonl")
    model = FakeModel(fail_first=2)
    run = lambda tasks, config: [t() for t in tasks]  # noqa: E731
    osr.run_experiment([plan], model, "m", {}, results_path, run_parallel=run, log=lambda *_: None, max_rounds=2)
    partial = osr.load_results(results_path)
    # round 1: 4 calls, the first 2 fail; round 2 retries those 2 first, then 2 new ones
    assert len(partial) == 6 and all(r["status"] == "SUCCESS" for r in partial.values())
    with open(results_path, encoding="utf-8") as handle:
        assert sum(1 for _ in handle) == 8  # every attempt is kept in the file; the newest line wins
    results = osr.run_experiment([plan], model, "m", {}, results_path, run_parallel=run, log=lambda *_: None)
    assert len(results) == 3 * 3 * 2 and all(r["status"] == "SUCCESS" for r in results.values())
    assert sum(r["attempts"] == 2 for r in results.values()) == 2  # the two failures were retried once

    report = osr.summarize([plan], results)
    acc = report["accuracy"].set_index("arm")["accuracy"]
    expected = np.mean([row["answer"] == "A" for row in fake_world["gpqa_rows"]])
    assert acc.round(6).nunique() == 1 and acc.iloc[0] == pytest.approx(expected)
    assert set(report["paired"]["comparison"]) == {"one_shot_similar - zero_shot", "one_shot_random - zero_shot",
                                                    "one_shot_similar - one_shot_random"}
    assert report["by_similarity_level"]["questions"].sum() == 3


def test_mismatched_question_text_is_refused(fake_world, monkeypatch):
    original = benchmark_data.load_multiple_choice_rows

    def changed(*args, **kwargs):
        rows = original(*args, **kwargs)
        rows[1]["question"] += " "
        return rows

    monkeypatch.setattr(osr, "load_multiple_choice_rows", changed)
    with pytest.raises(ValueError, match="differ from the text"):
        osr.prepare_pair({"benchmark": "gpqa", "corpus": "Nemotron-Science-v1"},
                         {"embedding_model": fake_world["model"]}, fake_world["dir"],
                         download_fn=fake_world["download"], log=lambda *_: None)


def test_mcnemar_and_wilson():
    assert osr.mcnemar_p(0, 0) == 1.0
    assert osr.mcnemar_p(10, 0) == pytest.approx(2 / 2 ** 10)
    low, high = osr.wilson(50, 100)
    assert low < 0.5 < high


def test_notebook_cells_run_on_fake_data(fake_world, tmp_path):
    """Cells 5-8 of one_shot_relevance_kaggle.ipynb (look, smoke test, run, report) on the fake pair."""
    notebook = json.load(open(os.path.join(os.path.dirname(__file__), "one_shot_relevance_kaggle.ipynb"),
                              encoding="utf-8"))
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    settings = {**osr.DEFAULT_SETTINGS, "embedding_model": fake_world["model"], "neighbours": 3}
    plan = osr.prepare_pair({"benchmark": "gpqa", "corpus": "Nemotron-Science-v1"}, settings, fake_world["dir"],
                            download_fn=fake_world["download"], log=lambda *_: None)
    from src.parallel_utils import run_parallel_api_calls

    work = str(tmp_path / "nbwork")
    scope = {"os": os, "np": np, "pd": pd, "time": __import__("time"), "osr": osr, "plans": [plan],
             "api": FakeModel(), "MODEL": "m", "CONFIG": {"QUESTION_PARALLEL_API_ENABLED": False},
             "WORK": work, "RUN_NAME": "t", "RESULTS_PATH": f"{work}/t/results.jsonl", "RESULTS_REPO": "",
             "SETTINGS": settings, "UPLOAD_EVERY_MINUTES": 5, "run_parallel_api_calls": run_parallel_api_calls,
             "hub": None}
    os.makedirs(f"{work}/t", exist_ok=True)
    for cell in code[4:8]:  # cells 5, 6, 7, 8
        exec(cell, scope)
    assert len(scope["results"]) == 9
    assert os.path.exists(f"{work}/t/report.xlsx") and os.path.exists(f"{work}/t/per_question.csv")


def test_openscience_reader_streams_row_groups(tmp_path, monkeypatch):
    """OpenScienceReasoning-2 rows come from a parquet file with several row groups, read batch by batch."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n, head = 2500, "Solve the following problem."
    questions = [f"Science question {i}" for i in range(n)]
    source = tmp_path / "osr.parquet"
    pq.write_table(pa.table({"input": [f"{head}\n\n{q}" for q in questions],
                             "output": [f"<think>thinking {i}</think>\nThe answer is {'ABCD'[i % 4]}."
                                        for i in range(n)]}), source, row_group_size=900)
    table = tmp_path / "rows.parquet"
    pd.DataFrame({"idx": range(n), "text_sha1": [_sha1(q) for q in questions]}).to_parquet(table)
    files = {"train/OpenScienceReasoning-2.parquet": source.read_bytes(),
             "corpus/OpenScienceReasoning-2_rows.parquet": table.read_bytes(),
             "corpus/OpenScienceReasoning-2_cleaning.json": json.dumps(
                 {"removed_first_paragraphs": {head: n}}).encode()}

    def download(repo, path, repo_type=None, revision=None, local_dir=None):
        out = os.path.join(local_dir, path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as handle:
            handle.write(files[path])
        return out

    monkeypatch.setitem(science_corpora.SCIENCE_CORPORA["OpenScienceReasoning-2"], "rows", n)
    corpus = science_corpora.ScienceCorpus("OpenScienceReasoning-2", str(tmp_path / "w"), download_fn=download)
    wanted = [0, 899, 900, 1801, 2499, 1234]
    rows = corpus.rows(wanted)
    assert sorted(rows) == sorted(wanted)
    assert rows[1801] == {"question": "Science question 1801", "reasoning": "thinking 1801",
                          "answer": "The answer is B."}
    with pytest.raises(IndexError):
        corpus.rows([n])


def test_openscience_is_streamed_not_downloaded_and_prefetched(tmp_path, monkeypatch):
    """The 15.7 GB parquet is never downloaded: it is read remotely (only 'input'/'output', only up to the last
    wanted row of a row group), fetched rows are kept in local_dir, and the targets' neighbours are prefetched."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 3000
    questions = [f"Science question {i}" for i in range(n)]
    source = tmp_path / "osr.parquet"
    rng = np.random.default_rng(0)
    junk = ["".join(rng.choice(list("abcdefghij"), 400)) for _ in range(n)]  # a big column that must not be read
    pq.write_table(pa.table({"expected_answer": junk, "input": questions,
                             "output": [f"<think>thinking {i}</think>\nThe answer is {'ABCD'[i % 4]}."
                                        for i in range(n)]}), source, row_group_size=1000, compression="none")
    table = tmp_path / "rows.parquet"
    pd.DataFrame({"idx": range(n), "text_sha1": [_sha1(q) for q in questions]}).to_parquet(table)
    files = {"corpus/OpenScienceReasoning-2_rows.parquet": table.read_bytes(),
             "corpus/OpenScienceReasoning-2_cleaning.json": b"{}"}

    def download(repo, path, repo_type=None, revision=None, local_dir=None):
        assert path in files, f"{path} must not be downloaded"
        out = os.path.join(local_dir, path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as handle:
            handle.write(files[path])
        return out

    opened, read_bytes = [], [0]

    class Counting:
        def __init__(self, handle):
            self.handle = handle

        def read(self, *args):
            data = self.handle.read(*args)
            read_bytes[0] += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self.handle, name)

    def remote_open(path):
        opened.append(path)
        return Counting(open(source, "rb"))

    monkeypatch.setitem(science_corpora.SCIENCE_CORPORA["OpenScienceReasoning-2"], "rows", n)
    work = str(tmp_path / "w")
    corpus = science_corpora.ScienceCorpus("OpenScienceReasoning-2", work, download_fn=download,
                                           remote_open=remote_open)
    assert corpus.rows([5, 1003])[1003] == {"question": "Science question 1003", "reasoning": "thinking 1003",
                                            "answer": "The answer is D."}
    assert opened == ["datasets/nvidia/OpenScienceReasoning-2@174b02c9cdf231f220765b2a1d5ece4550921894/"
                      "train/OpenScienceReasoning-2.parquet"]
    assert read_bytes[0] < sum(map(len, junk)) // 3  # neither the junk column nor the third row group

    # prefetch: the targets' nearest rows, embedded like retrieval does
    emb = rng.normal(size=(n, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    targets = {"target A": emb[2500] + 0.01, "target B": emb[42] + 0.01}

    class Encoder:
        def encode(self, texts, **kwargs):
            return np.stack([targets[t] for t in texts])

    exemplar_data = {"science_corpus": corpus, "embeddings": emb}
    fetched = science_corpora.prefetch_science_neighbours(exemplar_data, Encoder(), list(targets),
                                                          {"SCIENCE_PREFETCH_TOP_K": 3}, log=lambda *_: None)
    assert fetched == 6
    assert {2500, 42} <= set(corpus._kept)

    # a new corpus (a restart) reads the kept rows from local_dir without opening the source again
    def no_remote(path):
        raise AssertionError("the source must not be opened again")

    again = science_corpora.ScienceCorpus("OpenScienceReasoning-2", work, download_fn=download, remote_open=no_remote)
    assert again.rows([2500, 42, 5, 1003])[2500]["question"] == "Science question 2500"
    assert science_corpora.prefetch_science_neighbours({}, Encoder(), ["target A"], {}) == 0


# --- the main pipeline (run_experiments / Layer 1) with a science corpus --------------------------------
def test_science_corpus_presets_and_filter_off():
    from src.corpus_filter import apply_exemplar_corpus, corpus_signature, embedding_preset, filter_settings

    config = {"EXEMPLAR_CORPUS": "Nemotron-Science-v1", "EXEMPLAR_EMBEDDING_MODEL": "Qwen3-Embedding-0.6B",
              "CORPUS_FILTER_ENABLED": True, "EMBEDDINGS_DIR": "emb", "DATA_DIR": "data"}
    preset = embedding_preset(config)
    assert preset["hf_name"] == "Qwen/Qwen3-Embedding-0.6B" and preset["embedding_source"]["bytes"] == 463532160
    assert filter_settings(config)["enabled"] is False
    assert corpus_signature(config) == {"corpus": "Nemotron-Science-v1", "filter": "off"}
    apply_exemplar_corpus(config)
    assert config["EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH"].endswith(
        "embedding_Nemotron-Science-v1_full_chain_with_Qwen3-Embedding-0.6B.npy")
    assert config["EXEMPLAR_CORPUS_NAME"] == "nvidia/Nemotron-Science-v1"
    assert embedding_preset({"EXEMPLAR_CORPUS": "OpenScienceReasoning-2"})["name"] == "Qwen3-Embedding-0.6B"
    with pytest.raises(ValueError, match="Qwen3-Embedding-0.6B"):
        embedding_preset({**config, "EXEMPLAR_EMBEDDING_MODEL": "Bert-MLM_arXiv-MP-class_zbMath"})
    # the math corpora are unchanged
    math = {"EXEMPLAR_CORPUS": "NuminaMath-1.5", "CORPUS_FILTER_ENABLED": True}
    assert embedding_preset(math)["name"] == "Bert-MLM_arXiv-MP-class_zbMath"
    assert filter_settings(math)["enabled"] is True


def _saved_vector_folder(tmp_path, rows, dim=8):
    """A benchmark_embeddings folder like kaggle_qwen_worker's: plain / question / instructed files, no texts."""
    folder = tmp_path / "bench_emb"
    folder.mkdir()
    rng = np.random.default_rng(3)
    benchmarks, vectors = {}, {}
    for variant in ("plain", "question", "instructed"):
        name = "gpqa" if variant == "plain" else f"gpqa_{variant}"
        array = rng.normal(size=(len(rows), dim)).astype(np.float16)
        np.save(folder / f"{name}.npy", array)
        vectors[variant] = array.astype(np.float32)
        (folder / f"{name}_rows.json").write_text(json.dumps([
            {"record_id": r["id"], "answer": r["answer"],
             "text_sha1": _sha1(science_corpora.embedded_query_text(r["question"], r["stem"], variant))}
            for r in rows]))
        benchmarks[name] = {"rows": len(rows), "file": f"{name}.npy", "rows_file": f"{name}_rows.json"}
    (folder / "manifest.json").write_text(json.dumps({
        "model": "Qwen3-Embedding-0.6B", "model_id": "Qwen/Qwen3-Embedding-0.6B",
        "model_revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "max_seq_length": 32768, "dim": dim,
        "benchmarks": benchmarks}))
    return str(folder), vectors


def test_saved_qwen3_query_vectors_are_found_by_the_plain_question(fake_world, tmp_path):
    from src.query_embeddings import SavedQueryEncoder, load_saved_vectors
    from src.utils import QueryPromptModel

    rows = fake_world["gpqa_rows"]
    folder, vectors = _saved_vector_folder(tmp_path, rows)
    config = {"EXEMPLAR_CORPUS": "Nemotron-Science-v1", "EXEMPLAR_EMBEDDING_MODEL": "Qwen3-Embedding-0.6B"}
    loaded = load_saved_vectors(folder, config)
    assert loaded["counts"] == {"gpqa": 3} and loaded["variant"] == "instructed"

    calls = []

    class Model:
        def encode(self, texts, **kwargs):
            calls.append(kwargs.get("prompt"))
            return np.ones((len(texts), 8), np.float32)

    prompt = science_corpora.embedded_query_text("", "", "instructed")
    encoder = SavedQueryEncoder(loaded["vectors"], lambda: QueryPromptModel(Model(), prompt))
    got = encoder.encode([rows[1]["question"]])
    assert np.allclose(got[0], vectors["instructed"][1])  # the instructed vector, found by the plain text
    encoder.encode(["a question without a saved vector"])
    assert calls == [prompt]  # a miss is embedded live, with the query prompt


def test_layer1_runs_gpqa_with_a_science_corpus(fake_world, tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from src import corpus_filter
    from src.query_embeddings import SavedQueryEncoder

    if "sentence_transformers" not in sys.modules:  # not needed here; Layer 1 imports it for type hints
        stub = ModuleType("sentence_transformers")
        stub.SentenceTransformer = type("SentenceTransformer", (), {})
        monkeypatch.setitem(sys.modules, "sentence_transformers", stub)
    from src.layer1_base_execution import run_layer1_base_execution

    # exemplar_data from the fake Nemotron files, through the pipeline's own builder
    monkeypatch.setitem(corpus_filter.EXEMPLAR_CORPUS_PRESETS["Nemotron-Science-v1"], "rows", 40)
    config = {"EXEMPLAR_CORPUS": "Nemotron-Science-v1", "EXEMPLAR_EMBEDDING_MODEL": "Qwen3-Embedding-0.6B",
              "CORPUS_FILTER_ENABLED": True, "EMBEDDINGS_DIR": str(tmp_path / "emb"),
              "DATA_DIR": str(tmp_path / "data")}
    corpus_filter.apply_exemplar_corpus(config)
    name = f"embeddings/{fake_world['model']}/embedding_Nemotron-Science-v1_full_chain_with_{fake_world['model']}.npy"
    staged = fake_world["download"]("x", name, local_dir=str(tmp_path / "src"))
    os.makedirs(os.path.dirname(config["EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH"]), exist_ok=True)
    os.replace(staged, config["EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH"])
    exemplar_data = science_corpora.build_science_exemplar_data(config, download_fn=fake_world["download"],
                                                                log=lambda *_: None)
    assert len(exemplar_data["questions"]) == 40
    assert exemplar_data["questions"][17] == "Corpus question 17 about topic 2"
    assert exemplar_data["solutions"][17] == "reason 17\n\nAnswer: B"
    assert exemplar_data["question_to_index"].get("Corpus question 17 about topic 2") == [17]
    assert exemplar_data["question_to_index"].get("not in the corpus") is None

    # query vectors: point each GPQA question at corpus rows 3, 17, 29
    rows = fake_world["gpqa_rows"]
    emb = np.load(config["EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH"]).astype(np.float32)
    encoder = SavedQueryEncoder({_sha1(r["question"]): emb[row] for r, row in zip(rows, (3, 17, 29))},
                                lambda: None)
    prompts = []

    class API:
        provider_name = "kaggle"

        def generate_content(self, prompt, model_name, temperature=None, avalai_role=None):
            prompts.append((avalai_role, prompt))
            if avalai_role == "evaluator":
                return {"status": "SUCCESS", "text": "Evaluation: true"}
            return {"status": "SUCCESS", "text": "Rationale: ...\n\nFinal Answer: " + rows[1]["answer"]}

    run_config = {**config, "_TARGET_BENCHMARK_FOR_QUERY": "gpqa", "TOP_N_CANDIDATES_RETRIEVAL": 1,
                  "LAYER1_ONE_SHOT_CANDIDATES_N": 1, "LAYER1_ZERO_SHOT_CANDIDATES_N": 1, "MIRROR_N_OPTIMIZATION": 1,
                  "KAGGLE_MODEL_NAME_FINAL_SOLVER": "m", "KAGGLE_MODEL_NAME_EVALUATOR": "m",
                  "DEFAULT_EVALUATOR_TEMPERATURE": 0.0, "LAYER1_CACHE_DIR": str(tmp_path / "cache"),
                  "RESULTS_DIR": str(tmp_path / "res")}
    state = run_layer1_base_execution(
        1, rows[1]["question"], rows[1]["answer"], encoder, exemplar_data["questions"],
        exemplar_data["solutions"], exemplar_data["embeddings"], exemplar_data, API(), API(), run_config,
        experiment_name="t", force_reexecution=True)
    text = json.dumps(state, default=str)
    assert "Corpus question 17 about topic 2" in text  # the retrieved row
    solver = [p for role, p in prompts if role == "final_solver"]
    one_shot = [p for p in solver if "Corpus question 17 about topic 2" in p and rows[1]["stem"] in p]
    assert one_shot and "letter of the correct option" in one_shot[0]          # MCQ one-shot template
    assert any("multiple-choice question step-by-step" in p for p in solver)     # MCQ zero-shot template
    judged = [p for role, p in prompts if role == "evaluator"]
    assert not any(rows[1]["stem"] in p for p in judged)  # the GPQA answers are judged by rules, not an LLM


# --- fixes from the independent review ---------------------------------------------------------------
@pytest.mark.parametrize("text,letter", [
    ("The correct answer is C.", "C"),
    ("The correct option is **C**", "C"),
    ("Final Answer: The correct answer is **C**.", "C"),
    ("the answer is (B)? hmm\nFinal Answer:\nThe correct choice is C", "C"),
    ("the answer is (A) maybe\nFinal Answer: Option C", "C"),
    ("Final Answer: C\n\nNote: the answer is not (A).", "C"),
    ("Final Answer: D (since option B fails)", "D"),
    ("Final Answer: D - 4.2 eV", "D"),
    ("Final Answer: D — 4.2 eV", "D"),
    ("Final Answer: $B$", "B"),
    ("Final Answer: \\(B\\)", "B"),
    ("Final Answer: “C”", "C"),
    ("Final Answer = C", "C"),
    ("Final Answer: b", "B"),
    ("Final Answer: **(B)**", "B"),
    ("Final Answer:\n\nB) Mitochondria", "B"),
    ("Final Answer: B and D", None),
    ("Final Answer: (C) or (D)", None),
])
def test_extract_choice_letter_review_cases(text, letter):
    assert extract_choice_letter(text, 4) == letter


def test_extract_choice_letter_from_option_text():
    options = ["Nucleus", "Mitochondria", "Ribosome", "Golgi apparatus"]
    assert extract_choice_letter("Final Answer: Mitochondria", options=options) == "B"
    assert extract_choice_letter("Final Answer: Mitochondria", n_options=4) is None


def test_no_letter_falls_back_to_the_llm_judge_in_the_pipeline():
    calls = []

    class Judge:
        provider_name = "kaggle"

        def generate_content(self, prompt, *a, **k):
            calls.append(prompt)
            return {"status": "SUCCESS", "text": "Extracted Model Final Answer: B\nEvaluation: true"}

    config = {"_TARGET_BENCHMARK_FOR_QUERY": "gpqa", "KAGGLE_MODEL_NAME_EVALUATOR": "m",
              "DEFAULT_EVALUATOR_TEMPERATURE": 0.0}
    result = evaluate_single_answer_with_llm("Final Answer: Mitochondria", "B", Judge(), config)
    assert result["is_correct"] is True and result["judge_method"] == "llm_after_no_letter" and len(calls) == 1
    off = evaluate_single_answer_with_llm("Final Answer: Mitochondria", "B", Judge(),
                                          {**config, "MULTIPLE_CHOICE_LLM_FALLBACK": False})
    assert off["is_correct"] is False and len(calls) == 1


def test_top_k_neighbours_chunks_queries():
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(700, 8)).astype(np.float16)
    queries = rng.normal(size=(9, 8)).astype(np.float32)
    a = science_corpora.top_k_neighbours(queries, matrix, k=2, block_rows=100, query_chunk=4)
    b = science_corpora.top_k_neighbours(queries, matrix, k=2, block_rows=1000, query_chunk=100)
    assert (a[0] == b[0]).all() and np.allclose(a[1], b[1])


def test_failed_answers_are_retried_by_a_new_run_and_settings_are_guarded(fake_world, tmp_path):
    settings = {"embedding_model": fake_world["model"], "neighbours": 3, "chunk_size": 9, "max_attempts": 2}
    plan = osr.prepare_pair({"benchmark": "gpqa", "corpus": "Nemotron-Science-v1"}, settings, fake_world["dir"],
                            download_fn=fake_world["download"], log=lambda *_: None)
    path = str(tmp_path / "r.jsonl")
    run = lambda tasks, config: [t() for t in tasks]  # noqa: E731

    class Down:
        provider_name = "kaggle"

        def generate_content(self, *a, **k):
            return {"status": "ERROR", "text": None, "error_message": "proxy down"}

    first = osr.run_experiment([plan], Down(), "m", {}, path, run_parallel=run, log=lambda *_: None)
    assert all(r["status"] == "API_FAILURE" for r in first.values()) and len(first) == 9
    assert len(osr.pending_tasks([plan], first)) == 9  # still to do: a new run retries them
    second = osr.run_experiment([plan], FakeModel(), "m", {}, path, run_parallel=run, log=lambda *_: None)
    assert all(r["status"] == "SUCCESS" for r in second.values())
    with pytest.raises(ValueError, match="other settings"):
        osr.run_experiment([plan], FakeModel(), "another-model", {}, path, run_parallel=run, log=lambda *_: None)
    other = {**plan, "settings": {**plan["settings"], "exemplar_max_chars": 100}}
    with pytest.raises(ValueError, match="other settings"):
        osr.run_experiment([other], FakeModel(), "m", {}, path, run_parallel=run, log=lambda *_: None)


def test_torn_last_line_does_not_swallow_the_next_record(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"key": "a", "status": "SUCCESS"}\n{"key": "b", "sta')
    osr._append(str(path), [{"key": "c", "status": "SUCCESS"}])
    assert set(osr.load_results(str(path))) == {"a", "c"}


def test_copies_are_found_with_options_and_report_handles_no_answers(fake_world):
    plan = osr.prepare_pair({"benchmark": "gpqa", "corpus": "Nemotron-Science-v1"},
                            {"embedding_model": fake_world["model"], "neighbours": 3}, fake_world["dir"],
                            download_fn=fake_world["download"], log=lambda *_: None)
    used = {q["similar"]["row"] for q in plan["questions"]} | {q["random"][0]["row"] for q in plan["questions"]}
    assert all(("reasoning" in t) == (row in used) for row, t in plan["texts"].items())
    empty = osr.summarize([plan], {})
    assert empty["accuracy"].empty and empty["missing"]["missing"].sum() == 9
    assert empty["copies"] == {plan["name"]: sum(q["neighbours"][0]["copy"] for q in plan["questions"])}

    # a verbatim corpus copy that carries its own ten options: missed with the stem alone, found with options
    from src.duplicate_guard import text_similarity
    stem = "Which enzyme unwinds the DNA double helix during replication in eukaryotic cells?"
    options = ["Helicase", "Primase", "Ligase", "Topoisomerase", "Polymerase delta", "Telomerase",
               "Nuclease", "Gyrase", "Exonuclease", "Transcriptase"]
    copy = with_options(stem, options)
    assert text_similarity(stem, copy) < 0.55 <= max(text_similarity(stem, copy), text_similarity(copy, copy))


def test_combined_corpus_pool(fake_world):
    """Two corpora searched as one pool: rows numbered across both, each example names its corpus."""
    plan = osr.prepare_pair({"benchmark": "gpqa", "corpus": "Nemotron-Science-v1+Nemotron-Science-v1"},
                            {"embedding_model": fake_world["model"], "neighbours": 4}, fake_world["dir"],
                            download_fn=fake_world["download"], log=lambda *_: None)
    for q, near in zip(plan["questions"], (3, 17, 29)):
        rows = sorted(n["row"] for n in q["neighbours"][:2])
        assert rows == [near, near + 40]  # the same row in both copies ties for the top
        assert all(n["corpus"] == "Nemotron-Science-v1" for n in q["neighbours"])
        assert 0 <= q["random"][0]["row"] < 80 and q["random"][0]["corpus"] == "Nemotron-Science-v1"
    assert plan["texts"][43]["question"] == plan["texts"][3]["question"] == "Corpus question 3 about topic 3"
    prompt, example = osr.build_prompt(plan, plan["questions"][0], "one_shot_similar", 0, {})
    assert "Corpus question 3 about topic 3" in prompt and example["corpus"] == "Nemotron-Science-v1"
