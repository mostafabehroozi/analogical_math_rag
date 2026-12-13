"""Training benchmarks, BENCHMARK_SAMPLE, the target selection file and the duplicate guard."""

import json
import os
import pickle
import sys
import tempfile
import unittest
from types import ModuleType
from unittest.mock import patch

import numpy as np


def _import_without_sentence_transformers(name):
    stubbed = "sentence_transformers" not in sys.modules
    if stubbed:
        module = ModuleType("sentence_transformers")
        module.SentenceTransformer = type("SentenceTransformer", (), {})
        sys.modules["sentence_transformers"] = module
    try:
        return __import__(name, fromlist=["_"])
    finally:
        if stubbed:
            del sys.modules["sentence_transformers"]


pipeline_steps = _import_without_sentence_transformers("src.pipeline_steps")

from src import corpus_filter as cf  # noqa: E402
from src import duplicate_guard as dg  # noqa: E402
from src.benchmark_data import (  # noqa: E402
    EXACT_FINAL_ANSWER_BENCHMARKS, HUGGINGFACE_BENCHMARK_SPECS, benchmark_sample_size, load_external_benchmark_rows,
    load_target_benchmarks, save_target_selection, select_positions,
)
from src.finetuning_evaluation import external_evaluation_benchmarks  # noqa: E402

TARGET = "A train travels 120 miles in 3 hours. What is its average speed in miles per hour?"
CORPUS = [
    TARGET,                                                                     # 0 exact copy (self-match)
    "A train travels 300 miles in 5 hours. What is its average speed in miles per hour?",  # 1 numbers changed
    "Problem 4. A train travels 120 miles in 3 hours; what is its average speed, in miles per hour? (5 points)",
    "Find the remainder when 2^100 is divided by 7.",                           # 3
    "A car uses 3 gallons of gas to drive 90 miles. How many miles per gallon does it get?",  # 4
    "Compute the area of a circle of radius 4.",                                # 5
    "How many positive divisors does 360 have?",                                # 6
    "A cyclist rides for two hours at a constant speed and covers 30 km. Find the speed.",  # 7
]
ON = {"EXEMPLAR_CORPUS": "NuminaMath-1.5", "CORPUS_FILTER_ENABLED": True}


def corpus_data(config=None):
    dataset = {"problem": CORPUS, "solution": [f"s{i}" for i in range(len(CORPUS))],
               "source": ["olympiads"] * len(CORPUS), "synthetic": [False] * len(CORPUS),
               "problem_is_valid": ["Yes"] * len(CORPUS)}
    return cf.build_exemplar_data(dataset, np.eye(len(CORPUS), dtype=np.float32), {**ON, **(config or {})})


class FakeDataset(dict):
    @property
    def column_names(self):
        return list(self)


def fake_load_dataset(*args, split=None, revision=None):
    path = args[0]
    if path == "openai/gsm8k":
        n = 40 if split == "train" else 5
        return FakeDataset(question=[f"{split} question {i} " for i in range(n)],
                           answer=[f"work {i}\n#### {i}" for i in range(n)])
    if path == "DigitalLearningGmbH/MATH-lighteval":
        return FakeDataset(problem=[f"math problem {i}" for i in range(50)],
                           solution=[f"so \\boxed{{{i}}}" for i in range(50)])
    if path == "AI-MO/aimo-validation-aime":
        urls, problems = [], []
        for year in (2022, 2023, 2024):
            for exam in ("II", "I"):
                for number in sorted(range(1, 16), key=str):  # the dataset's lexicographic order
                    urls.append(f"https://aops/wiki/index.php/{year}_AIME_{exam}_Problems/Problem_{number}")
                    problems.append(f"AIME {year} {exam} #{number}")
        return FakeDataset(problem=problems, url=urls, answer=[str(i) for i in range(len(urls))])
    if path == "math-ai/minervamath":
        assert split == "test" and revision == HUGGINGFACE_BENCHMARK_SPECS["minerva_math"]["revision"]
        return FakeDataset(question=[f"Minerva problem {i}" for i in range(272)],
                           answer=["4.5e33", "\\frac{\\pi}{2}"] + [str(i) for i in range(2, 272)])
    if path == "Hothan/OlympiadBench":
        assert args[1:] == ("OE_TO_maths_en_COMP",) and split == "train"
        n = 674
        final = [[f"${i}$"] for i in range(n)]
        final[1], final[2], final[3] = ["$69$,$84$"], ["$\\frac{41}{12}$"], ["4.2"]
        unit, error = ["None"] * n, [None] * n
        unit[2], unit[3], error[3] = "km", "%", "1e-1"
        return FakeDataset(id=[1606 + i for i in range(n)], question=[f"Olympiad problem {i}" for i in range(n)],
                           final_answer=final, unit=unit, error=error)
    raise AssertionError(path)


class TextTest(unittest.TestCase):
    def test_copies_score_high_and_other_problems_low(self):
        self.assertGreaterEqual(dg.text_similarity(TARGET, CORPUS[2]), dg.DEFAULT_TEXT_THRESHOLD)  # reworded copy
        self.assertGreaterEqual(dg.text_similarity(TARGET, CORPUS[1]), 0.9)  # other numbers
        for other in CORPUS[3:]:
            self.assertLess(dg.text_similarity(TARGET, other), 0.4, other)

    def test_latex_spacing_and_numbers_are_ignored(self):
        a = r"Let $x$ be real with $x^2 + 3x = 10$. Find the sum of all possible values of $x$."
        b = r"Let \( x \) be real with \( x^{2}+5x=14 \). Find the sum of all possible values of x."
        self.assertGreaterEqual(dg.text_similarity(a, b), dg.DEFAULT_TEXT_THRESHOLD)

    def test_reworded_aime_copy_from_the_calibration_is_caught(self):
        # AIME 2024 I #1 and its reworded aops_forum row (TF-IDF 0.75; the text key misses it).
        target = ("Every morning Aya goes for a $9$-kilometer-long walk and stops at a coffee shop afterwards. "
                  "When she walks at a constant speed of $s$ kilometers per hour, the walk takes her 4 hours, "
                  "including $t$ minutes spent in the coffee shop.")
        row = ("Every morning, Aya does a $9$ kilometer walk, and then finishes at the coffee shop. One day, she "
               "walks at $s$ kilometers per hour, and the walk takes $4$ hours, including $t$ minutes at the "
               "coffee shop.")
        self.assertGreaterEqual(dg.text_similarity(target, row), dg.DEFAULT_TEXT_THRESHOLD)

    def test_settings_are_validated(self):
        for bad in ({"DUPLICATE_GUARD_ENABLED": "yes"}, {"DUPLICATE_GUARD_TEXT_THRESHOLD": 0},
                    {"DUPLICATE_GUARD_KEEP_FRACTION": 1.0}, {"DUPLICATE_GUARD_BENCHMARKS": "aime23"},
                    {"DUPLICATE_GUARD_COSINE_THRESHOLDS": {"math": 2}},
                    {"DUPLICATE_GUARD_COSINE_THRESHOLDS": "max"}):
            with self.assertRaises(ValueError, msg=bad):
                dg.guard_settings(bad)
        self.assertEqual(dg.guard_settings({})["benchmarks"], list(dg.TRAINING_BENCHMARKS))

    def test_cosine_rule_is_off_unless_asked_for(self):
        config = {"EXEMPLAR_CORPUS": "NuminaMath-1.5"}
        self.assertIsNone(dg.cosine_threshold_for("math_train", config))
        measured = {**config, "DUPLICATE_GUARD_COSINE_THRESHOLDS": "test_set_max"}
        self.assertEqual(dg.cosine_threshold_for("math_train", measured), 0.9936)
        self.assertEqual(dg.cosine_threshold_for("aime23", {**measured, "EXEMPLAR_EMBEDDING_MODEL": "MathLeap-Qwen-8B"}),
                         0.8513)
        self.assertIsNone(dg.cosine_threshold_for("math_train", {**measured, "EXEMPLAR_CORPUS": "NuminaMath-CoT"}))
        explicit = {**config, "DUPLICATE_GUARD_COSINE_THRESHOLDS": {"math": 0.99, "aime24": None}}
        self.assertEqual(dg.cosine_threshold_for("math_train", explicit), 0.99)
        self.assertIsNone(dg.cosine_threshold_for("aime24", explicit))
        self.assertIsNone(dg.cosine_threshold_for("gsm8k_train", explicit))


class RetrievalTest(unittest.TestCase):
    def tearDown(self):
        # retrieve() caches corpus norms by id() of the matrix; a freed test matrix's id can be reused.
        pipeline_steps._NORMS_CACHE.clear()

    def retrieve(self, data, top_k=3, vector=None):
        vector = np.linspace(1.0, 0.3, len(CORPUS)) if vector is None else vector
        with patch.object(pipeline_steps, "_generate_embeddings", return_value=np.asarray([vector], np.float32)):
            return pipeline_steps.retrieve(TARGET, None, data["questions"], data["embeddings"], top_k,
                                           question_to_index_map=data["question_to_index"])

    def guarded(self, mode, cosine=None):
        data = corpus_data()
        guard = dg.DuplicateGuard(modes={TARGET: mode}, benchmarks={TARGET: "gsm8k_train"},
                                  cosine_thresholds={"gsm8k_train": cosine})
        dg.attach_duplicate_guard(data, guard)
        return data

    def test_without_a_guard_only_the_text_key_copies_are_blocked(self):
        data = corpus_data()  # 0 and 1 share the target's key; the reworded copy 2 gets through
        self.assertEqual(self.retrieve(data)["retrieved_indices"], [2, 3, 4])

    def test_block_mode_also_drops_reworded_copies(self):
        result = self.retrieve(self.guarded("block"))
        self.assertEqual(result["retrieved_indices"], [3, 4, 5])
        self.assertEqual([b["row"] for b in result["duplicate_guard"]["blocked"]], [2])
        self.assertEqual(result["duplicate_guard"]["retrieved_copies"], [None, None, None])
        self.assertTrue(any(t.get("sub_step") == "duplicate_guard" for t in result["trace"]))

    def test_block_mode_walks_down_until_top_k_clean_rows(self):
        result = self.retrieve(self.guarded("block"), top_k=5)
        self.assertEqual(result["retrieved_indices"], [3, 4, 5, 6, 7])

    def test_cosine_threshold_blocks_rows_the_text_test_misses(self):
        vector = np.asarray([0.1, 0.1, 0.1, 1.0, 0.2, 0.15, 0.1, 0.1])  # row 3 has cosine ~0.94
        result = self.retrieve(self.guarded("block", cosine=0.9), vector=vector)
        self.assertNotIn(3, result["retrieved_indices"])
        self.assertEqual(result["duplicate_guard"]["blocked"][0]["reason"], "cosine")

    def test_keep_mode_lifts_every_per_target_block(self):
        result = self.retrieve(self.guarded("keep"))
        # The exact and reworded copies come back; row 1 (same text key as row 0) stays hidden as a duplicate.
        self.assertEqual(result["retrieved_indices"], [0, 2, 3])
        self.assertEqual(result["duplicate_guard"]["mode"], "keep")
        self.assertEqual([bool(c) for c in result["duplicate_guard"]["retrieved_copies"]], [True, True, False])

    def test_numina_hard_targets_can_be_guarded(self):
        # A numina_hard target is a corpus row; its exact row is hidden by the filter, and with numina_hard in
        # DUPLICATE_GUARD_BENCHMARKS its reworded copy (row 2) is blocked too.
        data = corpus_data()
        config = {"TARGET_BENCHMARKS": ["numina_hard"], "HARD_QUESTIONS_INDICES_PATH": "x.json",
                  "EXEMPLAR_CORPUS": "NuminaMath-1.5", "CORPUS_FILTER_ENABLED": True,
                  "DUPLICATE_GUARD_BENCHMARKS": ["numina_hard"], "DUPLICATE_GUARD_KEEP_FRACTION": 0.0}
        load_target_benchmarks(config, data, load_json_fn=lambda p: [0], load_dataset_fn=fake_load_dataset)
        self.assertEqual(data["question_to_index"].duplicate_guard.mode_for(TARGET), "block")
        self.assertEqual(self.retrieve(data)["retrieved_indices"], [3, 4, 5])

    def test_hidden_rows_stay_hidden_in_keep_mode(self):
        data = corpus_data()
        data["corpus_filter"].reasons[2] = cf.SYNTHETIC
        dg.attach_duplicate_guard(data, dg.DuplicateGuard({TARGET: "keep"}, {TARGET: "aime23"}, {"aime23": None}))
        self.assertNotIn(2, self.retrieve(data)["retrieved_indices"])

    def test_guard_survives_pickling_and_filter_reattachment(self):
        data = self.guarded("block")
        clone = pickle.loads(pickle.dumps(data["question_to_index"]))
        self.assertEqual(clone.duplicate_guard.modes, {TARGET: "block"})
        data["question_to_index"] = dict(data["question_to_index"])  # an older asset cell's plain dict
        data["question_to_index"] = cf.ExemplarIndex(clone, corpus_filter=None)
        cf.attach_corpus_filter(data, ON)
        self.assertIs(data["question_to_index"].corpus_filter, data["corpus_filter"])
        self.assertEqual(data["question_to_index"].duplicate_guard.modes, {TARGET: "block"})


class BenchmarkTest(unittest.TestCase):
    def test_training_sets_are_not_external_test_benchmarks(self):
        self.assertNotIn("gsm8k_train", HUGGINGFACE_BENCHMARK_SPECS)
        self.assertEqual(external_evaluation_benchmarks(),
                         ["math500", "gsm8k", "aime25", "aime26", "minerva_math", "olympiadbench"])
        self.assertTrue({"aime22", "aime23", "aime24", "minerva_math", "olympiadbench"}
                        <= EXACT_FINAL_ANSWER_BENCHMARKS)

    def test_aime_years_come_in_exam_order(self):
        questions, answers, ids = load_external_benchmark_rows("aime23", fake_load_dataset)
        self.assertEqual(len(questions), 30)
        self.assertEqual(ids[:3], ["2023_AIME_I/1", "2023_AIME_I/2", "2023_AIME_I/3"])
        self.assertEqual(ids[15], "2023_AIME_II/1")
        self.assertEqual(questions[0], "AIME 2023 I #1")

    def test_minerva_math_answers_are_exact(self):
        questions, answers, ids = load_external_benchmark_rows("minerva_math", fake_load_dataset)
        self.assertEqual((len(questions), ids[:2], ids[-1]), (272, [0, 1], 271))
        self.assertEqual(answers[:2], ["4.5e33", "\\frac{\\pi}{2}"])
        self.assertEqual(dg.BENCHMARK_FAMILY["minerva_math"], "minerva")

    def test_olympiadbench_text_only_answers_units_and_tolerance(self):
        questions, answers, ids = load_external_benchmark_rows("olympiadbench", fake_load_dataset)
        self.assertEqual((len(questions), ids[:2]), (674, ["1606", "1607"]))
        self.assertEqual(answers[:4], ["0", "69,84", "\\frac{41}{12} (unit: km)",
                                       "4.2 (unit: %) (answers within 1e-1 of this value are correct)"])
        self.assertEqual(HUGGINGFACE_BENCHMARK_SPECS["olympiadbench"]["name"], "OE_TO_maths_en_COMP")  # text-only

    def test_new_test_sets_load_as_targets(self):
        config = {"TARGET_BENCHMARKS": ["minerva_math", "olympiadbench"],
                  "BENCHMARK_SAMPLE": {"olympiadbench": 0.1}, "DUPLICATE_GUARD_ENABLED": False}
        questions, answers, names = load_target_benchmarks(config, {}, load_json_fn=lambda p: None,
                                                           load_dataset_fn=fake_load_dataset)
        self.assertEqual((names.count("minerva_math"), names.count("olympiadbench")), (272, 67))

    def test_sample_sizes(self):
        self.assertEqual(benchmark_sample_size(None, 200), 200)
        self.assertEqual(benchmark_sample_size("all", 200), 200)
        self.assertEqual(benchmark_sample_size(0.15, 200), 30)
        self.assertEqual(benchmark_sample_size("15%", 200), 30)
        self.assertEqual(benchmark_sample_size(50, 200), 50)
        self.assertEqual(benchmark_sample_size(500, 200), 200)
        self.assertEqual(benchmark_sample_size(0.001, 200), 1)
        for bad in (0, -1, 1.5, 0.0, "half", True):
            with self.assertRaises(ValueError, msg=bad):
                benchmark_sample_size(bad, 200)
        self.assertEqual(select_positions("x", 100, 10, 1), select_positions("x", 100, 10, 1))
        self.assertNotEqual(select_positions("x", 100, 10, 1), select_positions("x", 100, 10, 2))

    def test_sampling_selection_file_and_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "target_selection.json")
            config = {"TARGET_BENCHMARKS": ["aime23", "gsm8k_train", "math_train"],
                      "BENCHMARK_SAMPLE": {"gsm8k_train": 0.25, "math_train": 10},
                      "DUPLICATE_GUARD_KEEP_FRACTION": 0.1, "TARGET_SELECTION_PATH": path}
            data = corpus_data()
            questions, answers, names = load_target_benchmarks(config, data, load_json_fn=lambda p: None,
                                                               load_dataset_fn=fake_load_dataset)
            self.assertEqual(names.count("aime23"), 30)
            self.assertEqual(names.count("gsm8k_train"), 10)
            self.assertEqual(names.count("math_train"), 10)
            saved = json.load(open(path, encoding="utf-8"))["current"]
            gsm = saved["benchmarks"]["gsm8k_train"]
            self.assertEqual((gsm["total"], gsm["selected"]), (40, 10))
            self.assertEqual([f"train question {i}" for i in gsm["ids"]],
                             [q.strip() for q, n in zip(questions, names) if n == "gsm8k_train"])
            self.assertEqual(len(gsm["duplicates_allowed_ids"]), 1)
            self.assertEqual(len(saved["benchmarks"]["aime23"]["duplicates_allowed_ids"]), 3)
            guard = data["question_to_index"].duplicate_guard
            self.assertEqual(sum(mode == "keep" for mode in guard.modes.values()), 5)
            allowed = set(saved["benchmarks"]["aime23"]["duplicates_allowed_ids"])
            aime_ids = saved["benchmarks"]["aime23"]["ids"]
            aime_questions = [q for q, n in zip(questions, names) if n == "aime23"]
            for question_id, question in zip(aime_ids, aime_questions):
                self.assertEqual(guard.mode_for(question), "keep" if question_id in allowed else "block")
            # Same settings, same questions; a rerun keeps the file without history.
            again = load_target_benchmarks(config, corpus_data(), load_json_fn=lambda p: None,
                                           load_dataset_fn=fake_load_dataset)
            self.assertEqual(again[0], questions)
            self.assertEqual(json.load(open(path, encoding="utf-8"))["history"], [])
            # Other settings: the old selection moves to history.
            load_target_benchmarks({**config, "BENCHMARK_SAMPLE": {}}, {}, load_json_fn=lambda p: None,
                                   load_dataset_fn=fake_load_dataset)
            self.assertEqual(len(json.load(open(path, encoding="utf-8"))["history"]), 1)

    def test_per_benchmark_keep_fraction(self):
        # Training sets keep copies for 10% of their questions; aime23 (a test set here) is guarded but not
        # named, so it keeps none.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "target_selection.json")
            config = {"TARGET_BENCHMARKS": ["aime23", "gsm8k_train", "math_train"],
                      "BENCHMARK_SAMPLE": {"gsm8k_train": 0.25, "math_train": 10},
                      "DUPLICATE_GUARD_BENCHMARKS": ["aime23", "gsm8k_train", "math_train"],
                      "DUPLICATE_GUARD_KEEP_FRACTION": {"GSM8K_train": 0.1, "math_train": 0.1},
                      "TARGET_SELECTION_PATH": path}
            data = corpus_data()
            questions, _, names = load_target_benchmarks(config, data, load_json_fn=lambda p: None,
                                                         load_dataset_fn=fake_load_dataset)
            saved = json.load(open(path, encoding="utf-8"))["current"]["benchmarks"]
            self.assertEqual(saved["aime23"]["duplicates_allowed_ids"], [])
            self.assertEqual(saved["aime23"]["duplicate_guard_keep_fraction"], 0.0)
            self.assertEqual(len(saved["gsm8k_train"]["duplicates_allowed_ids"]), 1)
            self.assertEqual(saved["math_train"]["duplicate_guard_keep_fraction"], 0.1)
            guard = data["question_to_index"].duplicate_guard
            for question, name in zip(questions, names):
                if name == "aime23":
                    self.assertEqual(guard.mode_for(question), "block")
            self.assertEqual(sum(mode == "keep" for mode in guard.modes.values()), 2)
        settings = dg.guard_settings({"DUPLICATE_GUARD_KEEP_FRACTION": {"Math_Train": 0.03}})
        self.assertEqual(dg.keep_fraction_for("math_train", settings), 0.03)
        self.assertEqual(dg.keep_fraction_for("olympiadbench", settings), 0.0)
        self.assertEqual(dg.keep_fraction_for("aime25", dg.guard_settings({})), dg.DEFAULT_KEEP_FRACTION)
        for bad in ({"math_train": 1.0}, {"math_train": True}, {"math_train": "3%"}):
            with self.assertRaises(ValueError, msg=bad):
                dg.guard_settings({"DUPLICATE_GUARD_KEEP_FRACTION": bad})

    def test_changed_questions_under_the_same_settings_stop_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "sel.json")
            entry = {"source": "s", "revision": "r", "total": 3, "sample": "all", "max_questions": None,
                     "question_sha1": ["a", "b"], "ids": [0, 1]}
            save_target_selection(path, {"seed": 1, "benchmarks": {"x": entry}})
            with self.assertRaises(RuntimeError):
                save_target_selection(path, {"seed": 1, "benchmarks": {"x": {**entry, "question_sha1": ["a", "c"]}}})

    def test_test_benchmarks_are_not_guarded_and_no_corpus_means_no_guard(self):
        data = corpus_data()
        config = {"TARGET_BENCHMARKS": ["gsm8k"]}
        load_target_benchmarks(config, data, load_json_fn=lambda p: None, load_dataset_fn=fake_load_dataset)
        self.assertIsNone(data["question_to_index"].duplicate_guard)
        load_target_benchmarks({"TARGET_BENCHMARKS": ["gsm8k_train"], "DUPLICATE_GUARD_ENABLED": False}, data,
                               load_json_fn=lambda p: None, load_dataset_fn=fake_load_dataset)
        self.assertIsNone(data["question_to_index"].duplicate_guard)
        load_target_benchmarks({"TARGET_BENCHMARKS": ["gsm8k_train"]}, {}, load_json_fn=lambda p: None,
                               load_dataset_fn=fake_load_dataset)  # zero-shot: nothing to attach to

    def test_scalar_cap_applies_after_sampling(self):
        questions, _, _ = load_target_benchmarks(
            {"TARGET_BENCHMARK": "gsm8k_train", "BENCHMARK_SAMPLE": {"gsm8k_train": 20}, "BENCHMARK_MAX_QUESTIONS": 5},
            {}, load_json_fn=lambda p: None, load_dataset_fn=fake_load_dataset)
        self.assertEqual(len(questions), 5)

    def test_row_id_list_selects_exactly_those_rows_in_order(self):
        from src import benchmark_data
        with tempfile.TemporaryDirectory() as folder:
            ids_path = os.path.join(folder, "layer1_m_gsm8k_train.json")
            with open(ids_path, "w") as handle:
                json.dump([7, 3, 25, 0], handle)
            path = os.path.join(folder, "target_selection.json")
            config = {"TARGET_BENCHMARKS": ["gsm8k_train", "math_train"],
                      "BENCHMARK_SAMPLE": {"gsm8k_train": ids_path, "math_train": [1, 2]},
                      "TARGET_SELECTION_PATH": path}
            questions, _, names = load_target_benchmarks(config, corpus_data(), load_json_fn=lambda p: None,
                                                         load_dataset_fn=fake_load_dataset)
            self.assertEqual([q.strip() for q, n in zip(questions, names) if n == "gsm8k_train"],
                             [f"train question {i}" for i in (7, 3, 25, 0)])
            self.assertEqual(names.count("math_train"), 2)
            saved = json.load(open(path, encoding="utf-8"))["current"]["benchmarks"]
            self.assertEqual(saved["gsm8k_train"]["ids"], [7, 3, 25, 0])
            self.assertEqual(saved["gsm8k_train"]["sample"]["ids_from"], ids_path)
            self.assertEqual(saved["gsm8k_train"]["sample"]["count"], 4)
            self.assertEqual(saved["math_train"]["sample"]["ids_from"], "list")
            # The same file name with other ids is other settings: the old selection goes to history.
            benchmark_data._ID_LIST_CACHE.clear()
            with open(ids_path, "w") as handle:
                json.dump([8, 9], handle)
            load_target_benchmarks(config, corpus_data(), load_json_fn=lambda p: None, load_dataset_fn=fake_load_dataset)
            self.assertEqual(len(json.load(open(path, encoding="utf-8"))["history"]), 1)
        benchmark_data._ID_LIST_CACHE.clear()

    def test_bad_row_id_lists_are_refused(self):
        def load(sample, name="gsm8k_train"):
            return load_target_benchmarks({"TARGET_BENCHMARKS": [name], "BENCHMARK_SAMPLE": {name: sample},
                                           "HARD_QUESTIONS_INDICES_PATH": "x.json"},
                                          {}, load_json_fn=lambda p: [0, 1], load_dataset_fn=fake_load_dataset)
        for bad in ([], [1, 1], [True], [-1], [400], [1.0]):
            with self.assertRaises(ValueError, msg=bad):
                load(bad)
        with self.assertRaises(FileNotFoundError):
            load("missing_file.json")
        with self.assertRaises(ValueError):
            load("https://example.com/ids.json")
        with self.assertRaises(ValueError):
            load([0, 1], name="numina_hard")
        self.assertEqual(benchmark_sample_size([4, 5, 6], 10), 3)
        self.assertEqual(select_positions("x", 10, [9, 2], 1), [9, 2])

    def test_unknown_sample_name_is_refused(self):
        with self.assertRaises(ValueError):
            load_target_benchmarks({"TARGET_BENCHMARK": "gsm8k_train", "BENCHMARK_SAMPLE": {"gsm8k_tran": 0.5}},
                                   {}, load_json_fn=lambda p: None, load_dataset_fn=fake_load_dataset)


if __name__ == "__main__":
    unittest.main()
