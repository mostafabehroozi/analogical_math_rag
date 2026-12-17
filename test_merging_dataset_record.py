"""The merging builder's per-question record: base CCS, two-shot (R1 + R2) CCS, Q|R1 and Q|R2."""

import sys
import threading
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


builder = _import_without_sentence_transformers("src.merging_dataset_builder")

TARGET = "What is 3 + 4?"
QUESTIONS = [f"Exemplar question {i}?" for i in range(4)]
SOLUTIONS = [f"Exemplar solution {i}. Final Answer: {i}" for i in range(4)]
EXEMPLARS = {"questions": QUESTIONS, "solutions": SOLUTIONS, "embeddings": np.zeros((4, 2), np.float32)}
RETRIEVAL = {"status": "SUCCESS", "retrieved_indices": [3, 1], "retrieved_similarity_scores": [0.9, 0.8]}


class Solver:
    """Answers "7" (correct) unless the prompt's kind is in ``wrong``; counts calls per kind."""

    def __init__(self, wrong=(), fail=()):
        self.wrong, self.fail, self.calls, self.lock = set(wrong), set(fail), [], threading.Lock()

    @staticmethod
    def kind(prompt):
        has1, has3 = QUESTIONS[1] in prompt, QUESTIONS[3] in prompt
        return {(True, True): "two_shot", (False, True): "q_r1", (True, False): "q_r2"}.get((has1, has3), "base")

    def generate_content(self, prompt, model_name, temperature=None, **kwargs):
        kind = self.kind(prompt)
        with self.lock:
            self.calls.append((kind, temperature))
            number = len(self.calls)
        if kind in self.fail:
            return {"status": "FAILURE", "text": None}
        answer = "5" if kind in self.wrong else "7"
        return {"status": "SUCCESS", "text": f"[{kind} {number}] Final Answer: {answer}"}


def judge(model_answer, ground_truth, api_manager, config, target_index=None):
    return {"status": "SUCCESS", "is_correct": model_answer.endswith("Final Answer: 7")}


class MergingRecordTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("retrieve", lambda **kwargs: RETRIEVAL),
                            ("evaluate_single_answer_with_llm", judge),
                            ("_get_model_name", lambda manager, config: "solver")):
            patcher = patch.object(builder, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_question(self, solver, **config):
        return builder.process_single_question(
            target_query=TARGET, ground_truth="7", exemplar_data=EXEMPLARS, embedding_model=None,
            api_manager_solve=solver, api_manager_eval=object(),
            config={"MERGING_DS_CCS_N": 3, "MERGING_DS_TEMPERATURE": 0.7, **config},
        )

    def test_a_rejected_question_still_keeps_every_measurement(self):
        solver = Solver()   # everything correct: two-shot CCS 1.0 is not above base CCS 1.0
        log = self.run_question(solver)
        self.assertEqual(log["status"], "REJECTED")
        self.assertIsNone(log["dataset_entry"])
        kinds = sorted(kind for kind, _ in solver.calls)
        self.assertEqual(kinds, ["base"] * 3 + ["q_r1", "q_r2"] + ["two_shot"] * 3)
        self.assertEqual([r["name"] for r in log["retrieved"]], ["R1", "R2"])
        self.assertEqual([r["corpus_index"] for r in log["retrieved"]], [3, 1])
        self.assertEqual(len(log["base_ccs_attempts"]), 3)
        self.assertEqual(len(log["few_shot_ccs_attempts"]), 3)
        self.assertTrue(log["q_r1"]["is_correct"] and log["q_r2"]["is_correct"])
        summary = log["main_question_ccs"]
        self.assertEqual(summary["R1"], {"retrieval_position": 0, "corpus_index": 3, "similarity_score": 0.9})
        self.assertEqual(summary["zero_shot"], {"n_attempts": 3, "n_judged": 3, "n_correct": 3, "ccs": 1.0})
        self.assertEqual(summary["two_shot_R1_R2"]["ccs"], 1.0)
        self.assertEqual(summary["one_shot_R2"], {"corpus_index": 1, "is_correct": True, "evaluation_status": "SUCCESS"})

    def test_an_accepted_question_builds_the_same_dataset_entry(self):
        solver = Solver(wrong={"base", "q_r1"})
        log = self.run_question(solver)
        self.assertEqual(log["status"], "SUCCESS")
        self.assertEqual((log["base_ccs"], log["few_shot_ccs"]), (0.0, 1.0))
        self.assertFalse(log["main_question_ccs"]["one_shot_R1"]["is_correct"])
        entry = log["dataset_entry"]
        self.assertTrue(entry["label"].startswith("[two_shot"))
        # The input holds Q twice, with the Q|R1 and Q|R2 solutions as they were generated.
        self.assertIn(log["q_r1"]["text"], entry["input_prompt"])
        self.assertIn(log["q_r2"]["text"], entry["input_prompt"])
        self.assertEqual({t for _, t in solver.calls}, {0.7})

    def test_a_failed_solve_is_retried_instead_of_saved(self):
        log = self.run_question(Solver(fail={"q_r2"}))
        self.assertEqual(log["status"], "FAILURE")
        self.assertFalse(builder._result_completed(log))
        self.assertEqual(log["q_r2"]["generation_status"], "FAILURE")

    def test_without_the_base_check_there_is_no_zero_shot_ccs(self):
        solver = Solver()
        log = self.run_question(solver, MERGING_DS_BASE_CHECK=False)
        self.assertEqual(log["status"], "SUCCESS")
        self.assertIsNone(log["main_question_ccs"]["zero_shot"])
        self.assertNotIn("base", [kind for kind, _ in solver.calls])


if __name__ == "__main__":
    unittest.main()
