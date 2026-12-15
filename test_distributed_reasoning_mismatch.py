"""A run started with thinking on never resumes with thinking off; the error says which setting and what to do."""
import unittest

from src.distributed_execution import (
    DistributedManifestMismatch,
    build_run_manifest,
    validate_manifest_compatibility,
)


CONFIG = {
    "DISTRIBUTED_EXECUTION_ENABLED": True,
    "DISTRIBUTED_RUN_ID": "haiku-run",
    "DISTRIBUTED_WORKER_ID": 0,
    "DISTRIBUTED_WORKER_COUNT": 2,
    "HF_HUB_USERNAME": "example",
    "HF_HUB_REPO_NAME": "results",
}


def manifest(by_model):
    experiment = {
        "experiment_name": "layer1",
        "API_PROVIDER_ADAPTATION": "kaggle",
        "KAGGLE_MODEL_NAME_ADAPTATION": "anthropic/claude-haiku-5-5",
        "KAGGLE_REASONING_EFFORT_BY_MODEL": by_model,
    }
    return build_run_manifest(CONFIG, [experiment], ["q1", "q2"], ["a1", "a2"],
                              code_fingerprint="code", exemplar_fingerprint="corpus")


class ReasoningMismatchTests(unittest.TestCase):
    def test_thinking_change_is_refused_with_both_values(self):
        old = manifest({"openai/gpt-6-luna": "none", "anthropic/claude-haiku-5-5": "default"})
        new = manifest({"openai/gpt-6-luna": "none", "anthropic/claude-haiku-5-5": "none"})
        with self.assertRaises(DistributedManifestMismatch) as caught:
            validate_manifest_compatibility(old, new, allow_model_rotation=True)
        message = str(caught.exception)
        self.assertIn("KAGGLE_REASONING_EFFORT_BY_MODEL", message)
        self.assertIn("thinking", message)
        self.assertIn("'anthropic/claude-haiku-5-5': 'default'", message)
        self.assertIn("'anthropic/claude-haiku-5-5': 'none'", message)
        self.assertIn("_think-off", message)

    def test_same_setting_still_matches(self):
        same = {"openai/gpt-6-luna": "none", "anthropic/claude-haiku-5-5": "none"}
        self.assertEqual(validate_manifest_compatibility(manifest(same), manifest(dict(same))), {})


if __name__ == "__main__":
    unittest.main()
