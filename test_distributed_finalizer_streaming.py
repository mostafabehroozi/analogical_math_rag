"""Offline checks for the low-disk/low-RAM distributed finalizer.

The merge streams one worker at a time, the finalizer deletes local copies it
never reads, releases the corpus embedding matrix after the manifest check,
and reuses an unchanged published merge after a restart.
"""

from pathlib import Path
import hashlib
import json
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from src.distributed_execution import (
    DistributedMergeError,
    assigned_indices,
    build_run_manifest,
    fingerprint_exemplar_data,
    layer1_cache_filename,
    merge_distributed_run,
    merge_input_files,
    merge_marker_matches,
    worker_directory_name,
)

EXPERIMENT = {
    "experiment_name": "Exp_A",
    "APPLY_LAYER1_BASE_EXECUTION": True,
    "APPLY_TRANSFORMATION_DATASET_CONSTRUCTION": True,
    "TOP_N_CANDIDATES_RETRIEVAL": 3,
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _orchestration():
    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = type("SentenceTransformer", (), {})
    with patch.dict(sys.modules, {"sentence_transformers": sentence_transformers}):
        from src import orchestration
    return orchestration


class MergeFixture:
    """A complete run on disk: manifest, statuses, run logs, outputs, caches."""

    def __init__(self, root, question_count=5, worker_count=2):
        self.root = Path(root)
        self.questions = [f"question {index}" for index in range(question_count)]
        self.answers = [f"answer {index}" for index in range(question_count)]
        self.config = {
            "DISTRIBUTED_EXECUTION_ENABLED": True,
            "DISTRIBUTED_RUN_ID": "stream-run",
            "DISTRIBUTED_WORKER_ID": 0,
            "DISTRIBUTED_WORKER_COUNT": worker_count,
            "HF_SYNC_TOKEN": "hf_test",
            "HF_HUB_USERNAME": "example",
            "HF_HUB_REPO_NAME": "results",
        }
        self.manifest = build_run_manifest(
            self.config, [EXPERIMENT], self.questions, self.answers,
            code_fingerprint="code", exemplar_fingerprint="corpus",
        )
        self.experiment = self.manifest["experiments"][0]
        self.worker_count = worker_count
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.logs, self.outputs, self.states = {}, {}, {}
        for worker_id in range(worker_count):
            self.write_worker(worker_id)

    def log(self, index):
        return {
            "target_query_original_hard_list_idx": index,
            "target_query_text": self.questions[index],
            "pipeline_status": "SUCCESS",
            "layer1_base_execution_state": self.state(index),
            "payload": {"text": f"line one\nline \"two\" {index}", "unicode": "é√"},
        }

    def state(self, index):
        return {
            "step_statuses": {"1": "SUCCESS", "4": "SUCCESS"},
            "metadata": {"last_completed_step": 4, "query_index": index},
            "overall_status": "SUCCESS",
            "target_query_data": {
                "query_index": index,
                "query_text": self.questions[index],
                "ground_truth_answer": self.answers[index],
            },
        }

    def worker_root(self, worker_id):
        return self.root / "workers" / worker_directory_name(worker_id)

    def write_worker(self, worker_id, *, state="COMPLETE", updated_at="t0"):
        indices = assigned_indices(len(self.questions), worker_id, self.worker_count)
        results = self.worker_root(worker_id) / "results"
        results.mkdir(parents=True, exist_ok=True)
        status = {
            "run_id": self.manifest["run_id"], "worker_id": worker_id,
            "worker_count": self.worker_count, "manifest_sha256": self.manifest["manifest_sha256"],
            "assigned_indices": indices, "state": state, "updated_at": updated_at,
        }
        (self.worker_root(worker_id) / "status.json").write_text(json.dumps(status), encoding="utf-8")
        # Reverse order plus one identical duplicate: the merge must sort and dedupe.
        logs = [self.log(index) for index in reversed(indices)]
        if indices:
            logs.append(self.log(indices[0]))
        (results / "Exp_A_run_log.json").write_text(json.dumps(logs), encoding="utf-8")
        outputs = [{"metadata": {"original_index": index}, "value": index * 10} for index in reversed(indices)]
        (results / "transformation_dataset.json").write_text(json.dumps(outputs), encoding="utf-8")
        cache = {
            "metadata": {"experiment_name": "Exp_A", "worker": worker_id},
            "queries": {str(index): self.state(index) for index in indices},
        }
        (results / layer1_cache_filename(self.experiment)).write_text(json.dumps(cache), encoding="utf-8")
        # Files the merge never reads: a finalizer must not download them.
        (self.worker_root(worker_id) / "logs").mkdir(exist_ok=True)
        (self.worker_root(worker_id) / "logs" / "console.log").write_text("x" * 1000, encoding="utf-8")
        (results / "answer_bank.jsonl").write_text("{}\n", encoding="utf-8")


def _expected_json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


class StreamingMergeTests(unittest.TestCase):
    def test_streamed_outputs_equal_the_in_memory_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MergeFixture(Path(temporary) / "run", question_count=5, worker_count=2)
            result = merge_distributed_run(fixture.root)
            results = fixture.root / "merged" / "results"
            # Byte-identical to the former _atomic_write_json(list) output.
            self.assertEqual(
                (results / "Exp_A_run_log.json").read_text(encoding="utf-8"),
                _expected_json([fixture.log(index) for index in range(5)]),
            )
            self.assertEqual(
                (results / "transformation_dataset.json").read_text(encoding="utf-8"),
                _expected_json([{"metadata": {"original_index": i}, "value": i * 10} for i in range(5)]),
            )
            cache = json.loads((results / layer1_cache_filename(fixture.experiment)).read_text(encoding="utf-8"))
            self.assertEqual(list(cache["queries"]), [str(index) for index in range(5)])
            self.assertEqual(cache["queries"], {str(i): fixture.state(i) for i in range(5)})
            self.assertEqual(cache["metadata"]["worker"], 0)  # first worker cache's metadata
            self.assertEqual(cache["metadata"]["completed_queries"], list(range(5)))
            self.assertEqual(cache["metadata"]["distributed_worker_count"], 2)
            completion = result["completion"]
            self.assertEqual(completion["identical_duplicate_recoveries"], {"Exp_A": 2})
            self.assertEqual(set(completion["worker_status_sha256"]), {"0", "1"})
            self.assertFalse((fixture.root / "merged.staging").exists())
            self.assertFalse((fixture.root / ".merged.staging").exists())

    def test_twelve_questions_keep_numeric_order_across_workers(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MergeFixture(Path(temporary) / "run", question_count=12, worker_count=5)
            merge_distributed_run(fixture.root)
            results = fixture.root / "merged" / "results"
            logs = json.loads((results / "Exp_A_run_log.json").read_text(encoding="utf-8"))
            self.assertEqual([log["target_query_original_hard_list_idx"] for log in logs], list(range(12)))
            cache = json.loads((results / layer1_cache_filename(fixture.experiment)).read_text(encoding="utf-8"))
            self.assertEqual(list(cache["queries"]), [str(index) for index in range(12)])

    def test_worker_without_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MergeFixture(Path(temporary) / "run", question_count=2, worker_count=3)
            empty = fixture.worker_root(2) / "results"
            (empty / layer1_cache_filename(fixture.experiment)).unlink()
            (empty / "transformation_dataset.json").unlink()
            merge_distributed_run(fixture.root)
            logs = json.loads((fixture.root / "merged" / "results" / "Exp_A_run_log.json").read_text("utf-8"))
            self.assertEqual(len(logs), 2)

    def test_workers_are_fetched_and_released_one_at_a_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            remote = MergeFixture(Path(temporary) / "remote", question_count=6, worker_count=3)
            local = Path(temporary) / "local"
            local.mkdir()
            shutil.copy(remote.root / "manifest.json", local / "manifest.json")
            for worker_id in range(3):
                target = local / "workers" / worker_directory_name(worker_id)
                target.mkdir(parents=True)
                shutil.copy(remote.worker_root(worker_id) / "status.json", target / "status.json")
            events = []

            def fetch(worker_id, worker_root, files):
                self.assertEqual(files, merge_input_files(remote.manifest))
                # The previous worker's shard is already gone: one shard on disk at a time.
                for other in range(3):
                    if other != worker_id:
                        self.assertFalse((local / "workers" / worker_directory_name(other) / "results").exists()
                                         and any((local / "workers" / worker_directory_name(other) / "results").iterdir()))
                for relative in files:
                    destination = worker_root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(remote.worker_root(worker_id) / relative, destination)
                events.append(("fetch", worker_id))

            def release(worker_id, worker_root):
                shutil.rmtree(worker_root / "results")
                events.append(("release", worker_id))

            merge_distributed_run(local, fetch_worker=fetch, release_worker=release)
            self.assertEqual(events, [("fetch", 0), ("release", 0), ("fetch", 1), ("release", 1),
                                      ("fetch", 2), ("release", 2)])
            self.assertEqual(
                sorted(merge_input_files(remote.manifest)),
                sorted(["results/Exp_A_run_log.json", "results/transformation_dataset.json",
                        "results/" + layer1_cache_filename(remote.experiment)]),
            )
            logs = json.loads((local / "merged" / "results" / "Exp_A_run_log.json").read_text("utf-8"))
            self.assertEqual(len(logs), 6)

    def test_invalid_shard_leaves_the_published_merge_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MergeFixture(Path(temporary) / "run", question_count=4, worker_count=2)
            merge_distributed_run(fixture.root)
            merged = fixture.root / "merged"
            before = {path: path.read_bytes() for path in merged.rglob("*") if path.is_file()}
            bad_logs = [fixture.log(index) for index in assigned_indices(4, 1, 2)]
            bad_logs[0]["pipeline_status"] = "FAILURE"
            (fixture.worker_root(1) / "results" / "Exp_A_run_log.json").write_text(json.dumps(bad_logs), "utf-8")
            with self.assertRaisesRegex(DistributedMergeError, "non-successful"):
                merge_distributed_run(fixture.root)
            after = {path: path.read_bytes() for path in merged.rglob("*") if path.is_file()}
            self.assertEqual(before, after)
            self.assertFalse((fixture.root / ".merged.staging").exists())

    def test_marker_matches_only_the_merged_worker_statuses(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MergeFixture(Path(temporary) / "run", question_count=4, worker_count=2)
            completion = merge_distributed_run(fixture.root)["completion"]
            self.assertTrue(merge_marker_matches(fixture.root, completion))
            self.assertFalse(merge_marker_matches(fixture.root, None))
            old_schema = dict(completion)
            old_schema.pop("merge_schema")
            self.assertFalse(merge_marker_matches(fixture.root, old_schema))
            fixture.write_worker(1, updated_at="t1")  # worker 1 was re-run after the merge
            self.assertFalse(merge_marker_matches(fixture.root, completion))


class FinalizerResourceTests(unittest.TestCase):
    def test_disk_cleanup_keeps_only_what_the_finalizer_reads(self):
        orchestration = _orchestration()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            runs = base / "distributed_runs"
            fixture = MergeFixture(runs / "stream-run", question_count=4, worker_count=2)
            merge_distributed_run(fixture.root)
            progress = fixture.root / "merged" / "results" / "Exp_A_layer2_analytics" / "progress.json"
            progress.parent.mkdir(parents=True)
            progress.write_text("{}", encoding="utf-8")
            (fixture.root / ".merged.staging").mkdir()
            other = runs / "older-run"
            (other / "workers").mkdir(parents=True)
            (other / "manifest.json").write_text("{}", encoding="utf-8")
            unrelated = runs / "notes"
            unrelated.mkdir()
            (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
            config = dict(fixture.config, BASE_OUTPUT_DIR=str(base))

            orchestration._free_finalizer_disk(config)

            self.assertFalse((fixture.root / "workers").exists())
            self.assertFalse((fixture.root / "merged" / "MERGE_COMPLETE.json").exists())
            self.assertFalse((fixture.root / "merged" / "results" / "Exp_A_run_log.json").exists())
            self.assertFalse((fixture.root / ".merged.staging").exists())
            self.assertFalse(other.exists())
            self.assertTrue(progress.is_file())
            self.assertTrue((unrelated / "keep.txt").is_file())
            self.assertTrue((fixture.root / "manifest.json").is_file())

    def test_embedding_matrix_leaves_ram_and_redownloadable_file_leaves_disk(self):
        orchestration = _orchestration()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            npy = base / "embeddings" / "corpus.npy"
            npy.parent.mkdir()
            np.save(npy, np.zeros((7, 3), dtype=np.float32))
            matrix = np.load(npy, mmap_mode="r")
            exemplar_data = {"questions": ["q"] * 7, "solutions": ["s"] * 7, "embeddings": matrix}
            fingerprint = fingerprint_exemplar_data(exemplar_data)
            del matrix
            config = {"BASE_OUTPUT_DIR": str(base), "EMBEDDINGS_DIR": str(base / "embeddings"),
                      "EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH": str(npy)}

            class Model:
                device = "cuda"

                def to(self, device):
                    self.device = device

            model = Model()
            with patch("src.corpus_filter.embedding_preset", return_value={"embedding_source": {"repo_id": "x"}}):
                orchestration._release_finalizer_memory(
                    config, exemplar_data, model, keep_embedding_model=False, free_disk=True,
                )
            self.assertIsInstance(exemplar_data["embeddings"], orchestration._ReleasedEmbeddings)
            self.assertEqual(len(exemplar_data["embeddings"]), 7)
            self.assertEqual(fingerprint_exemplar_data(exemplar_data), fingerprint)
            with self.assertRaisesRegex(RuntimeError, "released"):
                exemplar_data["embeddings"][0]
            self.assertFalse(npy.exists())
            self.assertEqual(model.device, "cpu")

    def test_embedding_file_without_a_download_source_is_kept(self):
        orchestration = _orchestration()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            npy = base / "embeddings" / "corpus.npy"
            npy.parent.mkdir()
            np.save(npy, np.zeros((2, 2), dtype=np.float32))
            config = {"BASE_OUTPUT_DIR": str(base), "EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH": str(npy)}
            with patch("src.corpus_filter.embedding_preset", return_value={"embedding_source": None}):
                orchestration._release_finalizer_memory(
                    config, {"embeddings": np.zeros((2, 2))}, None,
                    keep_embedding_model=True, free_disk=True,
                )
            self.assertTrue(npy.exists())

    def _finalize(self, orchestration, fixture, base, **patches):
        config = dict(fixture.config, BASE_OUTPUT_DIR=str(base))
        with patch.object(orchestration, "_validate_distributed_scope"), patch.object(
            orchestration, "_free_finalizer_disk"
        ), patch.object(
            orchestration, "configure_worker_paths", return_value={}
        ), patch.object(
            orchestration, "download_distributed_run_for_merge", return_value=str(fixture.root)
        ), patch.object(
            orchestration, "resolve_code_fingerprint", return_value="code"
        ), patch.object(
            orchestration, "sync_distributed_merged_results"
        ) as sync, patch.object(
            orchestration, "download_distributed_worker_files"
        ) as fetch, patch.object(
            orchestration, "download_distributed_merged_results"
        ) as merged_download:
            result = orchestration.finalize_distributed_experiments(
                experiment_configs=[EXPERIMENT], global_config=config,
                hard_questions=fixture.questions, hard_solutions=fixture.answers,
                exemplar_data={}, api_managers={}, run_layer2=False,
            )
        return result, sync, fetch, merged_download

    def test_finalizer_merges_with_per_worker_download_then_reuses_after_restart(self):
        orchestration = _orchestration()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            fixture = MergeFixture(base / "distributed_runs" / "stream-run", question_count=4, worker_count=2)
            # The finalizer rebuilds the manifest from its own inputs; use the same corpus fingerprint.
            fixture.manifest = build_run_manifest(
                fixture.config, [EXPERIMENT], fixture.questions, fixture.answers,
                code_fingerprint="code", exemplar_fingerprint=fingerprint_exemplar_data({}),
            )
            fixture.experiment = fixture.manifest["experiments"][0]
            (fixture.root / "manifest.json").write_text(json.dumps(fixture.manifest), encoding="utf-8")
            for worker_id in range(2):
                fixture.write_worker(worker_id)

            result, sync, fetch, merged_download = self._finalize(orchestration, fixture, base)
            self.assertNotIn("reused", result["merge"])
            self.assertEqual([call.args[1] for call in fetch.call_args_list], [0, 1])
            sync.assert_called_once()
            merged_download.assert_not_called()  # run_layer2=False needs no Layer-2 state
            # The downloaded shard files were deleted after their worker was merged.
            for worker_id in range(2):
                self.assertFalse((fixture.worker_root(worker_id) / "results" / "Exp_A_run_log.json").exists())
                self.assertTrue((fixture.worker_root(worker_id) / "results" / "answer_bank.jsonl").exists())

            # A restart with unchanged statuses reuses the published merge.
            result, sync, fetch, _ = self._finalize(orchestration, fixture, base)
            self.assertTrue(result["merge"]["reused"])
            fetch.assert_not_called()
            sync.assert_not_called()


class FinalizerDownloadTests(unittest.TestCase):
    def test_worker_download_moves_only_requested_files_into_place(self):
        from src import hf_sync

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = {
                "DISTRIBUTED_EXECUTION_ENABLED": True, "DISTRIBUTED_RUN_ID": "stream-run",
                "DISTRIBUTED_WORKER_ID": 0, "DISTRIBUTED_WORKER_COUNT": 2,
                "HF_SYNC_TOKEN": "hf_test", "HF_HUB_USERNAME": "example",
                "HF_HUB_REPO_NAME": "results", "BASE_OUTPUT_DIR": str(base),
                "PERSIST_RESULTS_ONLINE": True,
            }
            run_root = base / "distributed_runs" / "stream-run"
            stale = run_root / "workers" / "worker-001" / "results" / "gone_on_hub.json"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale", encoding="utf-8")
            requested = []

            def fake_snapshot(**kwargs):
                requested.extend(kwargs["allow_patterns"])
                staging = Path(kwargs["local_dir"])
                self.assertEqual(staging.parent, run_root)  # same disk: files are moved, not copied
                target = staging / "distributed_runs" / "stream-run" / "workers" / "worker-001" / "results"
                target.mkdir(parents=True)
                (target / "Exp_A_run_log.json").write_text("[]", encoding="utf-8")

            with patch.object(hf_sync, "snapshot_download", side_effect=fake_snapshot):
                arrived = hf_sync.download_distributed_worker_files(
                    config, 1, ["results/Exp_A_run_log.json", "results/gone_on_hub.json"]
                )
            self.assertEqual(arrived, ["workers/worker-001/results/Exp_A_run_log.json"])
            self.assertEqual(requested, [
                "distributed_runs/stream-run/workers/worker-001/results/Exp_A_run_log.json",
                "distributed_runs/stream-run/workers/worker-001/results/gone_on_hub.json",
            ])
            self.assertTrue((run_root / "workers" / "worker-001" / "results" / "Exp_A_run_log.json").is_file())
            self.assertFalse(stale.exists())  # the Hub decides: no stale local copy is merged
            self.assertEqual([path.name for path in run_root.iterdir()], ["workers"])  # staging removed

    def test_control_download_fetches_only_small_files(self):
        from src import hf_sync

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = {
                "DISTRIBUTED_EXECUTION_ENABLED": True, "DISTRIBUTED_RUN_ID": "stream-run",
                "DISTRIBUTED_WORKER_ID": 0, "DISTRIBUTED_WORKER_COUNT": 2,
                "HF_SYNC_TOKEN": "hf_test", "HF_HUB_USERNAME": "example",
                "HF_HUB_REPO_NAME": "results", "BASE_OUTPUT_DIR": str(base),
                "PERSIST_RESULTS_ONLINE": True,
            }
            run_root = base / "distributed_runs" / "stream-run"
            stale_marker = run_root / "merged" / "MERGE_COMPLETE.json"
            stale_marker.parent.mkdir(parents=True)
            stale_marker.write_text("{}", encoding="utf-8")
            requested = []

            def fake_snapshot(**kwargs):
                requested.extend(kwargs["allow_patterns"])
                staged = Path(kwargs["local_dir"]) / "distributed_runs" / "stream-run"
                staged.mkdir(parents=True)
                (staged / "manifest.json").write_text("{}", encoding="utf-8")

            with patch.object(hf_sync, "snapshot_download", side_effect=fake_snapshot):
                self.assertEqual(hf_sync.download_distributed_run_for_merge(config), str(run_root.resolve()))
            self.assertEqual(requested, [
                "distributed_runs/stream-run/manifest.json",
                "distributed_runs/stream-run/workers/worker-000/status.json",
                "distributed_runs/stream-run/workers/worker-001/status.json",
                "distributed_runs/stream-run/merged/MERGE_COMPLETE.json",
            ])
            self.assertFalse(stale_marker.exists())  # no remote marker: no stale reuse


if __name__ == "__main__":
    unittest.main()
