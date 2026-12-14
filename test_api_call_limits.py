"""Offline checks for the global provider-call cap and the call-duration line."""

import threading
import time
import unittest
from unittest.mock import patch

import config as project_config
from src import api_batching, api_call_limits, api_manager
from src.api_batching import APIBatchDispatcher, BatchSettings
from src.api_call_limits import CallLimitSettings
from src.distributed_execution import sanitize_scientific_config

NO_GAP = {"ENABLE_MIN_TIME_BETWEEN_API_CALLS": False, "GLOBAL_API_CALL_DELAY_SECONDS": 0.0}


class PeakCounter:
    def __init__(self):
        self.lock = threading.Lock()
        self.now = 0
        self.peak = 0

    def enter(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def leave(self):
        with self.lock:
            self.now -= 1


def run_threads(target, count):
    threads = [threading.Thread(target=target, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)


class CallLimitTests(unittest.TestCase):
    def setUp(self):
        api_call_limits.call_duration_stats.reset()
        patcher = patch.object(api_call_limits, "tprint")
        self.tprint = patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(api_batching, "tprint")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_defaults_are_off_with_ten_calls_and_a_line_every_thousand(self):
        defaults = project_config.CONFIG
        self.assertFalse(defaults["API_CONCURRENCY_LIMIT_ENABLED"])
        self.assertEqual(defaults["API_CONCURRENCY_LIMIT_MAX_CALLS"], 10)
        self.assertEqual(defaults["API_CALL_DURATION_STATS_EVERY"], 1000)
        self.assertEqual(CallLimitSettings.from_config(defaults), CallLimitSettings(None, 1000))
        enabled = CallLimitSettings.from_config({"API_CONCURRENCY_LIMIT_ENABLED": True,
                                                 "API_CONCURRENCY_LIMIT_MAX_CALLS": 3})
        self.assertEqual(enabled.max_calls, 3)
        with self.assertRaises(ValueError):
            CallLimitSettings.from_config({"API_CONCURRENCY_LIMIT_ENABLED": True,
                                           "API_CONCURRENCY_LIMIT_MAX_CALLS": 0})

    def _peak_direct_calls(self, config, threads=8):
        counter = PeakCounter()
        providers = ["gemini", "openrouter", "kaggle", "avalai"]

        def call(index):
            provider = providers[index % len(providers)]
            with api_manager._call_slot(config, provider, f"model-{index}"):
                counter.enter()
                time.sleep(0.05)
                counter.leave()

        run_threads(call, threads)
        return counter.peak

    def test_enabled_cap_holds_across_all_providers(self):
        config = dict(NO_GAP, API_CONCURRENCY_LIMIT_ENABLED=True, API_CONCURRENCY_LIMIT_MAX_CALLS=2)
        self.assertEqual(self._peak_direct_calls(config), 2)
        self.assertEqual(api_call_limits.global_call_limiter.in_flight, 0)

    def test_disabled_cap_does_not_limit(self):
        config = dict(NO_GAP, API_CONCURRENCY_LIMIT_ENABLED=False, API_CONCURRENCY_LIMIT_MAX_CALLS=2)
        self.assertGreater(self._peak_direct_calls(config), 2)

    def test_slot_is_released_when_the_call_raises(self):
        config = dict(NO_GAP, API_CONCURRENCY_LIMIT_ENABLED=True, API_CONCURRENCY_LIMIT_MAX_CALLS=1)
        with self.assertRaises(RuntimeError):
            with api_manager._call_slot(config, "gemini", "m"):
                raise RuntimeError("boom")
        self.assertEqual(api_call_limits.global_call_limiter.in_flight, 0)

    def test_duration_line_every_n_calls_is_one_line_with_the_emoji(self):
        stats = api_call_limits.call_duration_stats
        lines = [stats.record(seconds, every=3) for seconds in (1.0, 4.0, 2.5, 9.0)]
        self.assertEqual(lines[:2], [None, None])
        self.assertIsNone(lines[3])
        line = lines[2]
        self.assertTrue(line.startswith("⏱️ "))
        self.assertNotIn("\n", line)
        self.assertIn("calls #1-#3", line)
        self.assertIn("min 1.00s", line)
        self.assertIn("mean 2.50s", line)
        self.assertIn("max 4.00s", line)
        # The next window starts fresh.
        line = [stats.record(s, every=3) for s in (0.5, 0.5)][-1]
        self.assertIn("calls #4-#6", line)
        self.assertIn("min 0.50s", line)
        self.assertIn("max 9.00s", line)

    def test_direct_calls_print_the_line_through_tprint(self):
        config = dict(NO_GAP, API_CALL_DURATION_STATS_EVERY=2)
        for _ in range(4):
            with api_manager._call_slot(config, "gemini", "m"):
                pass
        printed = [c.args[0] for c in self.tprint.call_args_list]
        self.assertEqual(len(printed), 2)
        self.assertTrue(all("[API CALL TIME]" in line for line in printed))

    def test_zero_turns_the_line_off(self):
        config = dict(NO_GAP, API_CALL_DURATION_STATS_EVERY=0)
        for _ in range(5):
            with api_manager._call_slot(config, "gemini", "m"):
                pass
        self.tprint.assert_not_called()

    def test_a_provider_batch_is_one_call_for_the_cap_and_the_stats(self):
        counter = PeakCounter()
        submits = []

        def submit(items, _settings):
            submits.append(len(items))
            counter.enter()
            time.sleep(0.1)
            counter.leave()
            return [{"status": "SUCCESS", "text": "ok"} for _ in items]

        limits = CallLimitSettings(max_calls=1, stats_every=2)
        batch_settings = BatchSettings(max_size=3, collect_seconds=0.2, max_concurrent_batches=2,
                                       poll_seconds=0.01, timeout_seconds=5.0, call_limits=limits)
        dispatcher = APIBatchDispatcher("test", submit)

        def call(index):
            dispatcher.call({"prompt": str(index)}, f"group-{index % 2}", batch_settings)

        run_threads(call, 6)
        self.assertEqual(sorted(submits), [3, 3])
        self.assertEqual(counter.peak, 1)  # two batch slots, one global call slot
        self.assertEqual(api_call_limits.call_duration_stats.total, 2)
        self.assertEqual(self.tprint.call_count, 1)

    def test_batch_settings_carry_the_experiment_limits(self):
        settings = BatchSettings.from_config({"API_CONCURRENCY_LIMIT_ENABLED": True,
                                              "API_CONCURRENCY_LIMIT_MAX_CALLS": 4,
                                              "API_CALL_DURATION_STATS_EVERY": 50})
        self.assertEqual(settings.call_limits, CallLimitSettings(4, 50))

    def test_settings_are_runtime_only_for_distributed_resume(self):
        sanitized = sanitize_scientific_config({"API_CONCURRENCY_LIMIT_ENABLED": True,
                                                "API_CONCURRENCY_LIMIT_MAX_CALLS": 4,
                                                "API_CALL_DURATION_STATS_EVERY": 50})
        for key in ("API_CONCURRENCY_LIMIT_ENABLED", "API_CONCURRENCY_LIMIT_MAX_CALLS",
                    "API_CALL_DURATION_STATS_EVERY"):
            self.assertNotIn(key, sanitized)


if __name__ == "__main__":
    unittest.main()
