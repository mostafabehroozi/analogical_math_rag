"""Process-wide cap on provider API calls in flight, and their duration stats.

A "provider API call" is one request sent to a provider: a direct
``generate_content`` request, or one provider batch submission (OpenRouter /
Kaggle Batch API). A batch counts as ONE call for its whole lifetime, however
many prompts it carries, and its duration is the batch's.

* ``API_CONCURRENCY_LIMIT_ENABLED`` (default False) turns the cap on;
  ``API_CONCURRENCY_LIMIT_MAX_CALLS`` is how many provider calls may be in
  flight at once, summed over every provider and model in this process. It sits
  on top of the per-provider ``API_MAX_CONCURRENT_CALLS``: a call takes its
  provider slot first, then a global one, so a provider at its own cap never
  holds global slots while it waits.
* ``API_CALL_DURATION_STATS_EVERY`` (default 1000, 0 = off): after every N
  finished provider calls (successful or not), one console line gives the
  min / mean / max seconds of those N calls.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional

from src.context_logger import tprint

STATS_EMOJI = "⏱️"


@dataclass(frozen=True)
class CallLimitSettings:
    max_calls: Optional[int] = None  # None = no global cap.
    stats_every: int = 1000          # 0 = no duration line.

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "CallLimitSettings":
        max_calls: Optional[int] = None
        if config.get("API_CONCURRENCY_LIMIT_ENABLED", False):
            max_calls = int(config.get("API_CONCURRENCY_LIMIT_MAX_CALLS", 10))
            if max_calls < 1:
                raise ValueError(
                    "API_CONCURRENCY_LIMIT_MAX_CALLS must be >= 1 while "
                    "API_CONCURRENCY_LIMIT_ENABLED is True."
                )
        stats_every = int(config.get("API_CALL_DURATION_STATS_EVERY", 1000) or 0)
        return cls(max_calls=max_calls, stats_every=max(0, stats_every))


class _GlobalCallLimiter:
    """Provider calls in flight in this process, across all providers."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self.in_flight = 0

    @contextlib.contextmanager
    def slot(self, max_calls: Optional[int]) -> Iterator[None]:
        if max_calls is None:
            yield
            return
        with self._condition:
            while self.in_flight >= max_calls:
                self._condition.wait()
            self.in_flight += 1
        try:
            yield
        finally:
            with self._condition:
                self.in_flight -= 1
                self._condition.notify_all()


class _CallDurationStats:
    """Min / mean / max over each run of ``stats_every`` finished calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total = 0
        self._reset_window()

    def _reset_window(self) -> None:
        self.window_count = 0
        self.window_sum = 0.0
        self.window_min = float("inf")
        self.window_max = 0.0

    def record(self, seconds: float, every: int) -> Optional[str]:
        """Add one call; return the stats line when this call completes a window."""
        with self._lock:
            self.total += 1
            if every <= 0:
                return None
            self.window_count += 1
            self.window_sum += seconds
            self.window_min = min(self.window_min, seconds)
            self.window_max = max(self.window_max, seconds)
            if self.window_count < every:
                return None
            first = self.total - self.window_count + 1
            line = (
                f"{STATS_EMOJI} [API CALL TIME] calls #{first:,}-#{self.total:,}: "
                f"min {self.window_min:.2f}s | mean {self.window_sum / self.window_count:.2f}s | "
                f"max {self.window_max:.2f}s"
            )
            self._reset_window()
            return line

    def reset(self) -> None:
        with self._lock:
            self.total = 0
            self._reset_window()


global_call_limiter = _GlobalCallLimiter()
call_duration_stats = _CallDurationStats()


def call_slot(settings: CallLimitSettings):
    """Hold one global provider-call slot (no-op while the cap is off)."""
    return global_call_limiter.slot(settings.max_calls)


@contextlib.contextmanager
def timed_call(settings: CallLimitSettings) -> Iterator[None]:
    """Time the provider call inside the block; print the stats line when due."""
    started = time.monotonic()
    try:
        yield
    finally:
        line = call_duration_stats.record(time.monotonic() - started, settings.stats_every)
        if line is not None:
            tprint(line, level="INFO")


__all__ = [
    "CallLimitSettings", "call_duration_stats", "call_slot", "global_call_limiter", "timed_call",
]
