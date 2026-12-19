"""Thread-safe API managers with per-key rolling RPM scheduling.

Every remote request is reserved by a shared scheduler before it is sent.  The
scheduler is scoped to ``(provider, key, model)`` so a temporary failure on one
credential never blocks healthy credentials.  The public ``generate_content``
interface remains compatible with the rest of the pipeline.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
import inspect
import json
import os
import re
import copy
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Deque, Dict, Hashable, Iterator, List, Mapping, Optional, Tuple, TypedDict, Union
from src.api_batching import (
    APIBatchDispatcher, BatchItem, BatchSettings, batch_refusals, batching_enabled,
    batching_setting, fallback_to_direct,
)
from src.api_routing import (
    PoolEndpoint, PoolSpec, is_pool, pool_label, pool_spec, resolve_scoped, scoped_value,
    used_pool_names, validate_provider_pools,
)
from src import console_output
from src.api_call_limits import CallLimitSettings, call_slot, timed_call
from src.context_logger import (
    ctx_api_failures, ctx_query_idx, ctx_batch_id, record_api_failure, tprint, track_api_failures,
)
from src.distributed_execution import api_deadline_due, remaining_api_seconds
from src.kaggle_proxy_auth import KaggleProxyCredentials, api_token_enabled

try:  # Keep scheduler/batch tests importable without optional provider SDKs.
    import ollama
except ModuleNotFoundError:  # pragma: no cover - depends on deployment extras
    ollama = None
try:
    import openai
except ModuleNotFoundError:  # pragma: no cover - depends on deployment extras
    openai = None
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
except ImportError:  # The legacy ``google`` namespace may exist without google-genai.
    genai = None
    types = None
    APIError = Exception

RETRYABLE_ERROR_TYPES = {
    "APITimeoutError", "APIConnectionError", "ResourceExhausted",
    "OllamaConnectionError", "UnknownError", "APIStatusError",
    "RateLimitError", "BatchError", "BatchItemError", "BatchTimeout",
    "ProxyAuthenticationError", "ProxyPermissionDeniedError",
}
NON_RETRYABLE_ERROR_TYPES = {"AuthenticationError", "PermissionDeniedError", "PaymentRequired", "InvalidArgument", "InvalidModel", "Safety", "NoChoices", "ModelMismatch", "ProactiveRateLimit", "SessionDeadline", "BatchRefused"}
# A call whose reply did not arrive in time. API_MAX_TIMEOUT_ATTEMPTS caps how
# often one call may end this way: a prompt the model always answers at length
# (at temperature 0 the same reply every time) times out on every retry.
TIMEOUT_ERROR_TYPES = {"APITimeoutError", "TimeoutError", "ReadTimeout", "BatchTimeout", "DeadlineExceeded"}
# Final failures that are the request's own outcome (a blocked or malformed
# prompt, an empty reply): the pipeline stores them as the call's result and a
# rerun would get them again, so they do not fail the question that made them.
REQUEST_OUTCOME_ERROR_TYPES = {"InvalidArgument", "Safety", "NoChoices"}

class APIResponse(TypedDict, total=False):
    status: str
    text: Optional[str]
    error_type: Optional[str]
    error_message: Optional[str]
    error_details: Optional[Any]
    request_meta: Dict[str, Any]


def _mask_key(api_key: str) -> str:
    return f"…{api_key[-4:]}" if api_key else "<missing>"


def _exception_line(message: Any) -> str:
    """The 'module.SomeError: detail' line of a traceback, else its last line."""
    lines = [line.strip() for line in str(message or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"[\w.]*(Error|Exception)\b", line):
            return line
    return lines[-1] if lines else ""


def _get_api_caller_location() -> str:
    """Dynamically finds the exact file and function that requested the API call for accurate error logging."""
    try:
        for frame_info in inspect.stack():
            filename = os.path.basename(frame_info.filename)
            # Skip the internal wrapper files to find the real caller (like pipeline_steps.py)
            if filename not in ("api_manager.py", "context_logger.py", "logging.py"):
                return f"{filename}:{frame_info.lineno} (in {frame_info.function})"
    except Exception:
        pass
    return "Unknown Location"

# Thread-safe API pause & backoff manager
class _GlobalAPIPauseManager:
    """Periodic breaks for every call, and error backoff per provider.

    The scheduled break (GLOBAL_PERIODIC_PAUSE_*) pauses every API call. The
    error backoff (GLOBAL_CONSECUTIVE_ERROR_*) counts consecutive failures per
    provider and pauses only that provider: one failing provider no longer
    stops the calls to the others. Both error settings accept a dict per
    provider (src/api_routing.py).
    """
    def __init__(self):
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._consecutive_errors: Dict[Optional[str], int] = defaultdict(int)
        self._pause_until = 0.0  # The scheduled break, for every provider.
        self._provider_pause_until: Dict[Optional[str], float] = defaultdict(float)
        self._last_periodic_pause = time.monotonic()

    def pause_remaining(self, provider_name: Optional[str] = None, now: Optional[float] = None) -> float:
        """Seconds until calls to this provider may start again (0 = now)."""
        with self._condition:
            now = time.monotonic() if now is None else now
            return max(0.0, self._pause_until - now, self._provider_pause_until[provider_name] - now)

    def wait_if_needed(self, config: Dict[str, Any], provider_name: Optional[str] = None) -> None:
        """Pauses the calling thread while a break or this provider's error backoff runs."""
        with self._condition:
            now = time.monotonic()

            # 1. Check if a periodic break is due
            interval_mins = config.get("GLOBAL_PERIODIC_PAUSE_INTERVAL_MINUTES")
            if interval_mins and interval_mins > 0:
                interval_secs = interval_mins * 60.0
                if now - self._last_periodic_pause >= interval_secs:
                    duration = config.get("GLOBAL_PERIODIC_PAUSE_DURATION_SECONDS", 15.0)
                    tprint(f"⏰ [GLOBAL PAUSE] Scheduled periodic break! Pausing all new API calls for {duration}s.", level="WARNING")
                    self._pause_until = max(self._pause_until, now + duration)
                    self._last_periodic_pause = now

            # 2. Put the thread to sleep until the pause expires
            while True:
                now = time.monotonic()
                if api_deadline_due(config, now):
                    return
                wait_time = self.pause_remaining(provider_name, now)
                if wait_time <= 0:
                    break
                remaining = remaining_api_seconds(config, now)
                if remaining is not None:
                    wait_time = min(wait_time, remaining)
                self._condition.wait(timeout=wait_time)

    def record_result(self, is_success: bool, config: Dict[str, Any], provider_name: Optional[str] = None) -> None:
        """Updates this provider's consecutive error counter after an API call."""
        with self._condition:
            if is_success:
                self._consecutive_errors[provider_name] = 0
            else:
                self._consecutive_errors[provider_name] += 1
                errors = self._consecutive_errors[provider_name]
                limit = scoped_value(config, "GLOBAL_CONSECUTIVE_ERROR_LIMIT", provider_name)
                if limit and limit > 0 and errors >= limit:
                    pause_secs = float(scoped_value(config, "GLOBAL_CONSECUTIVE_ERROR_PAUSE_SECONDS", provider_name, default=60.0))
                    tprint(f"🛑 [PROVIDER PAUSE] {errors} consecutive errors from '{provider_name}'! Pausing its new API calls for {pause_secs}s to recover.", level="ERROR")

                    now = time.monotonic()
                    until = self._provider_pause_until
                    until[provider_name] = max(until[provider_name], now + pause_secs)
                    self._consecutive_errors[provider_name] = 0  # Reset so it doesn't trigger repeatedly
                    self._condition.notify_all()

# Create the single shared manager for the whole application
global_pause_manager = _GlobalAPIPauseManager()


def _limit_key(provider_name: str, model_name: Optional[str], model_specific: bool) -> Hashable:
    """A provider shares one clock/limit unless the model has its own entry."""
    return (provider_name, model_name) if model_specific else provider_name


def _limit_label(key: Hashable) -> str:
    return "/".join(key) if isinstance(key, tuple) else str(key)


# Rate pacer — enforces a minimum time gap between consecutive API calls to
# the same provider (or to one model with its own gap), across all threads.
class _ProviderRatePacer:
    """Thread-safe minimum-interval enforcer, one clock per provider or model."""

    def __init__(self) -> None:
        self._creation_lock = threading.Lock()
        self._locks: Dict[Hashable, threading.Lock] = {}
        self._last_call_time: Dict[Hashable, float] = {}

    def _get_lock(self, key: Hashable) -> threading.Lock:
        """Double-checked-locking creation of a per-clock lock."""
        if key not in self._locks:
            with self._creation_lock:
                if key not in self._locks:
                    self._locks[key] = threading.Lock()
        return self._locks[key]

    def pace(self, key: Hashable, min_seconds: float) -> None:
        """Block until it is safe to make the next API call on this clock."""
        if min_seconds <= 0:
            return

        lock = self._get_lock(key)

        # Acquire the lock so only one thread per clock can check/wait at a time
        with lock:
            now = time.monotonic()
            last = self._last_call_time.get(key, 0.0)
            elapsed = now - last

            if elapsed < min_seconds:
                wait_time = min_seconds - elapsed
                tprint(
                    f"⏳ [PACER] '{_limit_label(key)}' pacing: "
                    f"sleeping {wait_time:.2f}s "
                    f"(min gap={min_seconds}s, elapsed={elapsed:.2f}s).",
                    level="DEBUG",
                )
                time.sleep(wait_time)

            # Record the time we release the lock (when the API call is about to start)
            self._last_call_time[key] = time.monotonic()

# Global pacer instance shared across all threads / all API managers
provider_pacer = _ProviderRatePacer()


def _pace_provider_call(config: Dict[str, Any], provider_name: str, model_name: Optional[str] = None) -> None:
    """Apply the configured gap between outgoing calls to this provider or model.

    GLOBAL_API_CALL_DELAY_SECONDS is a number for every provider, or a dict
    per provider and model (src/api_routing.py). MIN_TIME_BETWEEN_API_CALLS_SECONDS,
    when enabled, is a floor under every gap.
    """
    configured, model_specific = resolve_scoped(
        config.get("GLOBAL_API_CALL_DELAY_SECONDS", 0.0), provider_name, model_name
    )
    delay = float(configured or 0.0)
    if config.get("ENABLE_MIN_TIME_BETWEEN_API_CALLS", False):
        delay = max(delay, float(config.get("MIN_TIME_BETWEEN_API_CALLS_SECONDS", 0.0)))
    provider_pacer.pace(_limit_key(provider_name, model_name, model_specific), delay)


class _ConcurrencyLimiter:
    """API_MAX_CONCURRENT_CALLS: requests in flight per provider (or per model)."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._in_flight: Dict[Hashable, int] = defaultdict(int)

    @contextlib.contextmanager
    def slot(self, config: Dict[str, Any], provider_name: str, model_name: Optional[str]) -> Iterator[None]:
        limit, model_specific = resolve_scoped(config.get("API_MAX_CONCURRENT_CALLS"), provider_name, model_name)
        if limit is None or int(limit) <= 0:
            yield
            return
        key = _limit_key(provider_name, model_name, model_specific)
        with self._condition:
            while self._in_flight[key] >= int(limit):
                self._condition.wait()
            self._in_flight[key] += 1
        try:
            yield
        finally:
            with self._condition:
                self._in_flight[key] -= 1
                self._condition.notify_all()


concurrency_limiter = _ConcurrencyLimiter()


def _request_timeout(config: Dict[str, Any], provider_name: str) -> float:
    """API_REQUEST_TIMEOUT_SECONDS, a number or a dict per provider."""
    return float(scoped_value(config, "API_REQUEST_TIMEOUT_SECONDS", provider_name, default=300.0))


@contextlib.contextmanager
def _call_slot(config: Dict[str, Any], provider_name: str, model_name: Optional[str]) -> Iterator[None]:
    """Hold the provider's slot, then a global one, wait the call gap, then send inside the block.

    The global slot (API_CONCURRENCY_LIMIT_*) is taken after the provider's own,
    so a provider at its API_MAX_CONCURRENT_CALLS cap never holds global slots
    while it waits. The send itself is timed for API_CALL_DURATION_STATS_EVERY.
    """
    limits = CallLimitSettings.from_config(config)
    with concurrency_limiter.slot(config, provider_name, model_name), call_slot(limits):
        _pace_provider_call(config, provider_name, model_name)
        with timed_call(limits):
            yield


@dataclass(frozen=True)
class KeyLease:
    api_key: str
    model_name: str
    rolling_requests: int
    daily_requests: int


class RPMKeyScheduler:
    """A condition-protected, fair rolling-60-second scheduler for API keys."""

    WINDOW_SECONDS = 60.0

    def __init__(
        self,
        api_keys: List[str],
        quota_for_key: Callable[[str, str], Dict[str, Any]],
        config: Dict[str, Any],
        provider_name: str,
    ) -> None:
        self.api_keys = list(api_keys)
        self.quota_for_key = quota_for_key
        self.config = config
        self.provider_name = provider_name
        self._condition = threading.Condition(threading.RLock())
        self._recent: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
        self._daily: Dict[Tuple[str, str, str], int] = defaultdict(int)
        self._cooldown_until: Dict[Tuple[str, str], float] = defaultdict(float)
        self._disabled: Dict[str, str] = {}
        self._tie_breaker = 0

    @staticmethod
    def _today() -> str:
        return datetime.utcnow().strftime("%Y-%m-%d")

    def _rpm(self, quota: Dict[str, Any]) -> int:
        rpm = quota.get("rpm", self.config.get("DEFAULT_API_RPM"))
        if rpm is None:
            delay = float(quota.get("delay_seconds", 1.0))
            rpm = max(1, int(self.WINDOW_SECONDS / max(delay, 1.0)))
        return max(1, int(rpm))

    def acquire(self, model_name: str) -> Optional[KeyLease]:
        """Reserve the least-used ready key, waiting only for the necessary key."""
        while True:
            with self._condition:
                now = time.monotonic()
                if api_deadline_due(self.config, now):
                    return None
                today = self._today()
                ready: List[Tuple[int, int, int, str, int]] = []
                waits: List[float] = []

                for position, api_key in enumerate(self.api_keys):
                    if api_key in self._disabled:
                        continue
                    quota = self.quota_for_key(model_name, api_key)
                    key_model = (api_key, model_name)
                    timestamps = self._recent[key_model]
                    while timestamps and now - timestamps[0] >= self.WINDOW_SECONDS:
                        timestamps.popleft()

                    rpd = quota.get("rpd", float("inf"))
                    daily_key = (api_key, model_name, today)
                    if self._daily[daily_key] >= rpd:
                        continue

                    cooldown = self._cooldown_until[key_model]
                    rpm = self._rpm(quota)
                    if now < cooldown:
                        waits.append(cooldown - now)
                        continue
                    if len(timestamps) >= rpm:
                        waits.append(max(0.001, timestamps[0] + self.WINDOW_SECONDS - now))
                        continue

                    tie = (position - self._tie_breaker) % max(1, len(self.api_keys))
                    ready.append((len(timestamps), self._daily[daily_key], tie, api_key, position))

                if ready:
                    ready.sort()
                    rolling, daily, _, selected_key, position = ready[0]
                    self._recent[(selected_key, model_name)].append(now)
                    self._daily[(selected_key, model_name, today)] += 1
                    self._tie_breaker = (position + 1) % max(1, len(self.api_keys))
                    return KeyLease(selected_key, model_name, rolling + 1, daily + 1)

                if not waits:
                    return None  # Every key is disabled or has exhausted RPD.

                wait_seconds = max(0.001, min(waits))
                remaining = remaining_api_seconds(self.config, now)
                if remaining is not None:
                    wait_seconds = min(wait_seconds, max(0.001, remaining))
                self._condition.wait(timeout=wait_seconds)

    def cooldown(self, api_key: str, model_name: str, seconds: Optional[float] = None) -> None:
        if seconds is None:
            seconds = scoped_value(self.config, "API_KEY_ERROR_COOLDOWN_SECONDS", self.provider_name, model_name, 20.0)
        delay = float(seconds)
        with self._condition:
            key = (api_key, model_name)
            self._cooldown_until[key] = max(self._cooldown_until[key], time.monotonic() + max(0.0, delay))

    def disable(self, api_key: str, reason: str) -> None:
        with self._condition:
            self._disabled[api_key] = reason

    def snapshot(self) -> Dict[str, Any]:
        with self._condition:
            now = time.monotonic()
            return {
                "provider": self.provider_name,
                "disabled_keys": {_mask_key(k): v for k, v in self._disabled.items()},
                "cooldowns": {
                    f"{_mask_key(key)}:{model}": round(max(0.0, until - now), 3)
                    for (key, model), until in self._cooldown_until.items() if until > now
                },
            }


def _format_api_log(provider: str, model: str, key: str, duration: float, attempt: int, max_attempts: int, status: str, prompt: str, response_text: str, config: Dict) -> str:
    """Formats a beautiful, multi-line string for console output."""
    trunc_len = config.get("API_RESPONSE_TRUNCATION_LENGTH", 70)
    
    # Safely truncate and remove newlines so it stays on one neat line
    in_trunc = (prompt[:trunc_len] + '...') if prompt and len(prompt) > trunc_len else str(prompt)
    in_trunc = in_trunc.replace('\n', ' ') 
    
    out_trunc = ""
    if response_text and status != "SUCCESS":
        # An error is printed in full, traceback included: cut to one line it
        # never said why a call failed.
        out_trunc = str(response_text).replace('\n', '\n          ')
    elif response_text:
        out_trunc = (response_text[:trunc_len] + '...') if len(response_text) > trunc_len else str(response_text)
        out_trunc = out_trunc.replace('\n', ' ')

    status_icon = "🟢" if status == "SUCCESS" else "🔴"

    log_str = f"⏱️ {duration:.2f}s | [{provider} | {model} | Key: {key}] | Att: {attempt}/{max_attempts} | {status_icon} {status}\n"
    log_str += f"    ↳ IN : \"{in_trunc}\"\n"
    log_str += f"    ↳ OUT: \"{out_trunc}\""
    return log_str


def quiet_successful_api_calls(config: Mapping[str, Any]) -> bool:
    """QUIET_SUCCESSFUL_API_CALLS (default True): successful calls go to the log file only."""
    return bool(config.get("QUIET_SUCCESSFUL_API_CALLS", True))


def with_success_count(message: str, config: Mapping[str, Any]) -> str:
    """Put a green line directly above a failed call (🔴): the successful calls since the previous one.

    Only while QUIET_SUCCESSFUL_API_CALLS is on: the successes are then off the
    console, and this line shows how many went through between two failures
    (from the start of the run for the first). Part of the same message, so
    another thread can never print in between.
    """
    if not quiet_successful_api_calls(config):
        return message
    count, first = console_output.take_successes_since_failure()
    since = "the run started" if first else "the previous failure"
    return f"🟢 Successful API calls since {since}: {count:,}\n{message}"


def _final_failure_report(label: str, caller: str, attempts: int, prompt: Optional[str],
                          response: APIResponse, config: Mapping[str, Any]) -> str:
    """Everything known about a call that failed for good, for the console.

    Printed once per call (not per retry), so a heavy run whose successful
    calls are quiet still shows every failure in full.
    """
    meta = response.get("request_meta") if isinstance(response.get("request_meta"), dict) else {}
    message = str(response.get("error_message") or response.get("text") or "No error message returned")
    details = response.get("error_details")
    lines = [
        f"[API ERROR] Final failure: {label}",
        f"    ↳ TYPE    : {response.get('error_type') or response.get('status')} (status {response.get('status')})",
        f"    ↳ WHERE   : {caller}",
        f"    ↳ ATTEMPTS: {attempts}" + (" (retries exhausted)" if response.get("retry_exhausted") else ""),
    ]
    if meta:
        lines.append("    ↳ REQUEST : " + ", ".join(f"{name}={value}" for name, value in meta.items()))
    lines.append("    ↳ ERROR   : " + message.replace("\n", "\n              "))
    if details is not None and str(details).strip() and str(details) != message:
        lines.append("    ↳ DETAILS : " + str(details).replace("\n", "\n              "))
    if prompt is not None:
        text = str(prompt)
        if not config.get("PRINT_FAILED_API_PROMPT_IN_FULL", True):
            limit = int(config.get("API_RESPONSE_TRUNCATION_LENGTH", 70))
            text = text[:limit] + ("..." if len(text) > limit else "")
        lines.append(f"    ↳ PROMPT ({len(str(prompt))} chars):\n" + text)
    return "\n".join(lines)


@dataclass(frozen=True)
class _PoolAttempt:
    """Set while a provider pool makes one attempt: the pool, not the call, retries."""
    pool: str
    attempt: int
    max_attempts: int


_pool_attempt: contextvars.ContextVar[Optional[_PoolAttempt]] = contextvars.ContextVar(
    "api_pool_attempt", default=None
)


def _max_attempts(config: Dict[str, Any], provider_name: Optional[str], model_name: Optional[str]) -> int:
    """MAX_API_RETRIES (total attempts, the first included) for this provider and model."""
    if not config.get("ENABLE_API_RETRY", False):
        return 1
    return max(1, int(scoped_value(config, "MAX_API_RETRIES", provider_name, model_name, 3)))


def _max_timeout_attempts(config: Dict[str, Any], provider_name: Optional[str], model_name: Optional[str]) -> Optional[int]:
    """API_MAX_TIMEOUT_ATTEMPTS: timed-out attempts after which one call fails for good (None or 0 = no cap).

    On Kaggle on 2026-12-18 one temperature-0 prompt timed out 75 times in a
    row (60 s each, 200 s apart) and held its batch, and so every save and
    upload, for ten hours until the session ended.
    """
    value = scoped_value(config, "API_MAX_TIMEOUT_ATTEMPTS", provider_name, model_name, None)
    return max(1, int(value)) if value else None


def _retry_delay(config: Dict[str, Any], provider_name: Optional[str], model_name: Optional[str]) -> float:
    return max(0.0, float(scoped_value(config, "API_RETRY_DELAY_SECONDS", provider_name, model_name, 20.0)))


def _is_retryable(error_type: Optional[str], config: Dict[str, Any]) -> bool:
    # A session deadline is a local stop signal, not a failed API call.
    if error_type == "SessionDeadline" or error_type in NON_RETRYABLE_ERROR_TYPES:
        return False
    if config.get("RETRY_ALL_API_ERRORS", True):
        return True
    return error_type in RETRYABLE_ERROR_TYPES


def _record_final_failure(response: APIResponse, provider_name: str, model_name: str, caller: str) -> APIResponse:
    # The batch coordinator fails a question whose call failed for good,
    # so the question is not saved as complete with this call missing.
    if response.get("error_type") not in REQUEST_OUTCOME_ERROR_TYPES:
        record_api_failure({
            "provider": provider_name,
            "model": model_name,
            "error_type": response.get("error_type") or response.get("status"),
            "error_message": _exception_line(response.get("error_message")),
            "caller": caller,
        })
    return response


def _deadline_error() -> APIResponse:
    return {
        "status": "ERROR",
        "text": None,
        "error_type": "SessionDeadline",
        "error_message": (
            "Distributed session API deadline reached; this question will be "
            "checkpointed as incomplete and retried by the same worker next session."
        ),
    }


def execute_with_retry(config: Dict[str, Any], provider_name: str, model_name: str, prompt: str, api_call_func: Callable[[], APIResponse]) -> APIResponse:
    """Retry logic that times the execution, respects pauses, and prints clean logs.

    MAX_API_RETRIES, API_RETRY_DELAY_SECONDS and API_MAX_TIMEOUT_ATTEMPTS may be
    set per provider and model (src/api_routing.py). Inside a provider pool's attempt the call is
    made once and returned as it is: the pool retries it, on another
    endpoint when one is free, and records the final failure itself.
    """
    caller_loc = _get_api_caller_location()
    pool_attempt = _pool_attempt.get()
    max_attempts = 1 if pool_attempt else _max_attempts(config, provider_name, model_name)
    max_timeouts = _max_timeout_attempts(config, provider_name, model_name)
    timeouts = 0
    log_provider = f"{pool_label(pool_attempt.pool)} → {provider_name}" if pool_attempt else provider_name
    last_response: Optional[APIResponse] = None

    def final(response: APIResponse) -> APIResponse:
        if pool_attempt:
            return response
        return _record_final_failure(response, provider_name, model_name, caller_loc)

    for attempt in range(1, max_attempts + 1):
        if api_deadline_due(config):
            return final(_deadline_error())

        # Wait out a scheduled break or this provider's error backoff first.
        global_pause_manager.wait_if_needed(config, provider_name)
        if api_deadline_due(config):
            return final(_deadline_error())

        # 1. Start the Timer
        start_time = time.monotonic()

        # 2. Make the API Call
        try:
            response = api_call_func()
        except Exception as error:
            response = {
                "status": "ERROR", "text": None,
                "error_type": type(error).__name__,
                "error_message": str(error), "error_details": repr(error),
            }

        # 3. Stop the Timer
        duration = time.monotonic() - start_time

        # 4. Extract data for logging
        status = response.get("status", "ERROR")
        key = response.get("request_meta", {}).get("key", "Local")
        response_text = response.get("text") or response.get("error_message", "No text returned")

        # Record success or failure for this provider's error backoff. A refused
        # batch stops the run, and pausing the provider would only delay that.
        # A call no key could take never reached the provider, so it is no sign
        # that the provider needs a rest (32,000 such refusals paused a Kaggle
        # run 2,135 times on 2026-11-02).
        is_success = (status == "SUCCESS")
        console_output.record_api_call(provider_name, model_name, duration, is_success)
        if response.get("error_type") not in ("BatchRefused", "ProactiveRateLimit"):
            global_pause_manager.record_result(is_success, config, provider_name)

        # 5. Format and print the beautiful log
        shown_attempt, shown_max = (pool_attempt.attempt, pool_attempt.max_attempts) if pool_attempt else (attempt, max_attempts)
        log_msg = _format_api_log(log_provider, model_name, key, duration, shown_attempt, shown_max, status, prompt, response_text, config)

        if is_success:
            # Quiet mode keeps the log in batch_execution.log, off the console.
            tprint(log_msg, level="DEBUG" if quiet_successful_api_calls(config) else "INFO")
            return response

        # If we reach here, it failed
        error_type = response.get("error_type") or status
        tprint(with_success_count(log_msg, config), level="WARNING")
        if pool_attempt:
            return response

        retryable = _is_retryable(error_type, config)
        if error_type in TIMEOUT_ERROR_TYPES:
            timeouts += 1
            if max_timeouts is not None and timeouts >= max_timeouts and attempt < max_attempts:
                retryable = False
                response["timeout_limit_reached"] = True
                response["error_message"] = (
                    f"{response.get('error_message') or error_type} "
                    f"[gave up: {timeouts} timed-out attempts, API_MAX_TIMEOUT_ATTEMPTS={max_timeouts}]"
                )
        if not retryable or attempt == max_attempts:
            response["retry_exhausted"] = attempt == max_attempts
            tprint(_final_failure_report(f"{provider_name} | {model_name}", caller_loc, attempt,
                                         prompt, response, config), level="ERROR")
            return final(response)

        # Wait before retrying
        retry_delay = _retry_delay(config, provider_name, model_name)
        remaining = remaining_api_seconds(config)
        if remaining is not None:
            if remaining <= 0:
                return final(_deadline_error())
            retry_delay = min(retry_delay, remaining)
        time.sleep(max(0.0, retry_delay))

        last_response = response

    final_resp = last_response or {"status": "ERROR", "text": None, "error_type": "RetryError", "error_message": "No API attempt made"}
    return final_resp


class _ConfigBindable:
    def for_config(self, config: Dict[str, Any]):
        """Use experiment options while sharing clients, quota and batch state."""
        bound = copy.copy(self)
        bound.config = config
        return bound


class _KeyedAPIManager(_ConfigBindable):
    provider_name = "remote"

    def __init__(self, api_keys: List[str], model_quotas: Dict[str, Any], config: Optional[Dict[str, Any]]) -> None:
        if not api_keys:
            raise ValueError("API keys list cannot be empty.")
        self.logger = logging.getLogger(__name__)
        self.api_keys_list = list(api_keys)
        self.model_quotas = model_quotas or {}
        self.config = config or {}
        self.print_details = self.config.get("PRINT_API_CALL_DETAILS", False)
        self.truncation_length = self.config.get("API_RESPONSE_TRUNCATION_LENGTH", 50)
        self.scheduler = RPMKeyScheduler(self.api_keys_list, self._get_quota_for_key, self.config, self.provider_name)

    def _get_quota_for_key(self, model_name: str, api_key: str) -> Dict[str, Any]:
        model_entry = self.model_quotas.get(model_name, self.model_quotas.get("default", {}))
        if isinstance(model_entry, dict):
            return model_entry
        if isinstance(model_entry, list):
            default: Dict[str, Any] = {}
            for quota in model_entry:
                target = quota.get("api_key")
                if target == api_key or (isinstance(target, (list, tuple, set)) and api_key in target):
                    return quota
                if target is None:
                    default = quota
            return default
        return {}

    def _request_meta(self, lease: KeyLease) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": lease.model_name,
            "key": _mask_key(lease.api_key),
            "rolling_requests": lease.rolling_requests,
            "daily_requests": lease.daily_requests,
            "query_idx": ctx_query_idx.get(),
            "batch_id": ctx_batch_id.get(),
        }

    def _print(self, message: str) -> None:
        if self.print_details:
            tprint(f"[API {self.provider_name}] {message}", level="DEBUG")


_MODEL_ROLE_SUFFIX = {
    "adaptation": "ADAPTATION",
    "final_solver": "FINAL_SOLVER",
    "solver": "FINAL_SOLVER",
    "evaluator": "EVALUATOR",
    "simplification": "SIMPLIFICATION",
}


SUPPORTED_API_PROVIDERS = frozenset({"gemini", "avalai", "openrouter", "kaggle", "ollama"})


def model_name_for(manager: Any, config: Dict[str, Any], role: str) -> str:
    """Resolve a role's model for any configured API provider.

    A provider pool returns its label ("pool:<name>"); each of its responses
    names the endpoint that served it in ``request_meta``.
    """
    if isinstance(manager, ProviderPool):
        return manager.label
    provider = getattr(manager, "provider_name", None)
    if provider not in SUPPORTED_API_PROVIDERS:
        raise TypeError(f"Unsupported API manager: {type(manager)}")
    suffix = _MODEL_ROLE_SUFFIX[role]
    prefix = provider.upper()
    model = config.get(f"{prefix}_MODEL_NAME_{suffix}")
    if role == "simplification" and not model:
        model = config.get(f"{prefix}_MODEL_NAME_ADAPTATION")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"{prefix}_MODEL_NAME_{suffix} must be configured.")
    return model


class GeminiAPIManager(_KeyedAPIManager):
    """Gemini manager upgraded to use the new google-genai SDK with Thinking support."""

    provider_name = "gemini"

    def __init__(self, api_keys: List[str], model_quotas: Dict[str, Any], global_delay_seconds: Union[float, Dict[str, float]] = 0, config: Optional[Dict[str, Any]] = None):
        super().__init__(api_keys, model_quotas, config)
        if "GLOBAL_API_CALL_DELAY_SECONDS" not in self.config:
            self.config["GLOBAL_API_CALL_DELAY_SECONDS"] = global_delay_seconds
        if genai is None:
            raise ImportError("GeminiAPIManager requires the 'google-genai' package. Run: pip install google-genai")
        
        self.timeout_seconds = _request_timeout(self.config, self.provider_name)
        self.clients = {
            key: genai.Client(
                api_key=key, 
                http_options={'timeout': int(self.timeout_seconds * 1000)}
            ) for key in self.api_keys_list
        }
        
    def _get_max_tokens(self, model_name: str, role: Optional[str] = None) -> Optional[int]:
        if model_name == self.config.get("GEMINI_MODEL_NAME_FINAL_SOLVER"):
            return self.config.get("DEFAULT_FINAL_SOLVER_MAX_TOKENS", 8192)
        elif model_name == self.config.get("GEMINI_MODEL_NAME_ADAPTATION"):
            return self.config.get("DEFAULT_ADAPTATION_MAX_TOKENS", 2048)
        elif model_name == self.config.get("GEMINI_MODEL_NAME_EVALUATOR"):
            return self.config.get("DEFAULT_EVALUATOR_MAX_TOKENS", 512)
        # A pool endpoint's model need not be a configured role model: use the role's limit.
        return {
            "final_solver": self.config.get("DEFAULT_FINAL_SOLVER_MAX_TOKENS"),
            "adaptation": self.config.get("DEFAULT_ADAPTATION_MAX_TOKENS"),
            "evaluator": self.config.get("DEFAULT_EVALUATOR_MAX_TOKENS"),
        }.get(role)

    def generate_content(self, prompt: str, model_name: str, temperature: Optional[float] = None, avalai_role: Optional[str] = None) -> APIResponse:
        self._print(f"request model={model_name} prompt={prompt[:self.truncation_length]!r}")

        def attempt() -> APIResponse:
            lease = self.scheduler.acquire(model_name)
            if lease is None:
                return {"status": "RATE_LIMITED", "text": None, "error_type": "ProactiveRateLimit", "error_message": f"No eligible Gemini key for {model_name}.", "error_details": self.scheduler.snapshot()}
            
            meta = self._request_meta(lease)
            config_kwargs = {}
            if temperature is not None:
                config_kwargs["temperature"] = temperature
                
            max_tokens = self._get_max_tokens(model_name, avalai_role)
            if max_tokens is not None:
                config_kwargs["max_output_tokens"] = max_tokens

            if self.config.get("GEMINI_ENABLE_THINKING", False):
                thinking_level_str = str(self.config.get("GEMINI_THINKING_LEVEL", "minimal")).lower()
                if thinking_level_str == "high":
                    t_level = types.ThinkingLevel.HIGH
                else:
                    t_level = types.ThinkingLevel.MINIMAL
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=t_level)

            gen_config = types.GenerateContentConfig(**config_kwargs)

            try:
                clean_model_name = model_name.replace("models/", "")
                client = self.clients[lease.api_key]
                with _call_slot(self.config, self.provider_name, model_name):
                    response = client.models.generate_content(
                        model=clean_model_name,
                        contents=prompt,
                        config=gen_config
                    )
                
                text = response.text
                if text:
                    self._print(f"success model={model_name} key={meta['key']}")
                    return {"status": "SUCCESS", "text": text, "error_type": None, "error_message": None, "error_details": None, "request_meta": meta}
                else:
                    return {"status": "BLOCKED", "text": None, "error_type": "Safety", "error_message": "Gemini returned no text (possibly blocked).", "error_details": None, "request_meta": meta}

            except APIError as error:
                status_code = error.code
                message = error.message

                if status_code == 429:
                    self.scheduler.cooldown(lease.api_key, model_name)
                    error_type, api_status = "ResourceExhausted", "RATE_LIMITED"
                elif status_code in (401, 403):
                    self.scheduler.disable(lease.api_key, f"HTTP {status_code}")
                    error_type, api_status = "AuthenticationError", "ERROR"
                elif status_code == 400:
                    error_type, api_status = "InvalidArgument", "ERROR"
                else:
                    self.scheduler.cooldown(lease.api_key, model_name)
                    error_type, api_status = ("APIConnectionError", "ERROR")
                    
                self._print(f"failure model={model_name} key={meta['key']} type={error_type}")
                return {"status": api_status, "text": None, "error_type": error_type, "error_message": message, "error_details": str(error), "request_meta": meta}
            
            except Exception as error:
                self.scheduler.cooldown(lease.api_key, model_name)
                self._print(f"failure model={model_name} key={meta['key']} type=UnknownError")
                return {"status": "ERROR", "text": None, "error_type": "UnknownError", "error_message": str(error), "error_details": repr(error), "request_meta": meta}

        return execute_with_retry(self.config, self.provider_name, model_name, prompt, attempt)

class AvalAIAPIManager(_KeyedAPIManager):
    provider_name = "avalai"

    def __init__(self, api_key_or_list: Union[str, List[str]], base_url: str, model_quotas: Dict[str, Any], global_delay_seconds: Union[float, Dict[str, float]] = 0, config: Optional[Dict[str, Any]] = None):
        if openai is None:
            raise ImportError("AvalAIAPIManager requires the optional 'openai' package.")
        keys = [api_key_or_list] if isinstance(api_key_or_list, str) else list(api_key_or_list)
        if not base_url:
            raise ValueError("base_url cannot be empty for AvalAIAPIManager.")
        super().__init__(keys, model_quotas, config)
        if "GLOBAL_API_CALL_DELAY_SECONDS" not in self.config:
            self.config["GLOBAL_API_CALL_DELAY_SECONDS"] = global_delay_seconds
        
        timeout_seconds = _request_timeout(self.config, self.provider_name)
        self.clients = {
            key: openai.OpenAI(
                api_key=key, 
                base_url=base_url,
                timeout=timeout_seconds 
            ) for key in self.api_keys_list
        }
        
    def generate_content(self, prompt: str, model_name: str, temperature: Optional[float] = None, avalai_role: Optional[str] = None) -> APIResponse:
        self._print(f"request model={model_name} prompt={prompt[:self.truncation_length]!r}")

        def attempt() -> APIResponse:
            lease = self.scheduler.acquire(model_name)
            if lease is None:
                return {"status": "RATE_LIMITED", "text": None, "error_type": "ProactiveRateLimit", "error_message": f"No eligible AvalAI key for {model_name}.", "error_details": self.scheduler.snapshot()}
            meta = self._request_meta(lease)
            try:
                kwargs = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature
                }
                role_effort_keys = {
                    "adaptation": "AVALAI_REASONING_EFFORT_ADAPTATION",
                    "final_solver": "AVALAI_REASONING_EFFORT_FINAL_SOLVER",
                    "evaluator": "AVALAI_REASONING_EFFORT_EVALUATOR",
                }
                role_effort_key = role_effort_keys.get(avalai_role)
                reasoning_effort = self.config.get(role_effort_key) if role_effort_key else None
                if reasoning_effort is None:
                    reasoning_effort = self.config.get("AVALAI_REASONING_EFFORT")
                if reasoning_effort:
                    kwargs["reasoning_effort"] = reasoning_effort
                
                enable_thinking = self.config.get("AVALAI_ENABLE_THINKING")
                if enable_thinking is None:
                    enable_thinking = self.config.get("AVALAI_CHAT_TEMPLATE_KWARGS_ENABLE_THINKING")
                if enable_thinking is not None:
                    kwargs["extra_body"] = {
                        "chat_template_kwargs": {
                            "enable_thinking": enable_thinking
                        }
                    }
                
                with _call_slot(self.config, self.provider_name, model_name):
                    completion = self.clients[lease.api_key].chat.completions.create(**kwargs)
                returned_model = getattr(completion, "model", None)
                if returned_model and returned_model != model_name:
                    self.logger.debug(f"Provider returned model '{returned_model}' instead of requested '{model_name}'. Proceeding.")
                choices = getattr(completion, "choices", [])
                text = choices[0].message.content if choices else None
                if not text:
                    return {"status": "BLOCKED", "text": None, "error_type": "NoChoices", "error_message": "Provider returned no completion choices.", "error_details": None, "request_meta": meta}
                self._print(f"success model={model_name} key={meta['key']}")
                return {"status": "SUCCESS", "text": text, "error_type": None, "error_message": None, "error_details": None, "request_meta": meta}
            except openai.RateLimitError as error:
                self.scheduler.cooldown(lease.api_key, model_name)
                return {"status": "RATE_LIMITED", "text": None, "error_type": "RateLimitError", "error_message": str(error), "error_details": repr(error), "request_meta": meta}
            except Exception as error:
                auth_errors = tuple(cls for cls in (getattr(openai, "AuthenticationError", None), getattr(openai, "PermissionDeniedError", None)) if cls)
                if auth_errors and isinstance(error, auth_errors):
                    self.scheduler.disable(lease.api_key, type(error).__name__)
                else:
                    self.scheduler.cooldown(lease.api_key, model_name)
                error_type = type(error).__name__
                return {"status": "ERROR", "text": None, "error_type": error_type, "error_message": str(error), "error_details": repr(error), "request_meta": meta}

        return execute_with_retry(self.config, self.provider_name, model_name, prompt, attempt)


class _BatchRefusalMemory:
    """Batch groups a provider will not serve, shared by every binding of a manager.

    While API_BATCH_FALLBACK_TO_DIRECT is off, a refused group's later calls
    fail at once with ``BatchRefused``, without another batch request, and the
    orchestrator stops the run before it saves the question
    (``api_batching.batch_refusals``): the resume would count its FAILURE log
    as done. With the fallback on, the group is sent directly, with one warning.
    """

    batch_label = "The provider"
    direct_note = ""  # What sending directly costs, for the fallback warning.

    def _init_batch_refusals(self) -> None:
        # Groups refused this session, with the reason and the fixes.
        self.batch_refused: Dict[Hashable, Tuple[str, List[str]]] = {}
        # Groups the fallback sends directly; each is announced once.
        self.batch_unsupported: set = set()
        # Refusal messages already printed in full (the call log truncates them).
        self.batch_refusals_printed: set = set()
        self._batch_unsupported_lock = threading.Lock()

    def _batch_subject(self, group: Hashable) -> str:
        return str(group)

    def _record_batch_refusal(self, group: Hashable, refusal: Tuple[str, List[str]]) -> None:
        with self._batch_unsupported_lock:
            self.batch_refused[group] = refusal

    def _mark_batch_unsupported(self, group: Hashable, reason: str) -> None:
        with self._batch_unsupported_lock:
            first_time = group not in self.batch_unsupported
            self.batch_unsupported.add(group)
        if first_time:
            tprint(
                f"[API BATCH {self.provider_name}] {self._batch_subject(group)} cannot be batched. "
                f"{reason} API_BATCH_FALLBACK_TO_DIRECT is on, so its calls are sent directly"
                f"{self.direct_note} for the rest of this session.",
                level="WARNING",
            )

    def _refuse_batch_call(self, group: Hashable, reason: str, fixes: List[str], batching: str) -> str:
        """Record one call that cannot be batched and return its error message.

        ``batching`` is the caller's ``api_batching.batching_setting``.
        """
        message = (
            f"{self.batch_label} cannot batch {self._batch_subject(group)}. {reason} "
            f"{batching} batches this model and API_BATCH_FALLBACK_TO_DIRECT is off, so every "
            "call for it fails. The run stops before saving the questions that made these "
            "calls, so a rerun redoes them. Apply one of these fixes first:\n"
            + "\n".join(f"  - {fix}" for fix in fixes)
        )
        batch_refusals.record(message)
        with self._batch_unsupported_lock:
            first_time = message not in self.batch_refusals_printed
            self.batch_refusals_printed.add(message)
        if first_time:
            tprint(f"[API BATCH {self.provider_name}] {message}", level="WARNING")
        return message

    def _refused_response(self, group: Hashable, refusal: Tuple[str, List[str]], batching: str) -> APIResponse:
        return {"status": "ERROR", "text": None, "error_type": "BatchRefused",
                "error_message": self._refuse_batch_call(group, *refusal, batching)}


# Fixes for a model a provider will not batch. An experiment's own switch
# replaces CONFIG's, which is easy to miss in a long notebook cell.
_SWITCH_NOTE = "an experiment's own API_BATCHING_ENABLED replaces CONFIG's"
_LEAVE_MODEL_OUT_OF_BATCHING = (
    "leave the model out of API_BATCHING_ENABLED, e.g. {'kaggle': True, 'openrouter': False} "
    f"({_SWITCH_NOTE})"
)
_CHOOSE_BATCH_MODEL = "choose a model listed at https://openrouter.ai/models?variant=batch"
_FALL_BACK_TO_DIRECT = (
    "set API_BATCH_FALLBACK_TO_DIRECT=True to send its calls directly at the standard price"
)


class OpenRouterAPIManager(_BatchRefusalMemory, _KeyedAPIManager):
    """OpenRouter chat completions with per-model endpoint preferences."""

    provider_name = "openrouter"
    batch_label = "OpenRouter"
    direct_note = " at the standard (non-batch) price"

    def __init__(self, api_key_or_list: Union[str, List[str]], model_quotas: Dict[str, Any], config: Optional[Dict[str, Any]] = None):
        if openai is None:
            raise ImportError("OpenRouterAPIManager requires the optional 'openai' package.")
        keys = [api_key_or_list] if isinstance(api_key_or_list, str) else list(api_key_or_list)
        if not keys or any(not isinstance(key, str) or not key.strip() or "YOUR_" in key.upper() for key in keys):
            raise ValueError("OPENROUTER_API_KEY must contain a usable key.")
        super().__init__(keys, model_quotas, config)
        base_url = self.config.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        if not base_url:
            raise ValueError("OPENROUTER_BASE_URL cannot be empty.")
        headers = {"X-OpenRouter-Metadata": "enabled"}
        if self.config.get("OPENROUTER_HTTP_REFERER"):
            headers["HTTP-Referer"] = self.config["OPENROUTER_HTTP_REFERER"]
        if self.config.get("OPENROUTER_APP_TITLE"):
            headers["X-OpenRouter-Title"] = self.config["OPENROUTER_APP_TITLE"]
        self.base_url = base_url.rstrip("/")
        self.headers = headers
        self.timeout_seconds = _request_timeout(self.config, self.provider_name)
        self.batcher = APIBatchDispatcher(self.provider_name, self._submit_batch)
        # Batch groups are (model, routing) pairs.
        self._init_batch_refusals()
        self.clients = {
            key: openai.OpenAI(
                api_key=key,
                base_url=base_url,
                timeout=_request_timeout(self.config, self.provider_name),
                default_headers=headers,
                max_retries=0,
            ) for key in self.api_keys_list
        }

    def _extra_body(self, model_name: str, role: Optional[str]) -> Dict[str, Any]:
        config = self.config
        model_routing = config.get("OPENROUTER_MODEL_ROUTING") or {}
        default_routing = config.get("OPENROUTER_PROVIDER_ROUTING") or {}
        model_fallbacks = config.get("OPENROUTER_MODEL_FALLBACKS") or {}
        if not isinstance(default_routing, dict) or not isinstance(model_routing, dict) or not isinstance(model_fallbacks, dict):
            raise ValueError("OpenRouter routing and fallback settings must be dictionaries.")
        provider = model_routing.get(model_name, default_routing)
        if not isinstance(provider, dict):
            raise ValueError(f"OpenRouter provider routing for {model_name!r} must be a dictionary.")
        body: Dict[str, Any] = {}
        if provider:
            body["provider"] = copy.deepcopy(provider)
        fallbacks = model_fallbacks.get(model_name)
        if fallbacks is not None:
            if not isinstance(fallbacks, list) or not all(isinstance(item, str) and item.strip() for item in fallbacks):
                raise ValueError(f"OpenRouter model fallbacks for {model_name!r} must be a list of model IDs.")
            if fallbacks:
                body["models"] = list(fallbacks)
        role_key = {
            "adaptation": "OPENROUTER_REASONING_EFFORT_ADAPTATION",
            "final_solver": "OPENROUTER_REASONING_EFFORT_FINAL_SOLVER",
            "evaluator": "OPENROUTER_REASONING_EFFORT_EVALUATOR",
        }.get(role)
        effort = config.get(role_key) if role_key else None
        if effort is None:
            effort = config.get("OPENROUTER_REASONING_EFFORT")
        if effort is not None:
            body["reasoning"] = {"effort": effort}
        return body

    def generate_content(self, prompt: str, model_name: str, temperature: Optional[float] = None, avalai_role: Optional[str] = None) -> APIResponse:
        self._print(f"request model={model_name} prompt={prompt[:self.truncation_length]!r}")
        extra_body = self._extra_body(model_name, avalai_role)

        def attempt() -> APIResponse:
            lease = self.scheduler.acquire(model_name)
            if lease is None:
                return {"status": "RATE_LIMITED", "text": None, "error_type": "ProactiveRateLimit", "error_message": f"No eligible OpenRouter key for {model_name}.", "error_details": self.scheduler.snapshot()}
            meta = self._request_meta(lease)
            meta["requested_model"] = model_name
            kwargs: Dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
            }
            if temperature is not None:
                kwargs["temperature"] = temperature
            if extra_body:
                kwargs["extra_body"] = extra_body
            try:
                with _call_slot(self.config, self.provider_name, model_name):
                    completion = self.clients[lease.api_key].chat.completions.create(**kwargs)
                meta["returned_model"] = getattr(completion, "model", None)
                router_meta = getattr(completion, "openrouter_metadata", None)
                if router_meta is None:
                    router_meta = (getattr(completion, "model_extra", None) or {}).get("openrouter_metadata")
                if hasattr(router_meta, "model_dump"):
                    router_meta = router_meta.model_dump()
                if isinstance(router_meta, dict) and router_meta:
                    endpoints = router_meta.get("endpoints") or {}
                    for endpoint in endpoints.get("available") or []:
                        if isinstance(endpoint, dict) and endpoint.get("selected"):
                            meta["routed_provider"] = endpoint.get("provider")
                            break
                choices = getattr(completion, "choices", [])
                content = choices[0].message.content if choices else None
                if not content:
                    return {"status": "BLOCKED", "text": None, "error_type": "NoChoices", "error_message": "OpenRouter returned no completion text.", "request_meta": meta}
                return {"status": "SUCCESS", "text": content, "error_type": None, "error_message": None, "request_meta": meta}
            except openai.RateLimitError as error:
                self.scheduler.cooldown(lease.api_key, model_name)
                return {"status": "RATE_LIMITED", "text": None, "error_type": "RateLimitError", "error_message": str(error), "request_meta": meta}
            except openai.APIStatusError as error:
                code = error.status_code
                if code in (401, 402, 403):
                    self.scheduler.disable(lease.api_key, f"HTTP {code}")
                elif code >= 500:
                    self.scheduler.cooldown(lease.api_key, model_name)
                error_type = {400: "InvalidArgument", 401: "AuthenticationError", 402: "PaymentRequired", 403: "PermissionDeniedError", 404: "InvalidModel", 422: "InvalidArgument"}.get(code, type(error).__name__)
                return {"status": "ERROR", "text": None, "error_type": error_type, "error_message": str(error), "request_meta": meta}
            except Exception as error:
                self.scheduler.cooldown(lease.api_key, model_name)
                return {"status": "ERROR", "text": None, "error_type": type(error).__name__, "error_message": str(error), "request_meta": meta}

        if batching_enabled(self.config, self.provider_name, model_name):
            batched = self._batched_attempt(prompt, model_name, temperature, extra_body, attempt)
            if isinstance(batched, dict):  # A call the Batch API cannot serve fails at once.
                return batched
            attempt = batched
        return execute_with_retry(self.config, self.provider_name, model_name, prompt, attempt)

    # --- Batch API (https://openrouter.ai/docs/batch-quickstart) ---
    # One batch has one model and one provider object; only provider.only and
    # provider.allow_fallbacks are accepted, and results come back inline once
    # the batch reaches a terminal status.

    _BATCH_PROVIDER_KEYS = frozenset({"only", "allow_fallbacks"})
    _BATCH_TERMINAL = frozenset({"completed", "failed", "expired", "cancelled"})

    def _batch_subject(self, group: Tuple[str, str]) -> str:
        model_name, routing = group
        return f"{model_name} with provider routing {routing}"

    @staticmethod
    def _batch_create_refusal(code: int, detail: Any, provider: Dict[str, Any]) -> Tuple[str, List[str]]:
        """Explain an HTTP 400/404 from POST /batches and list the fixes."""
        reason = f"POST /batches returned HTTP {code}: {str(detail).rstrip('.')}."
        fixes = [_LEAVE_MODEL_OUT_OF_BATCHING, _CHOOSE_BATCH_MODEL, _FALL_BACK_TO_DIRECT]
        if code == 400:
            return f"{reason} A 400 means the model has no batch endpoint, so no provider pin can help.", fixes
        if provider.get("only"):
            return (
                f"{reason} A 404 means the model has batch endpoints, but provider.only "
                f"{provider['only']} matches none of them.",
                ["pin a provider that serves the model's batch endpoint in provider.only "
                 "(OPENROUTER_MODEL_ROUTING or OPENROUTER_PROVIDER_ROUTING), or remove the pin",
                 *fixes],
            )
        return f"{reason} A 404 means OpenRouter found no batch endpoint for this model ID.", fixes

    def _batched_attempt(
        self, prompt: str, model_name: str, temperature: Optional[float],
        extra_body: Dict[str, Any], direct_attempt: Callable[[], APIResponse],
    ) -> Union[APIResponse, Callable[[], APIResponse]]:
        """Return the attempt that sends this call through a batch, or a final error."""
        provider = extra_body.get("provider") or {}
        group = (model_name, json.dumps(provider, sort_keys=True))
        fallback = fallback_to_direct(self.config)
        batching = batching_setting(self.config)
        unsupported = sorted(set(provider) - self._BATCH_PROVIDER_KEYS)
        if unsupported or extra_body.get("models"):
            rejected = (
                f"provider routing keys {unsupported}" if unsupported
                else f"OPENROUTER_MODEL_FALLBACKS for {model_name!r}"
            )
            refusal = (
                f"The Batch API does not accept {rejected}: a batch has one model, and its "
                "provider routing may use only 'only' and 'allow_fallbacks'.",
                ["route this model with only provider 'only'/'allow_fallbacks' and without "
                 "OPENROUTER_MODEL_FALLBACKS", _LEAVE_MODEL_OUT_OF_BATCHING, _FALL_BACK_TO_DIRECT],
            )
        else:
            refusal = self.batch_refused.get(group)  # OpenRouter refused this group earlier.
        if refusal is not None:
            if fallback:
                self._mark_batch_unsupported(group, refusal[0])
                return direct_attempt
            return self._refused_response(group, refusal, batching)
        body: Dict[str, Any] = {"messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            body["temperature"] = temperature
        if "reasoning" in extra_body:
            body["reasoning"] = extra_body["reasoning"]
        payload = {"model": model_name, "provider": provider, "body": body,
                   "fallback": fallback, "batching": batching}
        settings = BatchSettings.from_config(self.config)

        def attempt() -> APIResponse:
            # A retry after the group was refused: direct, or BatchRefused at submit.
            if fallback and group in self.batch_refused:
                return direct_attempt()
            response = self.batcher.call(payload, group, settings)
            if response.get("error_type") == "BatchUnsupported":
                return direct_attempt()
            return response

        return attempt

    def _batch_http(self, method: str, path: str, api_key: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Any]:
        import httpx  # Installed with the openai SDK.

        response = httpx.request(
            method, f"{self.base_url}{path}", json=payload, timeout=self.timeout_seconds,
            headers={**self.headers, "Authorization": f"Bearer {api_key}"},
        )
        try:
            data = response.json()
        except ValueError:
            data = {"error": {"message": response.text}}
        return response.status_code, data

    def _http_error_type(self, code: int, api_key: str, model_name: str) -> str:
        if code in (401, 402, 403):
            self.scheduler.disable(api_key, f"HTTP {code}")
        elif code == 429 or code >= 500:
            self.scheduler.cooldown(api_key, model_name)
        return {400: "InvalidArgument", 401: "AuthenticationError", 402: "PaymentRequired",
                403: "PermissionDeniedError", 404: "InvalidModel", 422: "InvalidArgument",
                429: "RateLimitError"}.get(code, "APIStatusError")

    def _submit_batch(self, items: List[BatchItem], settings: BatchSettings) -> List[APIResponse]:
        model_name = items[0].payload["model"]
        provider = items[0].payload["provider"]
        fallback = items[0].payload["fallback"]
        # This runs on the unbound manager, so the experiment's switch comes with the call.
        batching = items[0].payload["batching"]
        group = (model_name, json.dumps(provider, sort_keys=True))

        def fail_all(error_type: str, message: str, meta: Optional[Dict[str, Any]] = None) -> List[APIResponse]:
            status = "RATE_LIMITED" if error_type in ("RateLimitError", "ProactiveRateLimit") else "ERROR"
            return [{"status": status, "text": None, "error_type": error_type, "error_message": message,
                     "request_meta": dict(meta or {})} for _ in items]

        refusal = self.batch_refused.get(group)
        if refusal is not None:
            # Queued before OpenRouter refused this group: no further batch request.
            if fallback:
                return fail_all("BatchUnsupported", refusal[0])
            return fail_all("BatchRefused", self._refuse_batch_call(group, *refusal, batching))

        lease = self.scheduler.acquire(model_name)
        if lease is None:
            return fail_all("ProactiveRateLimit", f"No eligible OpenRouter key for {model_name}.")
        meta = self._request_meta(lease)
        meta["requested_model"] = model_name
        request: Dict[str, Any] = {"endpoint": "/v1/chat/completions", "model": model_name}
        if provider:
            request["provider"] = provider
        request["completion_window"] = "24h"
        # The API requires "requests" to be serialized last.
        request["requests"] = [
            {"custom_id": f"req-{position}", "body": item.payload["body"]}
            for position, item in enumerate(items)
        ]
        _pace_provider_call(self.config, self.provider_name, model_name)
        code, batch = self._batch_http("POST", "/batches", lease.api_key, request)
        if code >= 400 or not isinstance(batch, dict) or not batch.get("id"):
            message = (batch.get("error") or {}).get("message") if isinstance(batch, dict) else None
            if code in (400, 404):
                # Remembered either way: a later run of this session with the
                # fallback off must stop, not send this group directly.
                refusal = self._batch_create_refusal(code, message or batch, provider)
                self._record_batch_refusal(group, refusal)
                if fallback:
                    # Each caller now retries the same request directly; a real
                    # request error therefore still surfaces from that call.
                    self._mark_batch_unsupported(group, refusal[0])
                    return fail_all("BatchUnsupported", f"Batch create failed (HTTP {code}): {message or batch}", meta)
                return fail_all("BatchRefused", self._refuse_batch_call(group, *refusal, batching), meta)
            error_type = self._http_error_type(code, lease.api_key, model_name) if code >= 400 else "BatchError"
            return fail_all(error_type, f"Batch create failed (HTTP {code}): {message or batch}.", meta)
        batch_id = batch["id"]
        meta["openrouter_batch_id"] = batch_id
        tprint(f"[API BATCH openrouter] {batch_id}: {len(items)} request(s) for {model_name} submitted.", level="INFO")

        deadline = time.monotonic() + settings.timeout_seconds
        while batch.get("status") not in self._BATCH_TERMINAL:
            if api_deadline_due(self.config):
                return fail_all("SessionDeadline", f"Session API deadline reached while waiting for batch {batch_id}.", meta)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return fail_all(
                    "BatchTimeout",
                    f"Batch {batch_id} was not finished after {settings.timeout_seconds:.0f}s "
                    f"(last status {batch.get('status')!r}); OpenRouter may still complete and bill it.",
                    meta,
                )
            time.sleep(min(settings.poll_seconds, remaining))
            try:
                code, polled = self._batch_http("GET", f"/batches/{batch_id}", lease.api_key)
            except Exception as error:  # A failed poll is retried on the next tick.
                tprint(f"[API BATCH openrouter] {batch_id}: poll failed ({error!r}).", level="DEBUG")
                continue
            if code < 400 and isinstance(polled, dict):
                batch = polled
                tprint(f"[API BATCH openrouter] {batch_id}: {batch.get('status')} {batch.get('request_counts')}", level="DEBUG")

        if batch.get("status") != "completed":
            return fail_all("BatchError", f"Batch {batch_id} ended {batch.get('status')!r}: {batch.get('errors') or batch.get('error')}", meta)

        by_id = {result.get("custom_id"): result for result in batch.get("results") or []}
        responses: List[APIResponse] = []
        for position in range(len(items)):
            item_meta = dict(meta)
            result = by_id.get(f"req-{position}")
            response = (result or {}).get("response") or {}
            body = response.get("body") or {}
            if result is None or result.get("error") or response.get("status_code") != 200:
                code = response.get("status_code")
                error = (result or {}).get("error") or body.get("error") or {}
                error_type = (
                    self._http_error_type(code, lease.api_key, model_name)
                    if isinstance(code, int) and code >= 400 else "BatchItemError"
                )
                message = error.get("message") if isinstance(error, dict) else error
                responses.append({"status": "ERROR", "text": None, "error_type": error_type,
                                  "error_message": str(message or "Missing batch result."), "request_meta": item_meta})
                continue
            item_meta["returned_model"] = body.get("model")
            choices = body.get("choices") or []
            content = ((choices[0] if choices else {}).get("message") or {}).get("content")
            if not content:
                responses.append({"status": "BLOCKED", "text": None, "error_type": "NoChoices",
                                  "error_message": "OpenRouter returned no completion text.", "request_meta": item_meta})
            else:
                responses.append({"status": "SUCCESS", "text": content, "error_type": None,
                                  "error_message": None, "request_meta": item_meta})
        return responses


def bind_api_managers(api_managers: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Bind request settings (reasoning, routing, batching) to one experiment.

    Bound copies share clients, key schedulers and batch dispatchers with the
    original manager, so no shared state is mutated.
    """
    return {
        name: manager.for_config(config) if isinstance(manager, _ConfigBindable) else manager
        for name, manager in api_managers.items()
    }


def _kaggle_error_type(message: str) -> str:
    """Classify a Kaggle model-proxy failure from its exception name or traceback.

    The exception line decides first: the frames above it may name other errors.
    """
    for text in (_exception_line(message), message):
        for marker, error_type in (
            ("RateLimitError", "RateLimitError"),
            ("AuthenticationError", "AuthenticationError"),
            ("PermissionDeniedError", "PermissionDeniedError"),
            ("NotFoundError", "InvalidModel"),
            ("BadRequestError", "InvalidArgument"),
            ("UnprocessableEntityError", "InvalidArgument"),
            # openai.APITimeoutError, or joblib's TimeoutError for a whole batch:
            # retried, without cooling down the one shared proxy key.
            ("TimeoutError", "APITimeoutError"),
            ("APIConnectionError", "APIConnectionError"),
        ):
            if marker in text:
                return error_type
    return "UnknownError"


# task.evaluate raising one of these rejected the batch call itself (for
# example an SDK version with another signature): every batch fails the same way.
_KAGGLE_SDK_REJECTIONS = (TypeError, AttributeError, ValueError, NotImplementedError, ImportError)


# Values kaggle_benchmarks' ``llm.prompt(reasoning=...)`` forwards. Proxy
# models use its OpenAI-compatible actor, which sends the value as
# ``reasoning_effort`` to the Kaggle model proxy; the proxy maps it onto each
# backend (OpenAI reasoning effort, Anthropic extended thinking, Gemini
# thinking, where "none" means a thinking budget of 0). The library documents
# "none", "low", "medium" and "high" for every backend; "minimal", "xhigh" and
# "max" are OpenAI-only levels that some OpenAI models accept.
KAGGLE_REASONING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Sends no reasoning setting at all, so the model uses its own default.
KAGGLE_REASONING_MODEL_DEFAULT = "default"
KAGGLE_REASONING_ROLE_KEYS = {
    "adaptation": "KAGGLE_REASONING_EFFORT_ADAPTATION",
    "final_solver": "KAGGLE_REASONING_EFFORT_FINAL_SOLVER",
    "evaluator": "KAGGLE_REASONING_EFFORT_EVALUATOR",
}


def _kaggle_effort_value(value: Any, source: str) -> Any:
    """Normalize one configured effort; None means 'inherit from the next level'."""
    if value is None:
        return None
    effort = str(value).strip().lower()
    if effort == KAGGLE_REASONING_MODEL_DEFAULT or effort in KAGGLE_REASONING_LEVELS:
        return effort
    raise ValueError(
        f"{source}={value!r} is not a Kaggle reasoning effort; use one of "
        f"{', '.join(repr(level) for level in KAGGLE_REASONING_LEVELS)}, "
        f"{KAGGLE_REASONING_MODEL_DEFAULT!r} (send none, the model decides) or None (inherit)."
    )


def kaggle_reasoning_effort(config: Mapping[str, Any], model_name: Optional[str],
                            role: Optional[str]) -> Optional[str]:
    """The ``reasoning`` value for one Kaggle call, or None to send none.

    The first setting that is not None wins:
    1. ``KAGGLE_REASONING_EFFORT_BY_MODEL[model_name]``, then the longest
       provider-prefix key the model name starts with (e.g. ``"openai/"``);
    2. the role's ``KAGGLE_REASONING_EFFORT_<ROLE>``;
    3. ``KAGGLE_REASONING_EFFORT`` (default "none": no reasoning).
    The value ``"default"`` at any level sends no reasoning setting, so the
    model's own default applies (needed for models that reject "none").
    """
    by_model = config.get("KAGGLE_REASONING_EFFORT_BY_MODEL") or {}
    if not isinstance(by_model, Mapping):
        raise ValueError("KAGGLE_REASONING_EFFORT_BY_MODEL must be a dict of model name or prefix -> effort.")
    candidates = []
    if model_name is not None:
        if model_name in by_model:
            candidates.append((by_model[model_name], f"KAGGLE_REASONING_EFFORT_BY_MODEL[{model_name!r}]"))
        prefixes = sorted((key for key in by_model
                           if key != model_name and str(key).endswith("/") and model_name.startswith(str(key))),
                          key=len, reverse=True)
        candidates.extend((by_model[key], f"KAGGLE_REASONING_EFFORT_BY_MODEL[{key!r}]") for key in prefixes)
    role_key = KAGGLE_REASONING_ROLE_KEYS.get(role)
    if role_key:
        candidates.append((config.get(role_key), role_key))
    candidates.append((config.get("KAGGLE_REASONING_EFFORT"), "KAGGLE_REASONING_EFFORT"))
    for value, source in candidates:
        effort = _kaggle_effort_value(value, source)
        if effort is not None:
            return None if effort == KAGGLE_REASONING_MODEL_DEFAULT else effort
    return None


def validate_kaggle_reasoning(config: Mapping[str, Any]) -> None:
    """Fail fast on a malformed Kaggle reasoning setting (the run preflight calls this)."""
    by_model = config.get("KAGGLE_REASONING_EFFORT_BY_MODEL") or {}
    if not isinstance(by_model, Mapping):
        raise ValueError("KAGGLE_REASONING_EFFORT_BY_MODEL must be a dict of model name or prefix -> effort.")
    for key, value in by_model.items():
        _kaggle_effort_value(value, f"KAGGLE_REASONING_EFFORT_BY_MODEL[{key!r}]")
    for key in ("KAGGLE_REASONING_EFFORT", *KAGGLE_REASONING_ROLE_KEYS.values()):
        _kaggle_effort_value(config.get(key), key)


class KaggleBenchmarksAPIManager(_BatchRefusalMemory, _KeyedAPIManager):
    """Kaggle Benchmarks model proxy (``kaggle_benchmarks``), free within the notebook quota.

    Direct calls use ``llm.prompt`` inside an isolated chat: outside a task the
    library shares one global chat, so concurrent prompts would overwrite each
    other.  Batched calls run one ``task.evaluate`` over a DataFrame of
    prompts; every row is its own task run with its own chat.
    The proxy has no per-user keys, so one pseudo-key carries the RPM quota.

    With KAGGLE_PROXY_USE_API_TOKEN the proxy key is minted from a Kaggle API
    token (src/kaggle_proxy_auth.py) instead of coming from a Benchmark Task
    notebook, so the provider also works in a normal notebook or off Kaggle.
    That key is short-lived: model clients are rebuilt after every new key.
    """

    provider_name = "kaggle"
    batch_label = "Kaggle"
    _PROXY_KEY = "model-proxy"

    def __init__(self, model_quotas: Dict[str, Any], config: Optional[Dict[str, Any]] = None):
        self.proxy_credentials: Optional[KaggleProxyCredentials] = None
        if api_token_enabled(config or {}):
            # Before the import: kaggle_benchmarks reads the proxy settings when imported.
            self.proxy_credentials = KaggleProxyCredentials.from_config(config or {})
            self.proxy_credentials.ensure_fresh()
            print(self.proxy_credentials.describe())
        try:
            import kaggle_benchmarks as kbench
        except ImportError as error:
            raise ImportError(
                "KaggleBenchmarksAPIManager requires the 'kaggle-benchmarks' package "
                "(preinstalled in Kaggle notebooks; otherwise: pip install kaggle-benchmarks)."
            ) from error
        if not kbench.kaggle.is_configured():
            raise RuntimeError(
                "The Kaggle model proxy is not configured (MODEL_PROXY_URL and "
                "MODEL_PROXY_API_KEY are missing). Run inside a Kaggle notebook with "
                "benchmark models available, or authenticate with 'kaggle benchmarks auth'."
            )
        super().__init__([self._PROXY_KEY], model_quotas, config)
        self.kbench = kbench
        self.timeout_seconds = _request_timeout(self.config, self.provider_name)
        # model name -> (proxy key generation, client); shared by bound copies.
        self._llms: Dict[str, Tuple[int, Any]] = {}
        self._llm_lock = threading.Lock()
        self._row_task = None
        self.batcher = APIBatchDispatcher(self.provider_name, self._submit_batch)
        # Batch groups are model names.
        self._init_batch_refusals()

    def _llm(self, model_name: str) -> Any:
        return self._llm_with_generation(model_name)[1]

    def _llm_with_generation(self, model_name: str) -> Tuple[int, Any]:
        """The model's client and the proxy key generation it was built with.

        Without API-token keys the generation is always 0 and a client is
        built once. With them, a new key (about to expire, or rejected) makes
        every model's client be rebuilt with it.
        """
        generation = self.proxy_credentials.ensure_fresh() if self.proxy_credentials else 0
        with self._llm_lock:
            cached = self._llms.get(model_name)
            if cached is None or cached[0] != generation:
                # kbench.llms was built at import, possibly with another key.
                llm = None if self.proxy_credentials else self.kbench.llms.get(model_name)
                if llm is None:
                    llm = self.kbench.kaggle.load_model(model_name)
                cached = (generation, self._bound_requests(llm))
                self._llms[model_name] = cached
            return cached

    def _bound_requests(self, llm: Any) -> Any:
        """Give the SDK's OpenAI client API_REQUEST_TIMEOUT_SECONDS and no retries of its own.

        kaggle_benchmarks builds its proxy client with the OpenAI defaults:
        600 s per request and two silent retries. One stuck request then held
        its question, and in a batch every question waiting on that batch, for
        up to half an hour without a log line. Bounded, it fails like any other
        call, is logged, and execute_with_retry retries it. Only OpenAI-API
        actors have such a client; others keep the SDK's own settings.
        """
        client = getattr(llm, "client", None)
        with_options = getattr(client, "with_options", None)
        if callable(with_options):
            llm.client = with_options(timeout=self.timeout_seconds, max_retries=0)
        return llm

    def _prompt_options(self, temperature: Optional[float], role: Optional[str],
                        model_name: Optional[str] = None) -> Dict[str, Any]:
        # The library currently drops temperature for proxy models; it is sent
        # anyway so it takes effect as soon as the proxy supports it.
        options: Dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        effort = kaggle_reasoning_effort(self.config, model_name, role)
        if effort is not None:
            options["reasoning"] = effort
        return options

    def _failure(self, message: str, meta: Dict[str, Any], model_name: str,
                 generation: Optional[int] = None) -> APIResponse:
        error_type = _kaggle_error_type(message)
        denied = error_type in ("AuthenticationError", "PermissionDeniedError")
        if denied and self.proxy_credentials is not None:
            # A minted key expired or was revoked: the retry gets a new one.
            # Only one per generation, however many calls failed on that key.
            self.proxy_credentials.invalidate(generation)
        if denied:
            # Every call shares the one proxy pseudo-key, so disabling it for a
            # denied request failed every later call of the session: a 403 on
            # 1 of 10 batch rows (the other 9 succeeded) left 32,052 calls
            # without quota on Kaggle on 2026-11-02. The request is retried
            # instead; a proxy that denies everything exhausts the retries.
            error_type = f"Proxy{error_type}"
        elif error_type in ("RateLimitError", "UnknownError"):
            self.scheduler.cooldown(self._PROXY_KEY, model_name)
        status = "RATE_LIMITED" if error_type == "RateLimitError" else "ERROR"
        # The whole message is kept, led by its exception line.
        summary = _exception_line(message)
        error_message = message
        if summary and not error_message.startswith(summary):
            error_message = f"{summary}\n{error_message}"
        return {"status": status, "text": None, "error_type": error_type,
                "error_message": error_message, "request_meta": meta}

    def generate_content(self, prompt: str, model_name: str, temperature: Optional[float] = None, avalai_role: Optional[str] = None) -> APIResponse:
        self._print(f"request model={model_name} prompt={prompt[:self.truncation_length]!r}")
        options = self._prompt_options(temperature, avalai_role, model_name)

        def attempt() -> APIResponse:
            lease = self.scheduler.acquire(model_name)
            if lease is None:
                return {"status": "RATE_LIMITED", "text": None, "error_type": "ProactiveRateLimit", "error_message": f"No eligible Kaggle proxy quota for {model_name}.", "error_details": self.scheduler.snapshot()}
            meta = self._request_meta(lease)
            generation = None
            try:
                generation, llm = self._llm_with_generation(model_name)
                with _call_slot(self.config, self.provider_name, model_name), \
                        self.kbench.chats.new("analogical-math-rag", orphan=True):
                    text = llm.prompt(prompt, **options)
            except Exception as error:
                return self._failure(f"{type(error).__name__}: {error}", meta, model_name, generation)
            if not text:
                return {"status": "BLOCKED", "text": None, "error_type": "NoChoices", "error_message": "Kaggle model proxy returned no text.", "request_meta": meta}
            return {"status": "SUCCESS", "text": text, "error_type": None, "error_message": None, "request_meta": meta}

        if batching_enabled(self.config, self.provider_name, model_name):
            fallback = fallback_to_direct(self.config)
            batching = batching_setting(self.config)
            refusal = self.batch_refused.get(model_name)
            if refusal is None:
                payload = {
                    "model": model_name, "prompt": prompt, "options": options,
                    "n_jobs": max(1, int(self.config.get("API_BATCH_KAGGLE_N_JOBS", 5))),
                    "fallback": fallback, "batching": batching,
                }
                settings = BatchSettings.from_config(self.config)

                def batched_attempt() -> APIResponse:
                    # A retry after the SDK rejected batching: direct, or BatchRefused at submit.
                    if fallback and model_name in self.batch_refused:
                        return attempt()
                    response = self.batcher.call(payload, model_name, settings)
                    if response.get("error_type") == "BatchUnsupported":
                        return attempt()
                    return response

                return execute_with_retry(self.config, self.provider_name, model_name, prompt, batched_attempt)
            if not fallback:
                return self._refused_response(model_name, refusal, batching)
            self._mark_batch_unsupported(model_name, refusal[0])
        return execute_with_retry(self.config, self.provider_name, model_name, prompt, attempt)

    def _get_row_task(self) -> Any:
        with self._llm_lock:
            if self._row_task is None:
                def prompt_row(llm, prompt, options):
                    return {"text": llm.prompt(prompt, **json.loads(options))}

                # kbench infers the result type from the real annotation object;
                # this module's postponed annotations would only give a string.
                prompt_row.__annotations__ = {"return": dict}
                self._row_task = self.kbench.task(
                    name="analogical_math_rag_prompt", store_task=False, store_run=False
                )(prompt_row)
            return self._row_task

    def _submit_batch(self, items: List[BatchItem], settings: BatchSettings) -> List[APIResponse]:
        import pandas as pd

        model_name = items[0].payload["model"]
        fallback = items[0].payload["fallback"]
        # This runs on the unbound manager, so the experiment's switch comes with the call.
        batching = items[0].payload["batching"]

        def fail_all(error_type: str, message: str) -> List[APIResponse]:
            return [{"status": "ERROR", "text": None, "error_type": error_type,
                     "error_message": message} for _ in items]

        refusal = self.batch_refused.get(model_name)
        if refusal is not None:  # Queued before the SDK rejected batching for this model.
            if fallback:
                return fail_all("BatchUnsupported", refusal[0])
            return fail_all("BatchRefused", self._refuse_batch_call(model_name, *refusal, batching))

        responses: List[Optional[APIResponse]] = [None] * len(items)
        metas: List[Dict[str, Any]] = [{} for _ in items]
        runnable: List[int] = []
        for position in range(len(items)):
            # Every row is a real model call, so each one takes quota.
            lease = self.scheduler.acquire(model_name)
            if lease is None:
                responses[position] = {"status": "RATE_LIMITED", "text": None, "error_type": "ProactiveRateLimit",
                                       "error_message": f"No eligible Kaggle proxy quota for {model_name}."}
                continue
            metas[position] = self._request_meta(lease)
            runnable.append(position)
        generation: Optional[int] = None

        def fail_runnable(error: Exception) -> List[APIResponse]:
            """Fail the rows that got quota the way a direct call would fail."""
            message = f"{type(error).__name__}: {error}"
            return [self._failure(message, metas[position], model_name, generation) if position in runnable
                    else response for position, response in enumerate(responses)]

        if runnable:
            frame = pd.DataFrame({
                "prompt": [items[position].payload["prompt"] for position in runnable],
                # JSON keeps None and per-row options intact through pandas.
                "options": [json.dumps(items[position].payload["options"]) for position in runnable],
            })
            try:
                generation, llm = self._llm_with_generation(model_name)
            except Exception as error:  # An unknown model fails direct calls too.
                return fail_runnable(error)
            _pace_provider_call(self.config, self.provider_name, model_name)
            # A row is one request, which the client timeout normally ends. This
            # also stops a reply that keeps trickling in, which that timeout
            # cannot; joblib applies it only when more than one job runs.
            row_timeout = min(settings.timeout_seconds, 2 * self.timeout_seconds)
            try:
                runs = self._get_row_task().evaluate(
                    llm=[llm],
                    evaluation_data=frame,
                    n_jobs=min(items[0].payload["n_jobs"], len(runnable)),
                    timeout=row_timeout,
                    on_failure="continue",
                    remove_run_files=True,
                )
                # evaluate() passes each row's DataFrame index as the run's param_id.
                by_row = {int(run.param_id): run for run in runs if run.param_id is not None}
            except _KAGGLE_SDK_REJECTIONS as error:
                refusal = (
                    f"kaggle_benchmarks rejected the batch call: task.evaluate raised "
                    f"{type(error).__name__}: {str(error).rstrip('.')}.",
                    ["leave the model out of API_BATCHING_ENABLED, e.g. {'kaggle': False, "
                     f"'openrouter': False}} ({_SWITCH_NOTE})",
                     "set API_BATCH_FALLBACK_TO_DIRECT=True to send its calls directly",
                     "upgrade the SDK in the notebook: pip install -U kaggle-benchmarks"],
                )
                self._record_batch_refusal(model_name, refusal)
                if fallback:
                    self._mark_batch_unsupported(model_name, refusal[0])
                    return fail_all("BatchUnsupported", refusal[0])
                return fail_all("BatchRefused", self._refuse_batch_call(model_name, *refusal, batching))
            except Exception as error:  # e.g. a proxy outage or a timeout
                return fail_runnable(error)
            for row, position in enumerate(runnable):
                run = by_row.get(row)
                meta = metas[position]
                result = getattr(run, "result", None)
                if run is None or str(getattr(run, "status", "")) != "success" or not isinstance(result, dict):
                    message = getattr(run, "error_message", None) or "Kaggle task run produced no result."
                    responses[position] = self._failure(str(message), meta, model_name, generation)
                elif not result.get("text"):
                    responses[position] = {"status": "BLOCKED", "text": None, "error_type": "NoChoices",
                                           "error_message": "Kaggle model proxy returned no text.", "request_meta": meta}
                else:
                    responses[position] = {"status": "SUCCESS", "text": result["text"], "error_type": None,
                                           "error_message": None, "request_meta": meta}
        return responses


class OllamaAPIManager(_ConfigBindable):
    """Local manager retaining the same response contract (no API-key scheduler)."""

    provider_name = "ollama"

    def __init__(self, config: Dict[str, Any]):
        if ollama is None:
            raise ImportError("OllamaAPIManager requires the optional 'ollama' package.")
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.print_details = config.get("PRINT_API_CALL_DETAILS", False)
        self.truncation_length = config.get("API_RESPONSE_TRUNCATION_LENGTH", 50)
        self.client = ollama.Client(host=config.get("OLLAMA_BASE_URL", "http://localhost:11434"))
        
        max_concurrent = config.get("OLLAMA_MAX_CONCURRENT", 1) 
        self.semaphore = threading.Semaphore(max_concurrent)

    def generate_content(self, prompt: str, model_name: str, temperature: Optional[float] = None, avalai_role: Optional[str] = None) -> APIResponse:
        def attempt() -> APIResponse:
            with self.semaphore:
                try:
                    options: Dict[str, Any] = {}
                    if temperature is not None:
                        options["temperature"] = temperature
                    if self.config.get("OLLAMA_THINK_MODE"):
                        options["think"] = self.config["OLLAMA_THINK_MODE"]
                    with _call_slot(self.config, "ollama", model_name):
                        response = self.client.generate(model=model_name, prompt=prompt, options=options)
                    return {"status": "SUCCESS", "text": response["response"], "error_type": None, "error_message": None, "error_details": None}
                except ollama.ResponseError as error:
                    return {"status": "ERROR", "text": None, "error_type": "OllamaResponseError", "error_message": str(error), "error_details": repr(error)}
                except Exception as error:
                    return {"status": "ERROR", "text": None, "error_type": "OllamaConnectionError", "error_message": str(error), "error_details": repr(error)}

        return execute_with_retry(self.config, "ollama", model_name, prompt, attempt)


class ProviderPool(_ConfigBindable):
    """A role served by several (provider, model) endpoints (API_PROVIDER_POOLS).

    A pool stands in ``api_managers`` under its own name, so a role selects it
    like a provider: ``API_PROVIDER_EVALUATOR="judges"``. Every call goes to
    one endpoint through that provider's own manager, so the endpoint keeps
    its provider's keys, RPM quota, call gap, concurrency limit, error
    backoff and batching. Calls to different providers therefore never wait
    for each other.

    Routing:
      * ``"spread"`` (default): the endpoint with the fewest calls in flight
        per weight; calls made one after another rotate by weight.
      * ``"failover"``: the first listed endpoint takes every call; the next
        one is used only while the earlier ones are failing.

    The pool runs the retries: a failed attempt is retried at once on another
    endpoint that is not failing, and on a failing one only after its
    API_RETRY_DELAY_SECONDS. Each endpoint gets up to its MAX_API_RETRIES
    attempts per call; an error that cannot succeed on retry (a refused key,
    an unknown model, a blocked prompt) retires that endpoint for the call
    only. A question fails only when every endpoint failed. The pool's
    definition is read from the bound experiment configuration on each call.
    """

    provider_name = "pool"

    def __init__(self, name: str, managers: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> None:
        self.name = name
        self.label = pool_label(name)
        self.managers = managers  # The shared provider name -> manager dict.
        self.config = config or {}
        # Shared by every binding of this pool, keyed by endpoint label.
        self._lock = threading.Lock()
        self._in_flight: Dict[str, int] = defaultdict(int)
        self._served: Dict[str, float] = defaultdict(float)
        self._failing_until: Dict[str, float] = defaultdict(float)

    def spec(self) -> PoolSpec:
        if not is_pool(self.config, self.name):
            raise ValueError(
                f"Experiment {self.config.get('experiment_name', 'unnamed_experiment')!r} selects "
                f"{self.name!r}, which its API_PROVIDER_POOLS does not define."
            )
        return pool_spec(self.config, self.name)

    def _member(self, endpoint: PoolEndpoint) -> Any:
        manager = self.managers.get(endpoint.provider)
        if manager is None or isinstance(manager, ProviderPool):
            raise ValueError(
                f"{self.label} lists {endpoint.label}, but no '{endpoint.provider}' API manager "
                f"is initialized (initialized: {sorted(self.managers)})."
            )
        return manager.for_config(self.config) if isinstance(manager, _ConfigBindable) else manager

    def _pick(
        self, spec: PoolSpec, budgets: Dict[PoolEndpoint, int], failures: Dict[PoolEndpoint, int],
    ) -> Optional[Tuple[PoolEndpoint, float]]:
        """Reserve the next endpoint; return it and how long it is still failing/paused.

        Ready endpoints come first, and among them those this call has failed
        on least; a failing or paused one is waited for only when no endpoint
        is ready.
        """
        with self._lock:
            now = time.monotonic()
            best = None
            for position, endpoint in enumerate(spec.endpoints):
                if budgets[endpoint] <= 0:
                    continue
                wait = max(self._failing_until[endpoint.label] - now,
                           global_pause_manager.pause_remaining(endpoint.provider, now), 0.0)
                if wait > 0:
                    rank = (1, failures[endpoint], wait, position)
                elif spec.routing == "failover":
                    rank = (0, failures[endpoint], position)
                else:
                    weight = endpoint.weight
                    rank = (0, failures[endpoint], self._in_flight[endpoint.label] / weight,
                            self._served[endpoint.label] / weight, position)
                if best is None or rank < best[0]:
                    best = (rank, endpoint, wait)
            if best is None:
                return None
            _, endpoint, wait = best
            self._in_flight[endpoint.label] += 1
            self._served[endpoint.label] += 1
            return endpoint, wait

    def _release(self, endpoint: PoolEndpoint, succeeded: bool) -> None:
        with self._lock:
            self._in_flight[endpoint.label] -= 1
            if succeeded:
                self._failing_until.pop(endpoint.label, None)
            else:
                self._failing_until[endpoint.label] = time.monotonic() + _retry_delay(
                    self.config, endpoint.provider, endpoint.model
                )

    def generate_content(self, prompt: str, model_name: Optional[str] = None, temperature: Optional[float] = None, avalai_role: Optional[str] = None) -> APIResponse:
        """Send through one endpoint; ``model_name`` is this pool's label and is not used."""
        caller_loc = _get_api_caller_location()
        spec = self.spec()
        budgets = {endpoint: _max_attempts(self.config, endpoint.provider, endpoint.model) for endpoint in spec.endpoints}
        max_attempts = sum(budgets.values())
        failures: Dict[PoolEndpoint, int] = defaultdict(int)
        attempt = 0
        last: Optional[APIResponse] = None
        last_endpoint = spec.endpoints[0]

        def finish(response: APIResponse, endpoint: PoolEndpoint) -> APIResponse:
            tprint(_final_failure_report(f"{self.label} (last endpoint {endpoint.provider} | {endpoint.model})",
                                         caller_loc, attempt, prompt, response, self.config), level="ERROR")
            return _record_final_failure(response, endpoint.provider, endpoint.model, caller_loc)

        while True:
            if api_deadline_due(self.config):
                return finish(_deadline_error(), last_endpoint)
            picked = self._pick(spec, budgets, failures)
            if picked is None:
                break
            endpoint, wait = picked
            succeeded = False
            try:
                remaining = remaining_api_seconds(self.config)
                if remaining is not None:
                    wait = min(wait, max(0.0, remaining))
                if wait > 0:
                    time.sleep(wait)
                attempt += 1
                budgets[endpoint] -= 1
                token = _pool_attempt.set(_PoolAttempt(self.name, attempt, max_attempts))
                try:
                    # A failed attempt here is not the call's final failure.
                    with track_api_failures():
                        response = self._member(endpoint).generate_content(
                            prompt, endpoint.model, temperature, avalai_role=avalai_role
                        )
                finally:
                    _pool_attempt.reset(token)
                succeeded = response.get("status") == "SUCCESS"
            finally:
                self._release(endpoint, succeeded)
            meta = response.get("request_meta")
            if not isinstance(meta, dict):
                meta = response["request_meta"] = {}
            meta.setdefault("provider", endpoint.provider)
            meta.setdefault("model", endpoint.model)
            meta["pool"] = self.name
            if succeeded:
                return response
            last, last_endpoint = response, endpoint
            failures[endpoint] += 1
            error_type = response.get("error_type") or response.get("status")
            if error_type in ("SessionDeadline", "BatchRefused"):
                return finish(response, endpoint)  # Retrying elsewhere cannot help.
            if not _is_retryable(error_type, self.config):
                budgets[endpoint] = 0  # This endpoint cannot serve this call.

        response = last or {"status": "ERROR", "text": None, "error_type": "RetryError",
                            "error_message": f"{self.label} has no endpoint to call."}
        response["retry_exhausted"] = True
        return finish(response, last_endpoint)


def attach_provider_pools(
    api_managers: Dict[str, Any],
    global_config: Dict[str, Any],
    experiment_configs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Add a ProviderPool to ``api_managers`` for every pool a role selects.

    Validates each used pool and checks that a manager exists for each of its
    providers. The dict is changed in place (and returned), so every later
    lookup by pool name finds the pool. Calling it again is harmless.
    """
    providers = SUPPORTED_API_PROVIDERS
    for overrides in experiment_configs or [{}]:
        config = {**global_config, **overrides}
        name = config.get("experiment_name", "unnamed_experiment")
        try:
            specs = validate_provider_pools(config, providers)
        except ValueError as error:
            raise ValueError(f"Experiment {name!r}: {error}") from None
        for spec in specs:
            existing = api_managers.get(spec.name)
            if existing is not None and not isinstance(existing, ProviderPool):
                raise ValueError(f"Pool {spec.name!r} has the name of an initialized API manager.")
            missing = sorted({endpoint.provider for endpoint in spec.endpoints
                              if isinstance(api_managers.get(endpoint.provider), (type(None), ProviderPool))})
            if missing:
                raise ValueError(
                    f"Experiment {name!r}: pool {spec.name!r} uses provider(s) {missing} that have "
                    f"no API manager (initialized: {sorted(k for k, v in api_managers.items() if not isinstance(v, ProviderPool))}). "
                    "Create a manager for every provider a pool lists."
                )
            if existing is None:
                api_managers[spec.name] = ProviderPool(spec.name, api_managers, global_config)
    return api_managers
