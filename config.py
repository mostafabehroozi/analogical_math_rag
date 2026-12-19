import os
import time

# --- 1. Core Directory Structure ---
# Determine the project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DATA_BASE = os.path.join(PROJECT_ROOT, "local_data")

BASE_OUTPUT_DIR = os.path.join(LOCAL_DATA_BASE, "outputs")
DATA_DIR = os.path.join(LOCAL_DATA_BASE, "data")
OUTPUTS_DIR = os.path.join(BASE_OUTPUT_DIR, "outputs")
LOGS_DIR = os.path.join(BASE_OUTPUT_DIR, "logs")
EMBEDDINGS_DIR = os.path.join(BASE_OUTPUT_DIR, "embeddings")
RESULTS_DIR = os.path.join(BASE_OUTPUT_DIR, "results")

CONFIG = {
    #  Benchmark Selection
    # Test sets: "numina_hard", "math500", "gsm8k", "aime25", "aime26", "minerva_math" (272 MIT OCW
    # problems) and "olympiadbench" (the 674 text-only English math competition problems, OE_TO_maths_en_COMP).
    # Layer-1 training sets: "gsm8k_train" (7,473), "math_train" (7,500), "aime22", "aime23",
    # "aime24" (30 each; they can also be used as test sets). NuminaMath holds copies of all
    # training sets; the duplicate guard below keeps a target from retrieving its own copy.
    "TARGET_BENCHMARK": "numina_hard",
    # Optional ordered combined selection. A non-empty list overrides the
    # scalar setting and intentionally ignores BENCHMARK_MAX_QUESTIONS.
    "TARGET_BENCHMARKS": [],
    "BENCHMARK_MAX_QUESTIONS": None, # Put a number like 10 here if you want to do a quick test
    # How much of each benchmark to use, picked at random (default: all of it), e.g.
    # {"gsm8k_train": 0.15, "math_train": 200, "numina_hard": "50%"}: a share in (0, 1],
    # a count, a "15%" string or "all". The same settings always pick the same questions.
    # Or exactly the rows of a list: a JSON file of row ids (local path, or a Hugging Face
    # ".../resolve/<revision>/<file>.json" URL) or the list itself, run in its order, e.g.
    # {"gsm8k_train": "layer1_gpt-6-luna_gsm8k_train_n1200_....json"} (layer1_selection/README.md).
    # Not for numina_hard: its rows come from HARD_QUESTIONS_INDICES_PATH.
    "BENCHMARK_SAMPLE": {},
    "BENCHMARK_SAMPLE_SEED": 42,
    # The picked questions (dataset row ids, question sha1s, and which ones may retrieve
    # their copies) are written here; default <RESULTS_DIR>/target_selection.json.
    "TARGET_SELECTION_PATH": None,  # Will be computed by rebuild_derived_paths()

    # Duplicate guard (src/duplicate_guard.py): for the benchmarks listed (None = the five
    # training sets above) a retrieved row must not be a reworded copy of the target question
    # (word 1-2-gram binary cosine >= DUPLICATE_GUARD_TEXT_THRESHOLD; 0.55 is calibrated in
    # reports/duplicate_guard_calibration.md). Copies with the same text key are already
    # blocked by the corpus filter. Add test benchmarks here to guard them too (e.g. math500,
    # which has ~25 visible copies of its own questions).
    "DUPLICATE_GUARD_ENABLED": True,
    "DUPLICATE_GUARD_BENCHMARKS": None,
    "DUPLICATE_GUARD_TEXT_THRESHOLD": 0.55,
    # Optional cosine rule. None (default) = off; "test_set_max" = the measured per-family
    # thresholds (the highest top-1 cosine of GSM8K test / MATH500 / AIME 2025-26 once their
    # copies are removed); or {"math": 0.99, "aime24": None} (benchmark or family name).
    # Off by default: with Bert it caught no copy the text test missed.
    "DUPLICATE_GUARD_COSINE_THRESHOLDS": None,
    # This share of each guarded benchmark's questions keeps its copies retrievable, so
    # later training also sees questions whose copy is in the pool (0 = guard every one).
    # One number for every guarded benchmark, or {benchmark: share}: a guarded benchmark the
    # dict does not name keeps 0, e.g. {"numina_hard": 0.03, "gsm8k_train": 0.03,
    # "math_train": 0.03} with the test sets also in DUPLICATE_GUARD_BENCHMARKS.
    "DUPLICATE_GUARD_KEEP_FRACTION": 0.03,
    # Execution Mode
    "OFFLINE_MODE": True,  # Set to False for Kaggle/online execution
    
    # Logging & Control
    "PRINT_API_CALL_DETAILS": True,
    # Heavy runs: successful API calls are not printed (they still go to
    # LOGS_DIR/batch_execution.log). Retries print a warning line, and a call
    # that fails for good prints a full report: type, caller, provider/model/key,
    # attempts, the whole error and the whole prompt. False prints every call.
    # Warnings, errors, progress bars and API timing always print.
    "QUIET_SUCCESSFUL_API_CALLS": True,
    "PRINT_FAILED_API_PROMPT_IN_FULL": True,  # False: the failure report cuts the prompt to API_RESPONSE_TRUNCATION_LENGTH.
    # In a notebook (Kaggle/Jupyter), clear the running cell once it holds
    # MAX_LINES printed lines or MAX_CHARS characters, whichever comes first
    # (0 turns that limit off). Checked after every finished question; the
    # progress bar, the failed questions so far and the API timing are printed
    # again right after a clear.
    "AUTO_CLEAR_CELL_OUTPUT": True,
    "AUTO_CLEAR_CELL_OUTPUT_MAX_LINES": 3000,
    "AUTO_CLEAR_CELL_OUTPUT_MAX_CHARS": 1_500_000,
    # RESULTS_DIR/printing.txt: every warning and error (failed API attempts,
    # final failure reports with prompt, failed questions), never successful
    # calls. Synced to Hugging Face with the results. None = on while
    # AUTO_CLEAR_CELL_OUTPUT is on; True/False forces it.
    "PRINTING_LOG_ENABLED": None,
    "PRINTING_LOG_MAX_MB": 100,  # Stops writing (with one console warning) past this size.
    # Average seconds of a successful API call per provider/model, over the
    # last API_TIMING_WINDOW calls and over all calls. Printed after every
    # committed batch, after a clear, and every API_TIMING_PRINT_EVERY_CALLS
    # successful calls in non-batch runs (0 = only those two).
    "API_TIMING_WINDOW": 50,
    "API_TIMING_PRINT_EVERY_CALLS": 100,
    # Per-provider / per-model limits. Each setting marked [scoped] takes a
    # plain number, which applies to every provider (each provider counted on
    # its own, so two providers never wait for each other), or a dict that
    # refines it; the most specific entry wins:
    #   5.0                                              every provider
    #   {"gemini": 5.0, "kaggle": 0.0, "default": 1.0}   per provider, rest 1.0
    #   {"openrouter": {"default": 1.0, "openai/gpt-4o-mini": 3.0}}
    #                                                    per model of a provider
    # A model with its own entry is limited on its own; a provider's other
    # models share the provider's limit. [scoped/provider] settings accept
    # provider entries only. Unknown provider names stop the run before it starts.
    "ENABLE_API_RETRY": True,
    "MAX_API_RETRIES": 200,  # [scoped] Maximum total attempts per API call, including the first.
    "API_RETRY_DELAY_SECONDS": 20.0,  # [scoped]
    "RETRY_ALL_API_ERRORS": True,  # Retry API failures except terminal request/auth/payment errors and local deadlines.
    "API_RESPONSE_TRUNCATION_LENGTH": 70,
    # Batch execution is intentionally opt-in until quotas are configured and
    # the existing experiment has been validated with a small batch.
    # Question-level parallelism. Applies to the standard Layer 1/2 pipeline,
    # Core Simplification phases, and Merging dataset construction.
    "BATCH_PROCESSING_ENABLED": False,
    "BATCH_SIZE": 5,
    "BATCH_MAX_WORKERS": 5,
    "BATCH_FAILURE_POLICY": "halt_after_failed_batch",
    "BATCH_WRITE_JOURNALS": True,
    "BATCH_WATCHDOG_MINUTES": 10.0,  # No question of a batch finished this long: print every thread's stack (0 = off)
    "HF_SYNC_INTERVAL_BATCHES": 1,
    # Independent Kaggle workers.  Disabled keeps the original single-process
    # paths, resume rules, Layer 2 behavior, and Hugging Face sync unchanged.
    # For one distributed run, every notebook must use the same RUN_ID and
    # WORKER_COUNT, with a distinct WORKER_ID in [0, WORKER_COUNT).
    "DISTRIBUTED_EXECUTION_ENABLED": False,
    "DISTRIBUTED_FINALIZER_MODE": False,
    # Finalizer only (fits Kaggle's ~19 GiB working disk / ~30 GB RAM). True:
    # before downloading, delete local copies it never reads (this run's local
    # worker folders, an earlier local merge's outputs, other distributed runs'
    # local folders - all on the Hub) and, after the manifest check, the
    # re-downloadable corpus embedding .npy. Shards are always merged one
    # worker at a time; the embedding matrix always leaves RAM.
    "DISTRIBUTED_FINALIZER_FREE_DISK": True,
    # Finalizer only. True: a restarted finalizer reuses the published merge
    # when the manifest and every worker's status.json are unchanged, instead
    # of downloading and merging every shard again. False forces a re-merge.
    "DISTRIBUTED_FINALIZER_REUSE_MERGE": True,
    # AvalAI adaptation/solver/evaluator model names are runtime provenance and
    # may change during resume. Enable this legacy bridge only when applying the
    # compatibility patch to a pre-patch run whose code fingerprint also changed.
    "DISTRIBUTED_ALLOW_MODEL_ROTATION": False,
    # Resume an existing run ID even though the worker execution code changed
    # since the manifest was created (for example a bug fix between Kaggle
    # sessions). Edits outside the worker's import closure (fine-tuning tools,
    # tests, reports) never need this. The accepted change is recorded as
    # provenance in worker status and run logs; the manifest is never rewritten.
    "DISTRIBUTED_ALLOW_WORKER_CODE_CHANGE": False,
    # One notebook works through every worker of the run, 0, 1, 2, ... in turn,
    # instead of only DISTRIBUTED_WORKER_ID: it restores each worker from
    # Hugging Face, resumes it, uploads its final checkpoint, deletes its local
    # files and frees its memory, then moves on. Workers already COMPLETE on the
    # Hub are skipped; no new worker starts after the soft session limit. Rerun
    # with the same run id to continue. Never run it while another notebook
    # runs one of these worker ids.
    "DISTRIBUTED_SEQUENTIAL_ALL_WORKERS": False,
    # Which workers that sequential mode handles: None = all of them, or
    # [first, last] with both included, e.g. [5, 9] runs workers 5, 6, 7, 8, 9.
    # Only used when DISTRIBUTED_SEQUENTIAL_ALL_WORKERS is True.
    "DISTRIBUTED_SEQUENTIAL_WORKER_RANGE": None,
    "DISTRIBUTED_RUN_ID": None,
    "DISTRIBUTED_WORKER_COUNT": 5,
    "DISTRIBUTED_WORKER_ID": 0,
    "DISTRIBUTED_SESSION_STOP_NEW_BATCH_HOURS": 11.0,
    "DISTRIBUTED_SESSION_API_DEADLINE_HOURS": 11.75,
    # Captured when config.py is imported near notebook startup, so model/data
    # setup time also counts against Kaggle's 12-hour lifetime.
    "DISTRIBUTED_SESSION_ORIGIN_MONOTONIC": time.monotonic(),
    "DISTRIBUTED_CONTINUE_AFTER_FAILED_BATCH": True,
    "DISTRIBUTED_HF_REVISION": "main",
    "DISTRIBUTED_HF_SYNC_MAX_RETRIES": 5,
    "DISTRIBUTED_HF_SYNC_RETRY_BASE_SECONDS": 2.0,
    # In-question parallelism, including repeated solve/evaluate attempts in
    # Core Simplification and independent calls in Merging workflows. Pipeline
    # steps use one bounded pool, so the normal combined ceiling is roughly
    # min(BATCH_SIZE, BATCH_MAX_WORKERS) * QUESTION_PARALLEL_MAX_WORKERS
    # API-task chains.
    "QUESTION_PARALLEL_API_ENABLED": False,  # Master switch: Set to True to enable parallel API calls inside a question's steps
    "QUESTION_PARALLEL_MAX_WORKERS": 3,      # Max number of concurrent API calls allowed per step (e.g., batches of 3)
    # Provider batch API (OpenRouter and Kaggle Benchmarks; other providers
    # ignore it). Off sends every call directly. On, the calls that question
    # workers and in-question pools make at the same time are collected and
    # submitted together; each caller still gets its own response and retries.
    # At most BATCH_MAX_WORKERS * QUESTION_PARALLEL_MAX_WORKERS calls are
    # outstanding at once, so raise those settings to fill larger batches.
    # True/False for every model of both providers; a list such as ["kaggle"]
    # for those providers only; or per provider and model, e.g.
    # {"kaggle": True, "openrouter": ["openai/gpt-4o-mini"]}. Anything not
    # selected is sent directly. An experiment's own API_BATCHING_ENABLED
    # replaces this value for that experiment; run_experiments prints the
    # setting each experiment uses and rejects unknown provider names.
    "API_BATCHING_ENABLED": False,
    # When a provider refuses to batch a model (OpenRouter: HTTP 400/404 on
    # batch create, or routing the Batch API rejects; Kaggle: the SDK rejects
    # task.evaluate), send that model's calls directly for the rest of the
    # session. Off, the run stops with BatchRefusedError before saving the
    # question. Direct OpenRouter calls are billed at the standard price, not
    # the batch discount.
    "API_BATCH_FALLBACK_TO_DIRECT": False,
    "API_BATCH_MAX_SIZE": 20,               # Requests per submitted batch
    "API_BATCH_COLLECT_SECONDS": 2.0,       # How long the first queued request waits for others
    "API_BATCH_MAX_CONCURRENT_BATCHES": 2,  # Batches in flight per provider (fixed when the first batch starts)
    "API_BATCH_POLL_SECONDS": 10.0,         # OpenRouter batch status polling interval
    "API_BATCH_TIMEOUT_SECONDS": 1800.0,    # A batch still unfinished after this fails its requests (they retry)
    "API_BATCH_KAGGLE_N_JOBS": 5,           # Concurrent workers inside one Kaggle Benchmarks batch
    "API_KEY_ERROR_COOLDOWN_SECONDS": 20.0,  # [scoped]
    "API_REQUEST_TIMEOUT_SECONDS": 60.0,    # [scoped/provider] Per request (Kaggle proxy too); a Kaggle batch row gets at most twice this
    "API_MAX_TIMEOUT_ATTEMPTS": None,       # [scoped] One call fails for good after this many timed-out attempts (None = only MAX_API_RETRIES caps it)
    # Error backoff is per provider: N consecutive errors from one provider
    # pause that provider's new calls only.
    "GLOBAL_CONSECUTIVE_ERROR_LIMIT": 1,            # [scoped/provider] N: Number of consecutive errors to trigger a pause (0 to disable)
    "GLOBAL_CONSECUTIVE_ERROR_PAUSE_SECONDS": 10.0,  # [scoped/provider] M: Seconds that provider pauses when the limit is reached
    "GLOBAL_PERIODIC_PAUSE_INTERVAL_MINUTES": 30.0,  # X: Pause every API call every X minutes (0 to disable)
    "GLOBAL_PERIODIC_PAUSE_DURATION_SECONDS": 10.0,  # Y: Seconds to sleep during the break
    "ENABLE_MIN_TIME_BETWEEN_API_CALLS": True,      # Master switch: Set to True to enforce minimum time between calls
    "MIN_TIME_BETWEEN_API_CALLS_SECONDS": 0.5,       # Floor under every GLOBAL_API_CALL_DELAY_SECONDS gap
    # [scoped] Requests in flight at once per provider (or per model with its
    # own entry). None or 0 = no limit. Provider batches are governed by
    # API_BATCH_MAX_CONCURRENT_BATCHES instead.
    "API_MAX_CONCURRENT_CALLS": None,
    # Global cap on provider API calls in flight at once, summed over every
    # provider and model in this process (src/api_call_limits.py). One call is
    # one request to the provider: a direct request, or one provider batch
    # submission, which counts once however many prompts it carries. Applies on
    # top of API_MAX_CONCURRENT_CALLS. Meant mostly for Gemini, works for all.
    "API_CONCURRENCY_LIMIT_ENABLED": False,
    "API_CONCURRENCY_LIMIT_MAX_CALLS": 10,  # Used only while the switch above is True
    # After every N finished provider API calls (a batch = one call), print one
    # "⏱️ [API CALL TIME]" line with the min / mean / max seconds of those N
    # calls. 0 = off.
    "API_CALL_DURATION_STATS_EVERY": 1000,
    "BASE_OUTPUT_DIR": BASE_OUTPUT_DIR,
    "DATA_DIR": DATA_DIR,
    "LOGS_DIR": LOGS_DIR,
    "OUTPUTS_DIR": OUTPUTS_DIR,
    "RESULTS_DIR": RESULTS_DIR,
    "EMBEDDINGS_DIR": EMBEDDINGS_DIR,

    # API Provider Selection. Each role names a provider, or a pool below.
    "API_PROVIDER_ADAPTATION": "gemini",
    "API_PROVIDER_SOLVER": "gemini",
    "API_PROVIDER_EVALUATOR": "gemini",
    "API_PROVIDER_SIMPLIFICATION": "gemini",
    # Provider pools: one role served by several (provider, model) endpoints.
    # Select a pool by name, e.g. "API_PROVIDER_EVALUATOR": "judges". Each call
    # goes to one endpoint through its provider's own manager (keys, quotas,
    # gaps, batching); a failed attempt is retried on another endpoint first.
    # routing "spread" (default) balances calls by weight and calls in flight;
    # "failover" uses the first endpoint and the next only while it fails.
    # A pool may also be the bare endpoint list. Logs name the pool as the
    # model ("pool:judges"); each response's request_meta names the endpoint.
    #   "judges": {"routing": "spread", "endpoints": [
    #       {"provider": "gemini", "model": "models/gemma-3-27b-it"},
    #       {"provider": "openrouter", "model": "openai/gpt-4o-mini", "weight": 2},
    #   ]},
    "API_PROVIDER_POOLS": {},

    # Gemini API Settings
    "GEMINI_API_KEYS": [
    ],

    "GEMINI_ENABLE_THINKING": True,          # Set to True to enable the thinking feature
    "GEMINI_THINKING_LEVEL": "minimal",       # Options: "minimal" or "high"

    "GEMINI_MODEL_QUOTAS": {
        "models/gemma-3-27b-it": [{"api_key": None, "rpm": 30, "rpd": 1000}],
    },
    # [scoped] Minimum time between outgoing calls to each provider (0 disables
    # this delay), e.g. {"openrouter": {"default": 5.0, "author/model": 1.0}}.
    "GLOBAL_API_CALL_DELAY_SECONDS": {"gemini": 5.0, "avalai": 5.0, "openrouter": 5.0, "kaggle": 0.0, "ollama": 0.0},

    "GEMINI_MODEL_NAME_ADAPTATION": "models/gemma-3-27b-it",
    "GEMINI_MODEL_NAME_FINAL_SOLVER": "models/gemma-3-27b-it",
    "GEMINI_MODEL_NAME_EVALUATOR": "models/gemma-3-27b-it",
    "GEMINI_MODEL_NAME_SIMPLIFICATION": "models/gemma-3-27b-it",

    # --- AvalAI (OpenAI-Compatible) API Settings ---
    "AVALAI_API_KEY": "YOUR_AVALAI_API_KEY_HERE",
    # "AVALAI_BASE_URL": "https://api.avalai.ir/v1",
    "AVALAI_BASE_URL": "https://api.avalapis.ir/v1",
    # Per-model rate-limit settings. Use a dict for all keys, or a list of quota dicts
    # with optional api_key for per-key customization.
    "AVALAI_MODEL_QUOTAS": {
        "default": {"rpm": 30}
    },
    "AVALAI_MODEL_NAME_ADAPTATION": "openai.gpt-oss-20b-1:0",
    "AVALAI_MODEL_NAME_FINAL_SOLVER": "openai.gpt-oss-20b-1:0",
    "AVALAI_MODEL_NAME_EVALUATOR": "openai.gpt-oss-20b-1:0",
    "AVALAI_MODEL_NAME_SIMPLIFICATION": "openai.gpt-oss-20b-1:0",
    "AVALAI_REASONING_EFFORT": None,  # Options: "low", "medium", "high" (if supported)
    # Optional per-role overrides. None inherits AVALAI_REASONING_EFFORT and is
    # canonically omitted from distributed manifests; explicit values remain
    # protected scientific configuration.
    "AVALAI_REASONING_EFFORT_ADAPTATION": None,
    "AVALAI_REASONING_EFFORT_FINAL_SOLVER": None,
    "AVALAI_REASONING_EFFORT_EVALUATOR": None,
    "AVALAI_ENABLE_THINKING": None,  # Options: None (default), True, False (controls chat_template_kwargs enable_thinking in extra_body)

    # OpenRouter is opt-in. Set its model names when selecting it for a role.
    "OPENROUTER_API_KEY": "",
    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
    "OPENROUTER_HTTP_REFERER": None,  # Optional app attribution
    "OPENROUTER_APP_TITLE": None,
    "OPENROUTER_MODEL_QUOTAS": {"default": {"rpm": 60}},
    "OPENROUTER_MODEL_NAME_ADAPTATION": None,
    "OPENROUTER_MODEL_NAME_FINAL_SOLVER": None,
    "OPENROUTER_MODEL_NAME_EVALUATOR": None,
    "OPENROUTER_MODEL_NAME_SIMPLIFICATION": None,
    "OPENROUTER_REASONING_EFFORT": None,
    "OPENROUTER_REASONING_EFFORT_ADAPTATION": None,
    "OPENROUTER_REASONING_EFFORT_FINAL_SOLVER": None,
    "OPENROUTER_REASONING_EFFORT_EVALUATOR": None,
    # Provider objects are passed directly to OpenRouter. Model entries replace
    # the default object; experiments may override these dictionaries.
    "OPENROUTER_PROVIDER_ROUTING": {},
    "OPENROUTER_MODEL_ROUTING": {},
    "OPENROUTER_MODEL_FALLBACKS": {},

    # Kaggle Benchmarks model proxy ("kaggle" provider), through the
    # kaggle-benchmarks package; calls are billed to the account's free Model
    # Proxy budget. Model names are kbench.llms keys such as
    # "google/gemini-2.5-flash".
    # Where the proxy key comes from:
    #   False: from the Kaggle Benchmark Task notebook itself (it sets
    #          MODEL_PROXY_URL / MODEL_PROXY_API_KEY); nothing else works.
    #   True:  minted from a Kaggle API token (src/kaggle_proxy_auth.py), so a
    #          normal Kaggle notebook, a laptop or a server works too. The key
    #          is short-lived and renewed automatically. Kaggle limits such
    #          keys to its local-development model list; a model outside it is
    #          refused (InvalidModel / PermissionDenied).
    "KAGGLE_PROXY_USE_API_TOKEN": False,
    # The Kaggle API token (https://www.kaggle.com/settings/api), or a path to
    # a file holding it. Leave "" to look in turn at the KAGGLE_API_TOKEN
    # environment variable, a Kaggle Secret named KAGGLE_API_TOKEN,
    # ~/.kaggle/access_token and ~/.kaggle/kaggle.json. Prefer the Secret:
    # a token written here is saved with the notebook.
    "KAGGLE_API_TOKEN": "",
    # Renew the proxy key when it has less than this many seconds left.
    "KAGGLE_PROXY_TOKEN_REFRESH_SECONDS": 300,
    "KAGGLE_MODEL_NAME_ADAPTATION": None,
    "KAGGLE_MODEL_NAME_FINAL_SOLVER": None,
    "KAGGLE_MODEL_NAME_EVALUATOR": None,
    "KAGGLE_MODEL_NAME_SIMPLIFICATION": None,
    "KAGGLE_MODEL_QUOTAS": {"default": {"rpm": 60}},
    # Reasoning effort sent with every Kaggle call (llm.prompt(reasoning=...)).
    # The proxy maps it onto the model's backend: OpenAI reasoning_effort,
    # Anthropic extended thinking, Gemini thinking ("none" = budget 0).
    # Options: "none" (no reasoning), "low", "medium", "high" for every backend;
    # "minimal", "xhigh", "max" for OpenAI models that accept them;
    # "default" or None = send nothing, the model's own default applies.
    # Note: the kaggle-benchmarks library currently drops temperature for proxy models.
    "KAGGLE_REASONING_EFFORT": "none",
    # Per-role overrides; None inherits KAGGLE_REASONING_EFFORT (so every role
    # runs with "none" by default).
    "KAGGLE_REASONING_EFFORT_ADAPTATION": None,
    "KAGGLE_REASONING_EFFORT_FINAL_SOLVER": None,
    "KAGGLE_REASONING_EFFORT_EVALUATOR": None,
    # Per-model overrides, which win over the role and global settings. A key is
    # a full model name or a provider prefix ending in "/", e.g.
    # {"openai/gpt-6-luna": "none", "anthropic/": "low", "openai/o3": "default"}.
    # Models that reject "none" (older OpenAI o-series/GPT-5, Gemini 2.5 Pro)
    # need "default" or a level here.
    "KAGGLE_REASONING_EFFORT_BY_MODEL": {},

    # Ollama (Local LLM) Settings
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
    "OLLAMA_THINK_MODE" : "low" ,
    "OLLAMA_MODEL_NAME_ADAPTATION": "gpt-oss:20b",
    "OLLAMA_MODEL_NAME_FINAL_SOLVER": "gpt-oss:20b",
    "OLLAMA_MODEL_NAME_EVALUATOR": "gpt-oss:20b",
    "OLLAMA_MODEL_NAME_SIMPLIFICATION": "llama3:8b",

    # Generic LLM Generation Settings
    "DEFAULT_ADAPTATION_TEMPERATURE": 0.0,
    "DEFAULT_FINAL_SOLVER_TEMPERATURE": 1.0,
    "DEFAULT_PASS_N_SOLVER_TEMPERATURE": 1.0,
    "DEFAULT_EVALUATOR_TEMPERATURE": 0.0,
    "DEFAULT_SIMPLIFICATION_TEMPERATURE": 0.3,

    "DEFAULT_ADAPTATION_MAX_TOKENS": 10000,
    "DEFAULT_FINAL_SOLVER_MAX_TOKENS": 10000,
    "DEFAULT_EVALUATOR_MAX_TOKENS": 10000,

    # File Paths & Data
    # === HuggingFace Paths (used when downloading) ===
    "EMBEDDING_MODEL_PATH_HF": 'math-similarity/Bert-MLM_arXiv-MP-class_zbMath',
    "EXEMPLAR_CORPUS_NAME_HF": "AI-MO/NuminaMath-CoT",
    
    # === Local Paths (used when running offline) ===
    "EMBEDDING_MODEL_PATH": 'math-similarity/Bert-MLM_arXiv-MP-class_zbMath',  # Will be updated in notebook
    "EXEMPLAR_CORPUS_NAME": "AI-MO/NuminaMath-CoT",  # Will be updated in notebook
    "LOCAL_EMBEDDING_MODEL_PATH": None,  # Will be computed by rebuild_derived_paths()
    "LOCAL_EXEMPLAR_CORPUS_PATH": None,  # Will be computed by rebuild_derived_paths()
    "USE_LOCAL_MODEL": False,  # Set to True to load from disk instead of downloading
    
    "HARD_QUESTIONS_INDICES_PATH": None,  # Will be computed by rebuild_derived_paths()
    "EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH": None,  # Will be computed by rebuild_derived_paths()

    # === Exemplar corpus: the retrieval pool and the source of numina_hard targets ===
    # "NuminaMath-CoT" (the original) or "NuminaMath-1.5". rebuild_derived_paths() points
    # the corpus names and the embedding file at it; the NuminaMath-1.5 embedding file is
    # downloaded from Hugging Face when it is missing (src/corpus_filter.py).
    "EXEMPLAR_CORPUS": "NuminaMath-CoT",
    # The model behind the corpus embedding file; queries are embedded with the same model.
    # "Bert-MLM_arXiv-MP-class_zbMath" (the original, 768 dims) or "MathLeap-Qwen-8B"
    # (4096 dims, NuminaMath-1.5 only; the 8B model needs about 16 GB of RAM or GPU memory).
    # rebuild_derived_paths() sets EMBEDDING_MODEL_PATH(_HF) and the embedding file from it.
    "EXEMPLAR_EMBEDDING_MODEL": "Bert-MLM_arXiv-MP-class_zbMath",
    # Benchmark questions (numina_hard, math500, gsm8k, aime25, aime26, minerva_math, olympiadbench and the
    # training sets) embedded once on a
    # GPU and saved per model (src/query_embeddings.py). Retrieval then never embeds them
    # here; the model is only loaded for a text without a saved vector. The folder
    # (default <EMBEDDINGS_DIR>/benchmark_embeddings/<model>) is downloaded if missing.
    "BENCHMARK_EMBEDDINGS_ENABLED": False,
    "BENCHMARK_EMBEDDINGS_DIR": None,
    # Synthetic and duplicate rows are hidden from retrieval, numina_hard targets,
    # hard-question selection and every other corpus reader. Row indices never change.
    "CORPUS_FILTER_ENABLED": True,
    # NuminaMath-1.5: its `synthetic` column; NuminaMath-CoT: orca_math, synthetic_amc, synthetic_math.
    "CORPUS_FILTER_EXCLUDE_SYNTHETIC": True,
    # Keep one row per group of copies, and never retrieve a copy of the target question.
    "CORPUS_FILTER_EXCLUDE_DUPLICATES": True,
    # "ignore_numbers": the same problem with other numbers is a copy; "normalized_text": numbers must match too.
    "CORPUS_FILTER_DUPLICATE_MATCH": "ignore_numbers",

    "ADVANCED_RAG_FULL_LOG_PATH": None,  # Will be computed by rebuild_derived_paths()
    "ADVANCED_RAG_EVALUATION_RESULTS_PATH": None,  # Will be computed by rebuild_derived_paths()

    # Pipeline Control Flags
    "USE_RETRIEVAL": True,
    "DEFER_SOLVE_STEP": False,
    "TOP_N_CANDIDATES_RETRIEVAL": 1,

    # --- Reverse Transformation Flags ---
    "APPLY_REVERSE_TRANSFORMATION": False,  
    "REVERSE_TRANSFORMATION_TEMPERATURE": 0.3,  # Temperature for transformation step
    "REVERSE_TRANSFORMATION_SOLVER_TEMPERATURE": 1.0,  # Temperature for solving transformed questions

    # Adaptation Steps
    "APPLY_NORMALIZATION": False,
    "APPLY_TRANSFORMATION_1": False,
    "APPLY_TRANSFORMATION_2": False,
    "APPLY_TRANSFORMATION_3": False,

    # Simplification Mode 
    "APPLY_SIMPLIFICATION": False,
    "SIMPLIFY_RETRIEVED_SAMPLES": False,
    "SIMPLIFY_MAIN_QUESTION": False,

    # Reverse Validation
    "APPLY_REVERSE_VALIDATION": False,
    "REVERSE_VALIDATION_CANDIDATES_N": 5,
    "REVERSE_VALIDATION_RETRIEVAL_K": 3,
    "REVERSE_VALIDATION_ATTEMPTS_N": 5,
    "REVERSE_VALIDATION_ENABLE_BASELINE_CHECK": True,

    "REVERSE_VALIDATION_USE_RAG_GENERATION": True,  # Turns ON the new helper/analogical generation
    "REVERSE_VALIDATION_GENERATION_K": 3,           # How many past examples to fetch to help generate the candidates
    "REVERSE_VALIDATION_CANDIDATE_TEMPERATURE": 1.0,
    "REVERSE_VALIDATION_SOLVER_TEMPERATURE": 1.0,

    "REVERSE_VALIDATION_ADD_ZEROSHOT_CANDIDATES": False,
    "REVERSE_VALIDATION_ZEROSHOT_CANDIDATES_N": 3,

    "APPLY_BEST_OF_TRANSFORMATION": False,
    "BEST_OF_TRANSFORMATION_N_SAMPLES": 3,  # N: transformations per retrieved sample
    "BEST_OF_TRANSFORMATION_TRANSFORMATION_TEMPLATE": "transformation_shallow-&-moderately-deep",
    "BEST_OF_TRANSFORMATION_ENABLE_MIRROR_EVAL": False,  # Use mirror evaluation to score candidates
    "BEST_OF_TRANSFORMATION_MIRROR_EVAL_ATTEMPTS": 3,  # Quick validation attempts per candidate
    "BEST_OF_TRANSFORMATION_SOLVER_TEMPERATURE": 1.0,

# Pass@N & Evaluation
    "N_PASS_ATTEMPTS": 3,
    "APPLY_FULL_PIPELINE_RETRY": False,
    "PASS_K_VALUES_TO_REPORT": [1, 2, 3, 4, 5],
    "EVAL_PARSE_BOXED_GROUND_TRUTH": True,  # Extract \boxed{} line from NuminaMath solutions
    "EVAL_LAZY_PASS_AT_K": True,  # Skip judging a strategy's attempts after its first correct one (Pass@K is unchanged)

    # Answer bank: fewer evaluator calls (src/answer_bank.py). Every comparison
    # reuses earlier LLM verdicts for the same answer and ground truth, decides
    # exact and plain-number matches by rule, and calls the judge only for the rest.
    "ANSWER_BANK_ENABLED": True,               # False = every comparison calls the LLM judge, as before
    "ANSWER_BANK_PATH": None,                  # None = RESULTS_DIR/answer_bank.jsonl
    "ANSWER_BANK_AUDIT_RATE": 0.05,            # Share of bank/rule/packed verdicts re-judged by the ordinary prompt
    "ANSWER_BANK_RECHECK_HITS": 10,            # A banked answer reused this often in a session is re-judged once
    "ANSWER_JUDGE_PACK_MAX_ITEMS": 20,         # Comparisons packed into one judge prompt (1 = never pack)
    "ANSWER_JUDGE_PACK_COLLECT_SECONDS": 2.0,  # How long a packed prompt waits for more comparisons

    
    "APPLY_LAYER1_BASE_EXECUTION": False,  # Enable/disable Layer 1 system
    "LAYER1_ONLY_MODE": False,             # If True, halt after Layer 1 (cache generation only)
    "LAYER1_CACHE_DIR": RESULTS_DIR,
    "LAYER1_N_CANDIDATES": None,           # (Legacy) Number of candidates
    "LAYER1_ONE_SHOT_CANDIDATES_N": None,  # Number of 1-shot candidates (None = use TOP_N_CANDIDATES_RETRIEVAL)
    "LAYER1_DATASET_NAME": "hard_questions",  # Dataset name for cache filename organization
    "LAYER1_ZERO_SHOT_CANDIDATES_N": 5,    # Number of zero-shot candidates to generate in Layer 1 (0 = OFF)
    # Base CCS (Step C: each retrieved sample solved alone, MIRROR_N_OPTIMIZATION
    # attempts). False = make no Step C API calls and log every sample's base CCS
    # as 0/MIRROR_N_OPTIMIZATION (all attempts counted as wrong).
    "LAYER1_BASE_CCS_ENABLED": False,
    # Step D (the candidate x retrieved-sample mirror matrix, MIRROR_N_OPTIMIZATION
    # solves per cell). None = on (as always); False = skip it, no API calls, the
    # state's cross_evaluation step is "SKIPPED" and its matrix empty.
    "LAYER1_CROSS_EVALUATION_ENABLED": None,

    # Layer-1 grouping creates one few-shot candidate for every configured
    # combination of retrieved exemplars (sizes 2..K) and evaluates its
    # target-answer correctness. With Layer 1 enabled in the same experiment it
    # reuses Layer 1's retrieval and runs after it. Its candidates are stored in
    # layer1_grouping_state, never in Layer 1's candidate set.
    "APPLY_LAYER1_GROUPING": False,
    "LAYER1_GROUPING_ONLY_MODE": False,
    "LAYER1_GROUP_SIZES": [2],
    # Draw groups only from the N retrieved samples most similar to the target
    # (e.g. 3 with sizes [2] -> the 3 pairs of the top 3 instead of all 10 pairs
    # of the top 5). None = every retrieved sample. Retrieval, the one-shot
    # candidates and the mirror evaluators still use all TOP_N_CANDIDATES_RETRIEVAL
    # samples. Every LAYER1_GROUP_SIZES entry must be <= N.
    "LAYER1_GROUPING_TOP_N": None,
    # "mirror_hypothesis_gen_multi_shot_v1" = the one-shot candidates' prompt
    # with k examples (the default is the earlier companion runs' prompt).
    "LAYER1_GROUPING_PROMPT_TEMPLATE": "layer1_grouping_solver_v1",
    "LAYER1_GROUPING_TEMPERATURE": 0.0,  # One-shot candidates also use 0.0
    # True = cross-evaluate every group candidate like a Layer-1 candidate
    # (each retrieved sample as evaluator, MIRROR_N_OPTIMIZATION runs each).
    "LAYER1_GROUPING_MIRROR_EVALUATION": False,
    # The CCS of each group on the main question: solve its few-shot prompt this
    # many more times and judge every attempt against the ground truth
    # (layer1_grouping_state["ccs_attempts"] / ["ccs"]). None = off. Use
    # LAYER1_ZERO_SHOT_CANDIDATES_N so the zero-shot and two-shot CCS share a
    # denominator. Costs (groups x N) solves + as many judgments per question.
    "LAYER1_GROUPING_CCS_N": None,
    # Temperature of those attempts. None = 0.7, the zero-shot candidates' temperature.
    "LAYER1_GROUPING_CCS_TEMPERATURE": None,
    
    "APPLY_LAYER2_ANALYSIS": False,
    "LAYER2_CONFIG": {
        "layer2_config_name": "utility_calibration_modes_test",
        "run_block_A_baseline": True,   
        "run_block_A": True,
        "run_block_B": False,
        "utility_calibration_modes": ["Marginal", "Absolute"],
        "evaluator_masking": ["Self", "Others", "All"],
        "experimental_blocks": ["Block_A", "Block_B", "Block_C"],
        "scoring_strategies": ["Candidate_Centric", "Evaluator_Centric"]
    },

    # Prompt Templates
    "PROMPT_TEMPLATE_TRANSFORMATION_1": "transformation_shallow",
    "PROMPT_TEMPLATE_TRANSFORMATION_2": "transformation_shallow-&-moderately-deep",
    "PROMPT_TEMPLATE_TRANSFORMATION_3": "transformation_complete",
    
    "PROMPT_TEMPLATE_FINAL_SOLVER": "final_solver_v2",
    "PROMPT_TEMPLATE_FINAL_SOLVER_SIMPLE": "final_solver_simple_v1",
    "PROMPT_TEMPLATE_EVALUATOR": "evaluator_v1",

    "PROMPT_TEMPLATE_BEST_OF_TRANSFORMATION_SOLVER": "analogical_adaptation_v1",
    "PROMPT_TEMPLATE_REVERSE_VALIDATION_SOLVER": "analogical_adaptation_v1",
    "PROMPT_TEMPLATE_REVERSE_VALIDATION_CANDIDATE_GENERATOR": "reverse_validation_candidate_generator_v1",
    "PROMPT_TEMPLATE_REVERSE_VALIDATION_BASELINE": "mirror_baseline_zero_shot_v1",
    "PROMPT_TEMPLATE_REVERSE_VALIDATION_ZERO_SHOT_SOLVER": "final_solver_simple_v1",

    "PROMPT_TEMPLATE_SIMPLIFICATION_GENERATOR": "simplification_generator_v1",
    "PROMPT_TEMPLATE_SIMPLIFIED_SAMPLE_SOLVER": "simplified_sample_solver_v1",
    "PROMPT_TEMPLATE_SIMPLIFIED_MAIN_PROXY_SOLVER": "main_from_simplified_proxy_v1",

    # Hugging Face Hub
    "PERSIST_RESULTS_ONLINE": True,
    "HF_SYNC_TOKEN": "YOUR_HUGGING_FACE_TOKEN_HERE",
    "HF_HUB_USERNAME": "your-hf-username-here",
    "HF_HUB_REPO_NAME": "analogical-math-rag-results",
    "HF_SYNC_REVISION_ENABLED": False,
    "HF_SYNC_REVISION_ID": "main",
    "HF_SYNC_INTERVAL": 10,
    # Kaggle starts from an empty disk. Restore the complete latest snapshot
    # conservatively so repositories with many small files do not burst into
    # Hugging Face's HTTP 429 rate limit.
    "HF_DOWNLOAD_MAX_WORKERS": 1,
    "HF_DOWNLOAD_MAX_RETRIES": 8,
    "HF_DOWNLOAD_RETRY_BASE_SECONDS": 15.0,

    
    "APPLY_MIRROR_RERANKING": False,  # Enable/disable the unified re-ranking stage
    "MIRROR_RERANKING_APPLY_AFTER": "transformation",  # "transformation", "retrieval", or "both"
    
    # Re-ranking Configuration Parameters (apply to the unified stage)
    "MIRROR_RERANKING_N_OPTIMIZATION": 3,  # Number of Q_answered candidates to generate per demo
    "MIRROR_RERANKING_ENABLE_R0": False,  # Include zero-shot candidate (R0) in re-ranking
    "MIRROR_RERANKING_ENABLE_FILTERING": True,  # Filter out demos with TCS <= baseline similarity
    "MIRROR_RERANKING_ENABLE_REDUNDANCY_FILTER": True,  # Remove redundant/similar demos
    "MIRROR_RERANKING_EVALUATE_BASE_FILTERING": False,  # Use "base" vs "redundancy" filtering comparison
    "MIRROR_RERANKING_ACTIVE_LIMIT": None,  # Optional: limit demos to re-rank (None = use all)

    "APPLY_MIRROR_AS_EVALUATOR": True,

    "MIRROR_N_OPTIMIZATION": 3,
    "MIRROR_ENABLE_R0": True,
    "MIRROR_ENABLE_FILTERING": True,
    "MIRROR_ENABLE_REDUNDANCY_FILTER": True,
    "MIRROR_ACTIVE_CANDIDATE_LIMIT": 10,
    "MIRROR_EVALUATE_BASE_FILTERING": True,
    "MIRROR_BENCHMARK_GROUPS": [(0,), (0, 1), (0, 1, 2)],
    "MIRROR_BENCHMARK_SAMPLES_N": 10,
    "PROMPT_TEMPLATE_MIRROR_BASELINE": "mirror_baseline_zero_shot_v1",
    "PROMPT_TEMPLATE_MIRROR_VERIFICATION": "mirror_verification_v1",
    "PROMPT_TEMPLATE_MIRROR_HYPOTHESIS_ZEROSHOT": "mirror_hypothesis_gen_zero_shot_v1",


    # CORE-PRESERVING SIMPLIFICATION FLAGS
    "APPLY_CORE_SIMP_PHASE1": False,           # Master switch for Phase 1 (Dataset Construction)
    "APPLY_CORE_SIMP_PHASE2": False,           # Master switch for Phase 2 (Analogical Evaluation)
    "CORE_SIMP_RUN_BRANCH_A": True,            # Branch A: Baseline (Direct Solve)
    "CORE_SIMP_RUN_BRANCH_B": True,            # Branch B: Zero-Shot Simplification
    "CORE_SIMP_RUN_BRANCH_C": True,            # Branch C: Few-Shot (Complex/Detailed Prompt)
    "CORE_SIMP_RUN_BRANCH_D": True,            # Branch D: Few-Shot (Short/Concise Prompt)
    "CORE_SIMP_PHASE1_N_ATTEMPTS": 5,          # The N value for Pass@N A/B testing in Phase 1
    "CORE_SIMP_DATASET_NAME": "core_simp_dataset.json", # File to save successful simplifications (Donors)
    "CORE_SIMP_LAYER2_RESULTS_NAME": "core_simp_layer2_results.json", # File to save Phase 2 results
    "CORE_SIMP_TEMPERATURE_GEN": 0.3,          # Temp for generating the proxy question (keep low for logic)
    "CORE_SIMP_TEMPERATURE_SOLVE": 1.0,        # Temp for solving questions (standard)
    
    # Phase 2 Specific Tuning
    "CORE_SIMP_LAYER2_K_RETRIEVAL": 3,         # How many unseen test questions to fetch per donor
    "CORE_SIMP_LAYER2_N_ATTEMPTS": 5,          # N for Pass@N in Branch A, B, and C
    
    # --- NEW MIRROR FILTER FLAGS ---
    "CORE_SIMP_ENABLE_MIRROR_FILTER": True,    # Master switch to turn the Bidirectional Check ON/OFF
    "CORE_SIMP_MIRROR_N_ATTEMPTS": 5,          # N attempts for CCS_mirrored (3 is good to save costs)
    
    # --- MERGING DATASET CONSTRUCTION FLAGS ---
    "APPLY_MERGING_DATASET_CONSTRUCTION": False, # Master switch for the new dataset builder
    "MERGING_DS_BASE_CHECK": True,               # If True, requires Few-Shot CCS > Base CCS
    "MERGING_DS_CCS_N": 5,                       # N attempts for calculating Correctness Consistency Score
    "MERGING_DS_TEMPERATURE": 0.7,               # Temperature for sampling multiple reasoning paths
    "MERGING_DS_OUTPUT_FILENAME": "merging_fine_tuning_dataset.json",
    # Used only by QLoRA preparation and same-question tree fusion. The legacy
    # merging dataset builder keeps its original final_solver_v3 prompts.
    "PROMPT_TEMPLATE_MERGING": "merging_same_question_v1",

    # --- TRANSFORMATION DATASET CONSTRUCTION FLAGS ---
    "APPLY_TRANSFORMATION_DATASET_CONSTRUCTION": False,
    "TRANSFORMATION_DS_TARGET_SOURCE": "hard_questions",  # "hard_questions" or "exemplar_corpus"
    "TRANSFORMATION_DS_DETERMINISTIC": True,
    "TRANSFORMATION_DS_RANDOM_SEED": None,
    "TRANSFORMATION_DS_MAX_TARGETS": None,
    "TRANSFORMATION_DS_MAX_MEMBERS": None,
    # Prompt template -> number of independently sampled candidates. Dictionary
    # order is retained and is used as the deterministic tie-break order.
    "TRANSFORMATION_DS_PROMPT_TEMPLATES": {
        "transformation_v1": 1,
        "transformation_shallow": 1,
        "transformation_shallow-&-moderately-deep": 1,
        "transformation_complete": 1,
    },
    # Legacy single-template fallback used only when the dictionary is
    # explicitly set to None (or is absent in a standalone configuration).
    "TRANSFORMATION_DS_N_CANDIDATES": 3,
    "TRANSFORMATION_DS_PROMPT_TEMPLATE": "transformation_shallow-&-moderately-deep",
    "TRANSFORMATION_DS_TEMPERATURE": 0.0,
    "TRANSFORMATION_DS_CCS_N": 5,
    "TRANSFORMATION_DS_SOLVER_TEMPERATURE": 1.0,
    "TRANSFORMATION_DS_OUTPUT_FILENAME": "transformation_dataset.json",
}

def rebuild_derived_paths():
    """
    Rebuilds all derived paths based on current CONFIG directory settings.
    
    Call this function after updating CONFIG directory values to ensure
    all downstream paths are computed with the new base directories.
    
    This is essential for supporting multiple execution modes (offline/online, local/Kaggle).
    """
    from src.corpus_filter import apply_exemplar_corpus

    CONFIG["HARD_QUESTIONS_INDICES_PATH"] = os.path.join(CONFIG["DATA_DIR"], "hard_question_indices.json")
    # LOCAL_EXEMPLAR_CORPUS_PATH and the corpus names follow CONFIG["EXEMPLAR_CORPUS"];
    # EMBEDDING_MODEL_PATH(_HF), LOCAL_EMBEDDING_MODEL_PATH and
    # EMBEDDED_EXEMPLAR_CORPUS_QUESTIONS_PATH also follow CONFIG["EXEMPLAR_EMBEDDING_MODEL"].
    apply_exemplar_corpus(CONFIG)
    CONFIG["ADVANCED_RAG_FULL_LOG_PATH"] = os.path.join(CONFIG["RESULTS_DIR"], "advanced_rag_pipeline_full_log.json")
    CONFIG["ADVANCED_RAG_EVALUATION_RESULTS_PATH"] = os.path.join(CONFIG["RESULTS_DIR"], "advanced_rag_evaluation_results.pkl")
    CONFIG["LAYER1_CACHE_DIR"] = CONFIG["RESULTS_DIR"]
    CONFIG["TARGET_SELECTION_PATH"] = os.path.join(CONFIG["RESULTS_DIR"], "target_selection.json")


# Initialize derived paths on module load.
rebuild_derived_paths()


def setup_directories():
    """Creates the necessary directory structure using CONFIG values."""
    # Ensure all derived paths are up-to-date
    rebuild_derived_paths()
    
    print("--- Setting up project directories ---")
    dirs_to_create = [
        CONFIG.get("DATA_DIR", DATA_DIR),
        CONFIG.get("OUTPUTS_DIR", OUTPUTS_DIR),
        CONFIG.get("LOGS_DIR", LOGS_DIR),
        CONFIG.get("EMBEDDINGS_DIR", EMBEDDINGS_DIR),
        CONFIG.get("RESULTS_DIR", RESULTS_DIR),
        CONFIG.get("LAYER1_CACHE_DIR", RESULTS_DIR),  # Updated
    ]

    for dir_path in dirs_to_create:
        try:
            os.makedirs(dir_path, exist_ok=True)
            print(f"Directory ensured: {dir_path}")
        except OSError as e:
            print(f"Error creating directory {dir_path}: {e}")

    print("--- Directory setup complete ---\n")


def setup_kaggle_mode(outputs_base_dir="/kaggle/working"):
    """
    Configure CONFIG for Kaggle/online execution.
    """
    CONFIG["OFFLINE_MODE"] = False
    CONFIG["BASE_OUTPUT_DIR"] = outputs_base_dir
    CONFIG["DATA_DIR"] = os.path.join(outputs_base_dir, "data")
    CONFIG["OUTPUTS_DIR"] = os.path.join(outputs_base_dir, "outputs")
    
    # FIX: Removed the extra "outputs" subfolder so it matches Hugging Face downloads
    CONFIG["LOGS_DIR"] = os.path.join(outputs_base_dir, "logs")
    CONFIG["EMBEDDINGS_DIR"] = os.path.join(outputs_base_dir, "embeddings")
    CONFIG["RESULTS_DIR"] = os.path.join(outputs_base_dir, "results")
    
    # Rebuild all derived paths with the new base directories
    rebuild_derived_paths()
    
    # Create the directory structure
    setup_directories()
    
    print("Kaggle mode configured. Directories:")
    print(f"  DATA_DIR: {CONFIG['DATA_DIR']}")
    print(f"  LOGS_DIR: {CONFIG['LOGS_DIR']}")
    print(f"  EMBEDDINGS_DIR: {CONFIG['EMBEDDINGS_DIR']}")
    print(f"  RESULTS_DIR: {CONFIG['RESULTS_DIR']}\n")


def setup_offline_mode():
    """
    Configure CONFIG for offline/local execution (default mode).
    
    This function resets all directory paths to the default local project structure.
    """
    CONFIG["OFFLINE_MODE"] = True
    CONFIG["BASE_OUTPUT_DIR"] = BASE_OUTPUT_DIR
    CONFIG["DATA_DIR"] = DATA_DIR
    CONFIG["OUTPUTS_DIR"] = OUTPUTS_DIR
    CONFIG["LOGS_DIR"] = LOGS_DIR
    CONFIG["EMBEDDINGS_DIR"] = EMBEDDINGS_DIR
    CONFIG["RESULTS_DIR"] = RESULTS_DIR
    
    # Rebuild all derived paths with the new base directories
    rebuild_derived_paths()
    
    # Create the directory structure
    setup_directories()
    
    print("Offline mode configured. Directories:")
    print(f"  DATA_DIR: {CONFIG['DATA_DIR']}")
    print(f"  LOGS_DIR: {CONFIG['LOGS_DIR']}")
    print(f"  EMBEDDINGS_DIR: {CONFIG['EMBEDDINGS_DIR']}")
    print(f"  RESULTS_DIR: {CONFIG['RESULTS_DIR']}\n")
