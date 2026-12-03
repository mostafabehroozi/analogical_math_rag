# %%
# ==================== Task settings (not a notebook cell) ====================
# The one-shot relevance experiment as a Kaggle Benchmarks task, started by one_shot_relevance_cli_control.ipynb:
#   kaggle b t push oneshot-relevance-task -f one_shot_relevance_task.py   (Kaggle also runs it once with its default model: that run does nothing)
#   kaggle b t run  oneshot-relevance-task -m openai/gpt-6-luna            (the real run)
# Inside the task Kaggle gives the model proxy and the model itself (no API key needed for the model).
# Once HF_TOKEN is filled in, this file holds a token: never `kaggle b t publish` it and never commit it.
import os

TARGET_MODEL = "openai/gpt-6-luna"  # the model of the real run

TASK_MODEL = os.environ.get("LLM_DEFAULT", "")  # the model `kaggle b t run -m ...` started this run for
REAL_RUN = TASK_MODEL == TARGET_MODEL
if REAL_RUN:
    print(f"Real run: model {TASK_MODEL}.", flush=True)
else:
    print(f"This run is for {TASK_MODEL or 'no model'}, not {TARGET_MODEL} (the run `kaggle b t push` starts by itself): "
          f"every cell is skipped. Start the real run with: kaggle b t run oneshot-relevance-task -m {TARGET_MODEL}", flush=True)


# %%
# ==================== Experiment cell 1: project code ====================
if REAL_RUN:
    import os, subprocess, sys
    # packages the experiment needs (already there in a normal Kaggle notebook; a Benchmarks task starts without them)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "datasets", "pyarrow", "pandas", "numpy",
                    "tqdm", "openpyxl"], check=True)
    os.chdir("/kaggle/working")
    if not os.path.isdir("analogical_math_rag"):
        subprocess.run(["git", "clone", "--depth", "1", "-b", "analogical-consistency",
                        "https://github.com/mostafabehroozi/analogical_math_rag.git"], check=True)
    else:
        subprocess.run(["git", "-C", "analogical_math_rag", "pull", "--ff-only"], check=False)
    os.chdir("/kaggle/working/analogical_math_rag")
    print(subprocess.run(["git", "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout)
    assert os.path.exists("src/one_shot_relevance.py"), (
        "This clone has no src/one_shot_relevance.py: the experiment code is not pushed to GitHub yet.")


# %%
# ==================== Experiment cell 2: settings ====================
if REAL_RUN:
    HF_TOKEN = ""   # a WRITE token; the control notebook fills it from its Kaggle secret HF_TOKEN when it pushes

    RUN_NAME = "oneshot-relevance_2pairs_gpt-6-luna"          # results folder; same name = continue the same run
    RESULTS_REPO = "mostafabehroozi/oneshot_relevance"        # private HF dataset, created by cell 3 if missing ("" = local only)

    PAIRS = [
        {"benchmark": "gpqa",     "corpus": "Nemotron-Science-v1",    "sample": None, "enabled": True},
        {"benchmark": "mmlu_pro", "corpus": "OpenScienceReasoning-2", "sample": 1500, "enabled": True},
        {"benchmark": "gpqa",     "corpus": "OpenScienceReasoning-2", "sample": None, "enabled": False},
        {"benchmark": "mmlu_pro", "corpus": "Nemotron-Science-v1",    "sample": 1500, "enabled": False},
        # both corpora as one pool: the similar arm takes the best row of either, the random arm a row of either
        {"benchmark": "gpqa",     "corpus": "Nemotron-Science-v1+OpenScienceReasoning-2", "sample": None, "enabled": True},
        {"benchmark": "mmlu_pro", "corpus": "Nemotron-Science-v1+OpenScienceReasoning-2", "sample": 1500, "enabled": True},
    ]
    # benchmark: "gpqa" (all 546; the report also shows main = 448 and diamond = 198), "gpqa_main", "gpqa_diamond",
    #            "mmlu_pro" (12,032); sample: None = all, a count (1500), a share (0.1) or "15%" (seeded)

    SETTINGS = {
        "arms": ["zero_shot", "one_shot_similar", "one_shot_random"],
        "repeats": 1,                      # answers per question and arm; 1 = pass@1 (more = average of several)
        "embedding_model": "Qwen3-Embedding-0.6B",
        "query_variant": "instructed",     # "instructed" (Qwen3 query format), "plain" (question + options), "question"
        "neighbours": 5,                   # nearest rows kept per question (shown in the report)
        "skip_copies": False,              # True: the similar arm skips near-copies of the question
        "exemplar_max_chars": 12000,       # longer worked solutions keep their start and end ("[...]" in between)
        "seed": 42,
        "temperature": 0.0,                # the Kaggle proxy currently ignores temperature
        "max_attempts": 3,
        "chunk_size": 60,                  # calls per round (saved after each round)
    }

    PROVIDER = "kaggle"                    # "kaggle" (model proxy) or "openrouter"
    MODEL = TARGET_MODEL
    REASONING_EFFORT = "none"              # Kaggle: "none", "low", "medium", "high" or "default"
    OPENROUTER_API_KEY = ""                # only for PROVIDER = "openrouter"
    PARALLEL_CALLS = 30
    UPLOAD_EVERY_MINUTES = 5


# %%
# ==================== Experiment cell 3: login, configuration and the model client ====================
if REAL_RUN:
    import sys
    import time
    import numpy as np
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download, login

    if not HF_TOKEN:
        try:
            from kaggle_secrets import UserSecretsClient
            HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            raise RuntimeError("No Hugging Face token: add the Kaggle secret HF_TOKEN or paste it in cell 2.") from exc
    login(token=HF_TOKEN)
    os.environ["HF_TOKEN"] = HF_TOKEN

    from config import CONFIG
    from src.api_manager import KaggleBenchmarksAPIManager, OpenRouterAPIManager
    from src.parallel_utils import run_parallel_api_calls
    from src import one_shot_relevance as osr

    CONFIG.update({
        "QUESTION_PARALLEL_API_ENABLED": True, "QUESTION_PARALLEL_MAX_WORKERS": PARALLEL_CALLS,
        "API_REQUEST_TIMEOUT_SECONDS": 180.0, "ENABLE_API_RETRY": True, "MAX_API_RETRIES": 5,
        "API_BATCHING_ENABLED": PROVIDER == "kaggle", "API_BATCH_MAX_SIZE": SETTINGS["chunk_size"],
        "API_BATCH_COLLECT_SECONDS": 2.0, "API_BATCH_KAGGLE_N_JOBS": PARALLEL_CALLS,
        "API_PROVIDER_SOLVER": PROVIDER,
    })
    if PROVIDER == "kaggle":
        # A Benchmark Task notebook has the model proxy built in. A normal notebook does not: install
        # kaggle-benchmarks and mint short-lived proxy keys from the Kaggle secret KAGGLE_API_TOKEN instead.
        if not os.environ.get("MODEL_PROXY_URL"):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle-benchmarks"], check=True)
            CONFIG["KAGGLE_PROXY_USE_API_TOKEN"] = True
            print("no built-in model proxy: keys are minted from the KAGGLE_API_TOKEN secret")
        CONFIG.update({"KAGGLE_MODEL_NAME_FINAL_SOLVER": MODEL, "KAGGLE_MODEL_QUOTAS": {"default": {"rpm": 6000}},
                       "KAGGLE_REASONING_EFFORT": REASONING_EFFORT,
                       "KAGGLE_REASONING_EFFORT_BY_MODEL": {MODEL: REASONING_EFFORT}})
        api = KaggleBenchmarksAPIManager(model_quotas=CONFIG["KAGGLE_MODEL_QUOTAS"], config=CONFIG)
    else:
        CONFIG.update({"OPENROUTER_API_KEY": OPENROUTER_API_KEY, "OPENROUTER_MODEL_NAME_FINAL_SOLVER": MODEL,
                       "OPENROUTER_MODEL_QUOTAS": {"default": {"rpm": 250}}})
        api = OpenRouterAPIManager(api_key_or_list=OPENROUTER_API_KEY, model_quotas=CONFIG["OPENROUTER_MODEL_QUOTAS"],
                                   config=CONFIG)

    WORK = "/kaggle/working/oneshot_relevance"          # results (small; kept with the notebook)
    DATA = "/kaggle/temp/oneshot_relevance_data" if os.access("/kaggle", os.W_OK) else "/tmp/oneshot_relevance_data"        # downloads (Nemotron ~3 GB, OpenScience ~18 GB): outside the
    os.makedirs(DATA, exist_ok=True)                    # 20 GB /kaggle/working limit, gone after the session
    RESULTS_PATH = f"{WORK}/{RUN_NAME}/results.jsonl"
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    hub = HfApi(token=HF_TOKEN)
    if RESULTS_REPO:
        try:  # creates the private dataset the first time; needs a token with write access
            hub.create_repo(RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
            print("results repo:", f"https://huggingface.co/datasets/{RESULTS_REPO}")
        except Exception as exc:
            print(f"Could not create/open {RESULTS_REPO} ({repr(exc)[:200]}): is HF_TOKEN a write token? "
                  "Results are kept only in /kaggle/working for this session.")
            RESULTS_REPO = ""
    if RESULTS_REPO:
        if not os.path.exists(RESULTS_PATH):  # continue a run started in another session
            try:
                hf_hub_download(RESULTS_REPO, f"{RUN_NAME}/results.jsonl", repo_type="dataset", local_dir=WORK)
                print("continuing:", len(osr.load_results(RESULTS_PATH)), "answers already in", RESULTS_REPO)
            except Exception:
                print("new run:", RUN_NAME)
    print("model:", PROVIDER, MODEL, "| reasoning:", REASONING_EFFORT, "| results:", RESULTS_PATH)


# %%
# ==================== Experiment cell 4: questions, neighbours and examples ====================
if REAL_RUN:
    #    Downloads into DATA: Nemotron-Science ~3 GB; OpenScienceReasoning-2 ~18 GB (its 14.6 GB source file is
    #    streamed in small batches, so RAM stays low; reading the example rows takes several minutes).
    active = [p for p in PAIRS if p["enabled"]]
    plans = []
    for pair in active:
        t0 = time.time()
        plans.append(osr.prepare_pair(pair, SETTINGS, DATA))
        print(f"   ready in {time.time() - t0:.0f} s\n")

    for plan in plans:
        top1 = np.array([q["neighbours"][0]["similarity"] for q in plan["questions"]])
        rand = np.array([q["random"][0]["similarity"] for q in plan["questions"]])
        copies = sum(q["neighbours"][0]["copy"] for q in plan["questions"])
        print(f"{plan['name']}: top-1 similarity mean {top1.mean():.3f} (min {top1.min():.3f}, max {top1.max():.3f}); "
              f"random example {rand.mean():.3f}; near-copies at top-1: {copies}")


# %%
# ==================== Experiment cell 5: look before spending ====================
if REAL_RUN:
    for plan in plans:
        for q in plan["questions"][:3]:
            n = q["neighbours"][0]
            print("=" * 100)
            print(f"{plan['name']} | {q['id']} | {q['meta']} | correct {q['answer']}")
            print("QUESTION:", q["stem"][:500])
            print(f"--- nearest corpus row {n['row']} (similarity {n['similarity']:.3f}, text overlap {n['text_similarity']}):")
            print(plan["texts"][n["row"]]["question"][:500])

    prompt, _ = osr.build_prompt(plans[0], plans[0]["questions"][0], "one_shot_similar", 0, CONFIG)
    print("=" * 100, f"\nONE-SHOT PROMPT ({len(prompt):,} characters), start and end:\n")
    print(prompt[:1500], "\n.....\n", prompt[-1200:])


# %%
# ==================== Experiment cell 6: smoke test (2 questions) ====================
if REAL_RUN:
    smoke = [{**plan, "questions": plan["questions"][:2]} for plan in plans]
    smoke_results = osr.run_experiment(smoke, api, MODEL, CONFIG, f"{WORK}/{RUN_NAME}/smoke.jsonl",
                                       run_parallel=run_parallel_api_calls)
    for r in smoke_results.values():
        print(f"{r['arm']:17} {r['question_id']}: status {r['status']}, chose {r['chosen']}, correct {r['answer']} "
              f"-> {r['is_correct']} | ...{(r['response'] or r.get('error') or '')[-160:]!r}")


# %%
# ==================== Experiment cell 7: the experiment ====================
if REAL_RUN:
    last_upload = [0.0]

    def upload(force=False):
        if RESULTS_REPO and (force or time.time() - last_upload[0] > UPLOAD_EVERY_MINUTES * 60):
            try:
                hub.upload_file(path_or_fileobj=RESULTS_PATH, path_in_repo=f"{RUN_NAME}/results.jsonl",
                                repo_id=RESULTS_REPO, repo_type="dataset", commit_message=f"{RUN_NAME}: results")
                last_upload[0] = time.time()
            except Exception as exc:
                print("upload failed (kept locally, retried later):", repr(exc)[:200])

    results = osr.run_experiment(plans, api, MODEL, CONFIG, RESULTS_PATH, run_parallel=run_parallel_api_calls,
                                 on_round=upload)
    upload(force=True)
    left = osr.pending_tasks(plans, results)
    print("done: every question has an answer in every arm" if not left else
          f"{len(left)} answers still missing (failed calls): run this cell again to retry them")


# %%
# ==================== Experiment cell 8: report ====================
if REAL_RUN:
    from IPython.display import display
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
    results = osr.load_results(RESULTS_PATH)
    report = osr.summarize(plans, results)

    print("Answers per arm (missing ones are retried when cell 7 runs again):")
    display(report["missing"])
    print("\nAccuracy (pass@1) per arm, with 95% interval; common_* = only questions answered in every arm:")
    display(report["accuracy"])
    print("\nPaired differences on the same questions (bootstrap 95% interval; McNemar p; first/second = the two arms named):")
    display(report["paired"])
    print("\nBy top-1 similarity level (1 = least similar fifth of the questions):")
    display(report["by_similarity_level"])
    if "by_gpqa_subset" in report:
        for subset, table in report["by_gpqa_subset"].items():
            print(f"\nGPQA {subset}:"); display(table)
    print("\nPer GPQA domain / MMLU-Pro category:"); display(report["by_group"])
    print(f"\nWithout the questions whose nearest row is a near-copy (per pair: {report['copies']}):")
    display(report["without_copies"])
    print("\nSimilarity of the examples used (mean / quartiles):")
    display(report["similarity"])

    out = f"{WORK}/{RUN_NAME}"
    report["questions"].to_csv(f"{out}/per_question.csv", index=False)
    with pd.ExcelWriter(f"{out}/report.xlsx") as xl:
        for key in osr.REPORT_KEYS:
            report[key].to_excel(xl, sheet_name=key)
    if RESULTS_REPO:
        for name in ("per_question.csv", "report.xlsx"):
            hub.upload_file(path_or_fileobj=f"{out}/{name}", path_in_repo=f"{RUN_NAME}/{name}",
                            repo_id=RESULTS_REPO, repo_type="dataset", commit_message=f"{RUN_NAME}: report")
        print(f"\nreport uploaded to https://huggingface.co/datasets/{RESULTS_REPO}/tree/main/{RUN_NAME}")


# %%
# ==================== Task cell (required by `kaggle b t push`) ====================
import kaggle_benchmarks as kbench


@kbench.task(name="oneshot-relevance-task", description="zero-shot vs one-shot similar vs one-shot random; results go to Hugging Face")
def oneshot_relevance_task(llm) -> dict:
    answered = sum(r["status"] == "SUCCESS" for r in results.values()) if REAL_RUN and "results" in globals() else 0
    return {"real_run": REAL_RUN, "model": TASK_MODEL, "answers": answered}


oneshot_relevance_task.run(kbench.llm)
