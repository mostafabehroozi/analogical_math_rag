"""Builds bge-m3-cli-control.ipynb: a CPU notebook that pushes the bge-m3 question-embedding worker (.py) to friends'
Kaggle accounts through the Kaggle CLI (a copy of kaggle_qwen_worker/build_cli_nb.py for BAAI/bge-m3).
Usage: build_bge_cli_nb.py WORKER_SRC OUT [tpu]
("tpu" = the TPU v5e-8 variant: worker notebook bge-m3-embedding-worker-tpu, TPU quota checks)"""
import json
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
TPU = len(sys.argv) > 3 and sys.argv[3] == "tpu"
worker = open(SRC, encoding="utf-8").read().rstrip("\n") + "\n"
assert 'MY_HF_TOKEN = ""' in worker and 'WORKER_LABEL = ""' in worker

MD0 = """# BAAI/bge-m3 workers through the Kaggle CLI (question statements only)

Embeds **only the question statements** of the GPQA and MMLU-Pro benchmarks and of their retrieval corpora
`nvidia/Nemotron-Science-v1` and `nvidia/OpenScienceReasoning-2` (no options, no reasoning, no answers) with
**BAAI/bge-m3** (dense, CLS token, 1024-d). Results go to `embeddings/bge-m3/` and `benchmark_embeddings/bge-m3/`.

A **normal** notebook in *your* account: CPU, *Internet on*. It does no embedding itself. It sends the worker
program (`bge_worker.py`, cell 3) to your friends' Kaggle accounts with their API tokens and starts it there
on **GPU T4 x2**, using **their** weekly GPU hours. Every worker writes to **your** Hugging Face repo
`mostafabehroozi/non-math_ds` and picks a free share of the work by itself (no two notebooks do the same share;
a crashed notebook's share is taken over after ~45 min).

**Each time (about every 12 hours):**
1. Cell 1: paste your friends' Kaggle API tokens (one per line). Run it.
2. Cell 2: run it. It shows, for every token, the account name, the GPU hours left this week and whether the worker is already running there.
3. Cell 3: run it (writes `bge_worker.py`). Only once: paste your Hugging Face token into `MY_HF_TOKEN = ""` in it, or attach your Kaggle secret `HF_TOKEN` to this notebook (Add-ons > Secrets).
4. Cell 4: run it (checks the file).
5. Cell 5: run it. It starts the worker on every account that is **not** already running it and still has GPU hours. Accounts that are running are skipped, so running cell 5 again is always safe.
6. Close the browser. The workers run on Kaggle for up to 12 hours each. Come back later and run cells 1, 2, 3, 4, 5 again to restart the ones that ended.

**Watching:** cell 6 = progress of the whole job (from Hugging Face) and the state of every account's worker, cell 7 = the state and log of every account's worker (with its errors).

**Stopping everything:** set `STOP_ALL = True` in cell 1, run cell 1, then cell 8. Every running worker on every account ends within about 10 minutes (this includes any Qwen worker still running: they read the same stop file). Set `STOP_ALL = False` again afterwards.

**Keep this notebook private**: it holds your friends' tokens and your Hugging Face token. A token is never printed (only its last 4 characters).

**Friend accounts need** a phone-verified Kaggle account (needed for GPU and internet). A token is made at kaggle.com > Settings > API > *Create New Token*."""

MD1 = """### Cell 1 - Tokens and settings
One friend's Kaggle API token per line, between the quotes. Empty lines are ignored. Run the cell after every change."""

CELL1 = '''# Cell 1: tokens and settings
KAGGLE_API_TOKENS = [
    "",   # friend 1
    "",   # friend 2
    "",   # friend 3
]
ALSO_THIS_ACCOUNT = False     # True = also start a worker on the account that owns THIS notebook (no token needed)

WORKER_NOTEBOOK = "bge-m3-embedding-worker"   # name of the worker notebook created in every account
ACCELERATOR = "NvidiaTeslaT4"   # GPU T4 x2. "TpuV5E8" = TPU v5e-8 (only accounts that passed Kaggle's identity check)
MIN_GPU_HOURS_LEFT = 2.0        # cell 5 skips an account with fewer GPU hours left this week
START_RUNS = True               # False = cell 5 starts nothing (use it when you only want to watch)
STOP_ALL = False                # True = cell 8 stops EVERY running worker (all accounts); set back to False afterwards
LOG_SECONDS = 60                # cell 7 follows a running worker's live log this long (per account)
LOG_LAST_LINES = 60             # cell 7 shows this many of the newest lines
LOG_ACCOUNT = 0                 # cell 7 shows the log of this account (0 = all accounts, 1 = first token, ...)

TEST_RUN = False                # keep False! True = a small CPU test only (tiny model, files under _test/, no GPU)
WORKER_FILE = "/kaggle/working/bge_worker.py"   # written by cell 3
PUSH_DIR = "/kaggle/working/push"                # one folder per account is prepared here by cell 5'''

MD2 = """### Cell 2 - Check the tokens
For every token: the account it belongs to, its GPU hours left this week and the state of its worker
(`running`, `queued`, `complete`, `error`, or `none` = never started). Starts nothing, costs nothing."""

CELL2 = r'''# Cell 2: who owns each token, GPU hours left, is the worker running there?
import json, os, re, subprocess, sys, threading, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)

INFO_CODE = r"""
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
out = {"user": api.config_values.get("username") or ""}
try:
    q = api.quota_view()
    for name, quota in (("gpu", q.gpu_quota), ("tpu", q.tpu_quota)):
        if quota is not None:
            out[name + "_left"] = round(max(0.0, (quota.total_time_allowed - quota.time_used).total_seconds() / 3600), 2)
except Exception as error:
    out["quota_error"] = str(error)[:200]
try:
    reply = api.kernels_status(out["user"] + "/" + sys.argv[1])
    out["status"] = str(reply.status).split(".")[-1].lower()
    out["failure"] = str(reply.failure_message or "")[:300]
except Exception as error:
    text = str(error)
    missing = "404" in text or "not found" in text.lower() or "kernels.get' was denied" in text
    out["status"] = "none" if missing else "unknown"   # Kaggle answers "kernels.get was denied" for a notebook that does not exist
    out["status_error"] = text[:200]
print("INFO " + json.dumps(out))
"""
SECRETS = []


def hide(text):
    for secret in SECRETS:
        if secret:
            text = text.replace(secret, "***")
    text = re.sub(r"KGAT_[A-Za-z0-9]+", "KGAT_***", text)
    return re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", text)


def account_env(key):
    """Environment that makes the Kaggle CLI act as the account of `key` (None = this notebook's own account)."""
    env = dict(os.environ)
    if key:
        env.pop("KAGGLE_API_V1_TOKEN", None)   # inside Kaggle the CLI would otherwise use this notebook's login
        env["KAGGLE_API_TOKEN"] = key
    else:
        env.pop("KAGGLE_API_TOKEN", None)
    return env


def cli(key, *args, timeout=600, quiet=False, last_lines=None):
    """Runs `kaggle <args>` as the account of `key`; prints the output live. Returns (exit code, output)."""
    if not quiet:
        print("$ kaggle " + " ".join(args), flush=True)
    proc = subprocess.Popen(["kaggle", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=account_env(key))
    stopped = threading.Event()

    def stop():   # also stops a command that prints nothing
        stopped.set()
        proc.kill()

    timer = threading.Timer(timeout, stop)
    timer.start()
    lines = []
    try:
        for line in proc.stdout:
            line = hide(line)
            lines.append(line)
            if not quiet and last_lines is None:
                print(line, end="", flush=True)
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
    code = 124 if stopped.is_set() else proc.wait()
    if not quiet and last_lines is not None:
        print("".join(lines[-last_lines:]), end="")
    return code, "".join(lines)


def account_info(key, slug):
    done = subprocess.run([sys.executable, "-c", INFO_CODE, slug], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=account_env(key), timeout=300)
    answer = hide((done.stdout or "") + (done.stderr or ""))
    found = re.search(r"^INFO (.*)$", answer, re.M)
    if not found:
        raise RuntimeError(answer.strip()[-500:] or "no answer")
    return json.loads(found.group(1))


def worker_slug():
    return WORKER_NOTEBOOK + ("-test" if TEST_RUN else "")


def quota_key():
    """Which weekly quota the chosen ACCELERATOR uses: "gpu_left" or "tpu_left"."""
    return "tpu_left" if ACCELERATOR.lower().startswith("tpu") else "gpu_left"


def quota_name():
    return "TPU" if quota_key() == "tpu_left" else "GPU"


KEYS = []
for token in KAGGLE_API_TOKENS:
    token = token.strip()
    if token and token not in KEYS:
        KEYS.append(token)
SECRETS[:] = list(KEYS)
ACCOUNTS = [{"n": i + 1, "key": k, "label": f"token {i + 1} (...{k[-4:]})"} for i, k in enumerate(KEYS)]
if ALSO_THIS_ACCOUNT:
    ACCOUNTS.append({"n": len(ACCOUNTS) + 1, "key": None, "label": "this notebook's account"})
if TEST_RUN:
    print("!!! TEST_RUN = True in cell 1: workers run a tiny CPU test into _test/, NOT the real embedding. !!!")
if not ACCOUNTS:
    print("No token in cell 1 (and ALSO_THIS_ACCOUNT is False): paste at least one Kaggle API token.")


def check_accounts(verbose=True):
    users = {}
    for acc in ACCOUNTS:
        try:
            acc.update(account_info(acc["key"], worker_slug()))
            acc["ok"] = bool(acc.get("user"))
        except Exception as error:
            acc.update(ok=False, user="", error=str(error))
        if acc.get("ok") and acc["user"] in users:
            acc.update(ok=False, error=f"same account as {users[acc['user']]}")
        elif acc.get("ok"):
            users[acc["user"]] = acc["label"]
        if verbose:
            if not acc.get("ok"):
                print(f"{acc['n']:>2}. {acc['label']:28s} NOT USABLE: {acc.get('error', '')[:300]}")
                continue
            gpu = acc.get(quota_key())
            line = (f"{acc['n']:>2}. {acc['label']:28s} account {acc['user']:22s} {quota_name()} left "
                    f"{'?' if gpu is None else f'{gpu:5.1f} h'} | worker: {acc.get('status')}")
            if acc.get("failure"):
                line += f" ({acc['failure'][:150]})"
            if acc.get("status") == "unknown":
                line += f" ({acc.get('status_error', '')[:150]})"
            print(line)
    return ACCOUNTS


if ACCOUNTS:
    check_accounts()
    print(f"\n{sum(a.get('ok', False) for a in ACCOUNTS)} of {len(ACCOUNTS)} account(s) usable.")'''

MD3 = """### Cell 3 - The worker program (writes `bge_worker.py`)
The complete worker. Paste your Hugging Face token (write access) into `MY_HF_TOKEN = ""` below once, or leave it
empty and attach your Kaggle secret `HF_TOKEN` to this notebook: cell 5 then fills it in. You normally change
nothing else. The first line `%%writefile ...` must stay the first line."""

CELL3 = "%%writefile /kaggle/working/bge_worker.py\n" + worker

MD4 = """### Cell 4 - Check the file
A syntax error from an edit (with its line number) or a missing Hugging Face token shows here.
Ends with `FILE IS READY` or the reason it is not."""

CELL4 = r'''# Cell 4: check the file cell 3 wrote
import ast

FILE_OK, HF_FROM_SECRET = False, ""


def worker_jobs(source):
    """The JOBS list of the worker file: (view, corpus, shares) in order of priority."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "JOBS":
            return ast.literal_eval(node.value)
    raise AttributeError("the JOBS = [...] list is missing")


try:
    SOURCE = open(WORKER_FILE, encoding="utf-8").read()
    ast.parse(SOURCE)
    token = re.search(r'^MY_HF_TOKEN = "([^"]*)"', SOURCE, re.M)
    if token is None:
        raise AttributeError("the line MY_HF_TOKEN = \"...\" is missing")
    if not token.group(1).strip():
        try:
            from kaggle_secrets import UserSecretsClient
            HF_FROM_SECRET = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        except Exception:
            HF_FROM_SECRET = ""
    hf = token.group(1).strip() or HF_FROM_SECRET
    SECRETS.append(hf)
    JOBS = worker_jobs(SOURCE)
    print(f"file: {WORKER_FILE} ({len(SOURCE.splitlines())} lines, valid Python)")
    print("jobs, in order:", *[f"{c} [{v.replace('_', ' ')}], {n} shares" for v, c, n in JOBS], sep="\n  ")
    print("Hugging Face token:", "in the file" if token.group(1).strip() else
          ("from this notebook's secret HF_TOKEN" if hf else "MISSING"))
    if hf:
        from huggingface_hub import HfApi
        who = HfApi(token=hf).whoami()["name"]
        print("Hugging Face account of the token:", who)
        FILE_OK = True
    else:
        print('Paste your Hugging Face token into MY_HF_TOKEN = "" in cell 3 (or attach the secret HF_TOKEN), then run cells 3 and 4 again.')
except FileNotFoundError:
    print("The file is not there yet: run cell 3 first.")
except SyntaxError as error:
    print(f"SYNTAX ERROR in cell 3, line {error.lineno}: {error.msg}\n  {(error.text or '').rstrip()}")
except Exception as error:
    print("FILE CHECK FAILED:", hide(str(error)))
print("FILE IS READY" if FILE_OK else "FILE IS NOT READY: cell 5 will not start anything.")'''

MD5 = """### Cell 5 - Start the workers
For every usable account that is not already running (or waiting to run) the worker and still has GPU hours:
creates or updates the private notebook `<friend>/bge-m3-embedding-worker` in that account with GPU T4 x2 and
internet on, and starts it. Starts only when you run it yourself in the editor (never from *Save Version*)."""

CELL5 = r'''# Cell 5: start the worker on every account that is free (only when START_RUNS = True)
ACTIVE = ("running", "queued", "pending", "new")
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive")


def prepare(acc):
    """Folder with this account's copy of the worker and its kernel-metadata.json."""
    text = SOURCE
    if HF_FROM_SECRET:
        text = text.replace('MY_HF_TOKEN = ""', f'MY_HF_TOKEN = "{HF_FROM_SECRET}"', 1)
    text = text.replace('WORKER_LABEL = ""', f'WORKER_LABEL = "{acc["user"]}"', 1)
    if TEST_RUN:
        text = re.sub(r"^TEST_ID = None", 'TEST_ID = "bgecli1"', text, count=1, flags=re.M)
        text = re.sub(r"^TEST_MAX_CHUNKS = None", "TEST_MAX_CHUNKS = 2", text, count=1, flags=re.M)
        text = re.sub(r"^TEST_ROWS = None", "TEST_ROWS = 24", text, count=1, flags=re.M)
        text = re.sub(r"^TEST_ENGINE = None", 'TEST_ENGINE = "torch"', text, count=1, flags=re.M)
    folder = os.path.join(PUSH_DIR, acc["user"])
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "bge_worker.py"), "w", encoding="utf-8") as fh:
        fh.write(text)
    meta = {"id": f"{acc['user']}/{worker_slug()}", "title": worker_slug(), "code_file": "bge_worker.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_internet": True,
            "enable_gpu": not TEST_RUN and ACCELERATOR.lower().startswith("nvidia"),
            "enable_tpu": not TEST_RUN and ACCELERATOR.lower().startswith("tpu"),
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if not TEST_RUN:
        meta["machine_shape"] = ACCELERATOR
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return folder


if not START_RUNS:
    print("START_RUNS is False in cell 1: nothing started.")
elif RUN_TYPE != "Interactive":
    print(f"Not started: this is an automatic run of this notebook ({RUN_TYPE}). Run cell 5 yourself in the editor.")
elif not globals().get("FILE_OK"):
    print("Not started: cell 4 must end with FILE IS READY.")
else:
    started, skipped = [], []
    for acc in check_accounts(verbose=False):
        name = f"{acc['n']}. {acc.get('user') or acc['label']}"
        if not acc.get("ok"):
            skipped.append(f"{name}: not usable ({acc.get('error', '')[:120]})")
        elif acc.get("status") in ACTIVE:
            skipped.append(f"{name}: worker already {acc['status']}")
        elif not TEST_RUN and acc.get(quota_key()) is not None and acc[quota_key()] < MIN_GPU_HOURS_LEFT:
            skipped.append(f"{name}: only {acc[quota_key()]:.1f} {quota_name()} hours left this week")
        else:
            print("=" * 100 + f"\n{name}")
            args = ["kernels", "push", "-p", prepare(acc)]
            if not TEST_RUN:
                args += ["--accelerator", ACCELERATOR]
            code, text = cli(acc["key"], *args, timeout=600)
            if code == 0 and not re.search(r"error|failed|invalid|not allowed|verif", text, re.I):
                time.sleep(20)
                try:
                    state = account_info(acc["key"], worker_slug()).get("status")
                except Exception as error:
                    state = f"? ({hide(str(error))[:120]})"
                started.append(f"{name}: started (now {state}) -> https://www.kaggle.com/code/{acc['user']}/{worker_slug()}")
            else:
                skipped.append(f"{name}: PUSH FAILED (see the output above; a phone-verified account is needed for GPU)")
    print("=" * 100)
    print(f"STARTED {len(started)}:", *started, sep="\n  ")
    print(f"NOT STARTED {len(skipped)}:", *skipped, sep="\n  ")
    print("\nThe workers run on Kaggle by themselves (up to 12 h each); you can close this notebook.")'''

MD6 = """### Cell 6 - Progress
The whole job as it stands on Hugging Face (done chunks, shares being worked on, notebooks working now) and
the state of every account's worker. Run it as often as you like; it changes nothing."""

CELL6 = r'''# Cell 6: progress of the whole job, and every account's worker
import datetime, math
from huggingface_hub import HfApi

REPO = "mostafabehroozi/non-math_ds"
MODEL_NAME = re.search(r'"name": "([^"]+)"', open(WORKER_FILE, encoding="utf-8").read()).group(1)
ROOT = "_test/bgecli1/" if TEST_RUN else ""
N_ROWS = {"Nemotron-Science-v1": 226334, "OpenScienceReasoning-2": 1600812}
CHUNK_ROWS = {"question": 10_000, "full_chain": 1_000}
TAG = {"question": "", "full_chain": "_full_chain"}
JOBS = worker_jobs(open(WORKER_FILE, encoding="utf-8").read())

hf_api = HfApi(token=globals().get("HF_FROM_SECRET") or None)
files = {f.path for f in hf_api.list_repo_tree(REPO, repo_type="dataset", recursive=True, path_in_repo=ROOT or None)
         if getattr(f, "size", None) is not None}
now = time.time()
emb = f"{ROOT}embeddings/{MODEL_NAME}/"
print(f"model: {MODEL_NAME}")
print("benchmarks (MMLU-Pro, GPQA questions):",
      "done" if any(p.startswith(f"{ROOT}benchmark_embeddings/{MODEL_NAME}/") and p.endswith("manifest.json") for p in files) else "to do")
for view, corpus, shares in JOBS:
    name = f"{corpus} [{view.replace('_', ' ')}]"
    if f"{emb}embedding_{corpus}{TAG[view]}_with_{MODEL_NAME}.npy" in files:
        print(f"{name}: DONE (merged)")
        continue
    parts = sum(p.startswith(f"{emb}{corpus}{TAG[view]}_parts/part_") and p.endswith(".npy") for p in files)
    total = math.ceil(N_ROWS[corpus] / CHUNK_ROWS[view])
    held = {p.split("/")[-1].split("__")[0] for p in files
            if p.startswith(f"{ROOT}claims/{MODEL_NAME}/{view}/{corpus}/") and p.count("__") >= 2
            and int(p.split("__")[1]) > now}
    print(f"{name}: {parts}" + ("" if TEST_RUN else f"/{total} chunks ({100 * parts / total:.1f}%)")
          + f" | {len(held)} of {shares} shares being worked on now")
print("\nnotebooks working now:")
fresh = 0
for p in sorted(p for p in files if p.startswith(f"{ROOT}status/workers/")):
    st = json.loads(open(hf_api.hf_hub_download(REPO, p, repo_type="dataset"), encoding="utf-8").read())
    seen = datetime.datetime.fromisoformat(st.get("last_seen", st.get("started_at")))
    age = (datetime.datetime.now(datetime.timezone.utc) - seen).total_seconds() / 60
    if age < 90 and not st.get("finished_at"):
        fresh += 1
        print(f"  {st.get('worker')}: on {st.get('task')}, {st.get('chunks', 0)} chunk(s) done, "
              f"{st.get('tokens_per_second')} tok/s, last sign of life {age:.0f} min ago")
if not fresh:
    print("  none")
if ACCOUNTS:
    print("\naccounts:")
    check_accounts()'''

MD7 = """### Cell 7 - Logs of the workers (why something does not work)
For every account (or only `LOG_ACCOUNT` in cell 1; 0 = all): the worker's state and its log. A running worker's
log is followed live for `LOG_SECONDS`; a finished, failed or stopped one gives its whole saved log. Every log is
saved to `/kaggle/working/worker_logs/` (download it from the Output panel), the newest `LOG_LAST_LINES` lines are
shown, and lines that mention an error (Traceback, Error, OOM, Killed, failed, ...) are listed.
The workers also upload their own log to Hugging Face (`logs/<notebook>.txt`), so it can be read from anywhere."""

CELL7 = r'''# Cell 7: state and log of every account's worker
PROBLEM = r"traceback|error|exception|out of memory|oom|killed|failed|refused|denied|not enough|crash|stopp"
LOG_DIR = "/kaggle/working/worker_logs"
os.makedirs(LOG_DIR, exist_ok=True)
chosen = [a for a in ACCOUNTS if a.get("user") and (LOG_ACCOUNT in (0, None) or a["n"] == LOG_ACCOUNT)]
if not chosen:
    print("No usable account: run cell 2 first (and check LOG_ACCOUNT in cell 1; 0 = all accounts).")
for acc in chosen:
    kernel = f"{acc['user']}/{worker_slug()}"
    try:
        info = account_info(acc["key"], worker_slug())
    except Exception as error:
        info = {"status": f"? ({hide(str(error))[:150]})"}
    state = info.get("status")
    print("=" * 100 + f"\n{acc['n']}. {kernel} | worker: {state}" + (f" | Kaggle says: {info['failure']}" if info.get("failure") else ""))
    if state == "none":
        print("   never started on this account (run cell 5)")
        continue
    live = state in ("running", "queued")
    args = ["kernels", "logs", kernel] + (["--follow"] if live else [])
    code, text = cli(acc["key"], *args, timeout=LOG_SECONDS if live else 300, quiet=True)
    lines = []
    for line in text.splitlines():   # the log comes as JSON lines or as plain text
        try:
            item = json.loads(line)
            lines.append(str(item.get("data", item) if isinstance(item, dict) else item).rstrip())
        except Exception:
            lines.append(line.rstrip())
    lines = [l for l in lines if l.strip()]
    path = os.path.join(LOG_DIR, f"{acc['user']}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"   {len(lines):,} log lines saved to {path}" + (" (live, still running)" if live else ""))
    problems = [(i, l) for i, l in enumerate(lines, 1) if re.search(PROBLEM, l, re.I)]
    if problems:
        print(f"   {len(problems)} line(s) mention a problem; the newest:")
        for i, l in problems[-15:]:
            print(f"   {i:>6}: {l[:250]}")
    print("   --- newest lines ---")
    for l in lines[-LOG_LAST_LINES:]:
        print("   " + l[:300])'''

MD8 = """### Cell 8 - Stop every worker
Only when `STOP_ALL = True` in cell 1 (and you run it yourself). Every worker started before this moment, on any
account, frees its share and ends within about 10 minutes (it checks the file `control/stop.json` on Hugging Face).
Workers you start later with cell 5 are not affected, so set `STOP_ALL = False` again and use cell 5 as usual.
The stop file is shared with the earlier Qwen workers: any of them still running stops too."""

CELL8 = r'''# Cell 8: stop every running worker (only when STOP_ALL = True in cell 1)
import datetime
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = "_test/bgecli1/" if TEST_RUN else ""
if not STOP_ALL:
    print("STOP_ALL is False in cell 1: nothing stopped.")
elif os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") != "Interactive":
    print("Not stopped: this is an automatic run of this notebook. Run cell 8 yourself in the editor.")
else:
    source = open(WORKER_FILE, encoding="utf-8").read()
    hf = re.search(r'^MY_HF_TOKEN = "([^"]*)"', source, re.M).group(1).strip() or globals().get("HF_FROM_SECRET", "")
    if not hf:
        print("No Hugging Face token: paste it into cell 3 or attach the secret HF_TOKEN, then run cells 3-4 again.")
    else:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        ops = [CommitOperationAdd(f"{ROOT}control/stop.json",
                                  json.dumps({"stop_before": now, "by": "control notebook"}).encode())]
        HfApi(token=hf).create_commit("mostafabehroozi/non-math_ds", ops, repo_type="dataset",
                                      commit_message="control notebook: stop all workers")
        print(f"STOP sent at {now}: every worker started before this moment ends within ~10 minutes.")
        print("\nSet STOP_ALL = False in cell 1 again. Run cell 2 later to see the workers end.")'''

if TPU:  # the TPU v5e-8 variant: same worker program, other notebook name, accelerator and quota
    def sub(text, old, new):
        assert text.count(old) == 1, old
        return text.replace(old, new)
    MD0 = sub(MD0, "# BAAI/bge-m3 workers through the Kaggle CLI (question statements only)",
              "# BAAI/bge-m3 workers on TPU v5e-8 through the Kaggle CLI (question statements only)")
    MD0 = sub(MD0, "on **GPU T4 x2**, using **their** weekly GPU hours.",
              "on **TPU v5e-8**, using **their** weekly TPU hours (separate from GPU hours). On the TPU the worker puts "
              "**one whole copy of the model on each of the 8 TPU chips**, and every chip embeds its own share of each "
              "batch at the same time (data parallel, mesh 8 x 1).")
    MD0 = sub(MD0, "the GPU hours left this week", "the TPU hours left this week")
    MD0 = sub(MD0, "still has GPU hours.", "still has TPU hours.")
    MD0 = sub(MD0, "**Friend accounts need** a phone-verified Kaggle account (needed for GPU and internet).",
              "**Friend accounts need** a phone-verified Kaggle account that also passed Kaggle's **identity check** "
              "(needed for TPU). It can run next to the GPU control notebook: the TPU worker is a separate notebook "
              "(`bge-m3-embedding-worker-tpu`) and all workers share the work through Hugging Face.")
    CELL1 = sub(CELL1, 'WORKER_NOTEBOOK = "bge-m3-embedding-worker"', 'WORKER_NOTEBOOK = "bge-m3-embedding-worker-tpu"')
    CELL1 = sub(CELL1, """ACCELERATOR = "NvidiaTeslaT4"   # GPU T4 x2. "TpuV5E8" = TPU v5e-8 (only accounts that passed Kaggle's identity check)""",
                """ACCELERATOR = "TpuV5E8"        # TPU v5e-8: 8 chips, one model copy per chip (only accounts that passed Kaggle's identity check)""")
    CELL1 = sub(CELL1, "MIN_GPU_HOURS_LEFT = 2.0        # cell 5 skips an account with fewer GPU hours left this week",
                "MIN_GPU_HOURS_LEFT = 2.0        # cell 5 skips an account with fewer TPU hours left this week")
    MD2 = sub(MD2, "its GPU hours left this week", "its TPU hours left this week")
    MD5 = sub(MD5, "still has GPU hours:", "still has TPU hours:")
    MD5 = sub(MD5, "`<friend>/bge-m3-embedding-worker` in that account with GPU T4 x2",
              "`<friend>/bge-m3-embedding-worker-tpu` in that account with TPU v5e-8")

cells = [("markdown", MD0), ("markdown", MD1), ("code", CELL1), ("markdown", MD2), ("code", CELL2),
         ("markdown", MD3), ("code", CELL3), ("markdown", MD4), ("code", CELL4), ("markdown", MD5), ("code", CELL5),
         ("markdown", MD6), ("code", CELL6), ("markdown", MD7), ("code", CELL7), ("markdown", MD8), ("code", CELL8)]
nb_cells = []
for kind, text in cells:
    lines = text.split("\n")
    src = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    cell = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb_cells.append(cell)
nb = {"cells": nb_cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False}},
      "nbformat": 4, "nbformat_minor": 4}
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(nb, fh, indent=1, ensure_ascii=False)
    fh.write("\n")
print(OUT, len(nb_cells), "cells")
