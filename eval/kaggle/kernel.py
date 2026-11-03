"""
Kaggle kernel: run the DB Agent against REAL local open-weights models on a GPU, fully offline.

For each Qwen2.5-Instruct size it (1) starts eval/kaggle/hf_server.py, an OpenAI-compatible server
around the model, (2) runs the normal eval/evaluate.py against it with LLM_PROVIDER=local, exactly as a
user would against Ollama, and (3) saves the scores. Nothing in the agent is special-cased for the test.

build_bundle.py replaces `MODE = None` below with "smoke" (tiny 0.5B model: proves the whole pipeline in a
few minutes) or "full" (3B and 7B: the numbers worth reporting). Always run smoke first.
Any failing step raises, so Kaggle reports ERROR instead of COMPLETE.
"""
import glob  # find files by pattern
import json  # read and write the score files
import os  # folders and environment variables
import shutil  # copy files and delete folders
import subprocess  # run shell commands and the model server
import sys  # the path of this Python
import time  # timers and sleeping
import urllib.request  # ping the model server
import zipfile  # unpack the bundle

MODE = None  # build_bundle.py replaces this with 'smoke' or 'full'

matches = glob.glob("/kaggle/input/**/dbagent-bundle.dat", recursive=True)  # look for the uploaded bundle anywhere under /kaggle/input
if not matches:  # the dataset was not attached to this kernel
    raise FileNotFoundError("dbagent-bundle.dat not found under /kaggle/input/**")  # stop with a clear message
print("bundle:", matches[0], "| mode:", MODE, flush=True)  # log which bundle and mode we are using

WORK = "/kaggle/working/db-agent"  # where the code is unpacked
os.makedirs(WORK, exist_ok=True)  # create the folder
with zipfile.ZipFile(matches[0]) as zf:  # open the bundle
    zf.extractall(WORK)  # unpack everything into the work folder
os.chdir(WORK)  # run from there so relative paths work
os.environ["HF_HUB_OFFLINE"] = "1"          # models are local folders; never try the network
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # same for the transformers library
OUT = "/kaggle/working"  # everything we want to download afterwards goes here
PORT = 8000  # the model server listens on this port


def sh(name, cmd, check=True):  # run a shell command, keep its log, and fail loudly
    """Run a shell command, tee its output to a log file, and raise if it fails."""
    log = f"{OUT}/{name}_log.txt"  # one log file per step
    rc = subprocess.run(f"set -o pipefail; {{ {cmd}; }} 2>&1 | tee {log}", shell=True, executable="/bin/bash").returncode  # run it (tee writes the log while still printing)
    print(f"[{name}] exit {rc}", flush=True)  # show the step's exit code
    if rc and check:  # a failed step stops the whole kernel
        raise RuntimeError(f"step '{name}' failed (exit {rc}); see {log}")  # name the step and the log to read
    return rc  # let callers see the code if they asked not to fail


# ---- environment diagnostics (this is what the smoke run is for)
sh("diagnose", "nvidia-smi || echo 'NO GPU VISIBLE'; python -c \""
   "import torch, platform; print('python', platform.python_version(), '| torch', torch.__version__, "
   "'| cuda', torch.cuda.is_available(), '| gpus', torch.cuda.device_count())\"; "
   "pip list 2>/dev/null | grep -iE '^(openai|sqlparse|python-dotenv|transformers|accelerate|torch|pydantic|httpx|jiter) '; "
   "echo '--- /kaggle/input tree:'; find /kaggle/input -maxdepth 5 -type d | head -40")

# ---- python packages the agent needs (use the image's copy if present, else the bundled wheels)
if subprocess.run([sys.executable, "-c", "import openai, sqlparse, dotenv"], capture_output=True).returncode:
    sh("pip", "pip install --no-index --find-links wheels openai sqlparse python-dotenv")  # install from the bundled wheel files, no internet needed
sh("imports", f"{sys.executable} -c \"import openai, sqlparse, dotenv; print('openai', openai.__version__)\"")  # prove the packages import before going further

VARIANTS = {"smoke": [("0.5b-instruct", "qwen2.5:0.5b")],  # which Qwen sizes to test: smoke = tiny, full = 3B and 7B
            "full": [("3b-instruct", "qwen2.5:3b"), ("7b-instruct", "qwen2.5:7b")]}.get(MODE)
if not VARIANTS:  # MODE was never set
    raise RuntimeError("MODE must be 'smoke' or 'full' (build_bundle.py sets it)")  # build_bundle.py is supposed to set it


def find_model(variant):  # find the folder of an attached model
    hits = glob.glob(f"/kaggle/input/**/transformers/{variant}/*/config.json", recursive=True)  # look for its config.json under /kaggle/input
    if not hits:  # the model was not attached
        raise FileNotFoundError(f"model files for '{variant}' not found; attached models: "  # say what was attached instead
                                f"{glob.glob('/kaggle/input/*/*/*/*', recursive=False)}")
    return os.path.dirname(hits[0])  # the folder that holds config.json


def wait_ready(proc, timeout_s=1500):  # wait until the model server answers
    deadline = time.time() + timeout_s  # give up after this many seconds
    while time.time() < deadline:  # keep checking
        if proc.poll() is not None:  # the server process already died
            raise RuntimeError(f"model server exited early with code {proc.returncode}; see the server log")  # fail now instead of waiting
        try:  # ask the server which models it has
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3).status == 200:  # a 200 answer means it is ready
                return  # ready
        except Exception:
            time.sleep(5)  # not ready yet: wait and try again
    raise TimeoutError("model server did not become ready in time")  # it never came up


summary = {}  # the scores for each model
for variant, label in VARIANTS:  # test one model size at a time
    model_dir = find_model(variant)  # find its files
    print(f"\n===== {label}  ({model_dir}) =====", flush=True)  # announce which model is next
    server_log = open(f"{OUT}/server_{label.replace(':', '_')}.log", "w")  # the server's output goes to its own log file
    t0 = time.time()  # start timing the model load
    server = subprocess.Popen([sys.executable, "eval/kaggle/hf_server.py", "--model-dir", model_dir,  # start the model server in the background
                               "--name", label, "--port", str(PORT)], stdout=server_log, stderr=subprocess.STDOUT)
    try:  # make sure the server is always shut down afterwards
        wait_ready(server)  # wait for the model to load onto the GPUs
        print(f"model loaded in {time.time() - t0:.0f} s", flush=True)  # report how long loading took
        env = f"LLM_PROVIDER=local LLM_BASE_URL=http://127.0.0.1:{PORT}/v1 LLM_MODEL={label} LLM_TIMEOUT=900 PYTHONUNBUFFERED=1"  # point the agent at the local server, exactly like Ollama
        t1 = time.time()  # start timing the evaluation
        sh(f"eval_{label.replace(':', '_')}", f"{env} {sys.executable} eval/evaluate.py")  # run the normal evaluation script against it
        elapsed = time.time() - t1  # how long the evaluation took
    finally:
        server.terminate()  # stop the server
        try:  # give it half a minute to exit
            server.wait(timeout=30)  # wait for it to exit
        except subprocess.TimeoutExpired:
            server.kill()  # force it if it refuses
        server_log.close()  # close the log file
        time.sleep(5)                      # let the GPU memory be released before the next model
    results = json.load(open("eval/results.json", encoding="utf-8"))  # read the scores the evaluation wrote
    shutil.copy("eval/results.json", f"{OUT}/results_{label.replace(':', '_')}.json")  # keep a copy named after the model
    summary[label] = dict(results["summary"], eval_seconds=round(elapsed), load_seconds=round(t1 - t0))  # add the timings to the scores
    print(label, summary[label], flush=True)  # show this model's result in the log

json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)  # save the combined scores for all models
os.chdir(OUT)  # leave the work folder so it can be deleted
shutil.rmtree(WORK)                        # keep the output listing to results, logs and the summary
print("done", json.dumps(summary), flush=True)  # the final line in the log
