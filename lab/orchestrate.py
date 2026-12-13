"""Runs the lab unattended on a rented GPU machine (fork, lab/; started by lab/remote.sh).

It starts the model and speech servers, makes the caller's audio, runs every experiment in lab/plan.json with the
scripted caller, and pushes results to the lab-results branch of LAB_REPO as it goes (status.json every few minutes).
When the plan is done it waits for more experiments in <run>/queue.json on that branch, until LAB_IDLE_MIN minutes
pass with nothing new or LAB_HOURS run out; then it pushes the last results and, given VAST_API_KEY, destroys its
own machine so nothing keeps billing. Secrets are only read from the environment and are scrubbed from every log it pushes."""
import json, os, shutil, signal, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lab"))
import report  # noqa: E402

E = os.environ
RUN = E.get("LAB_RUN") or time.strftime("%Y%m%d-%H%M", time.gmtime())
RES = Path("/root/res")
OUT = RES / RUN
LOGS = Path("/root/logs")
AUDIO = Path("/root/audio")
BIN = Path.home() / ".local/bin"
UV, LK = str(BIN / "uv"), str(BIN / "livekit-server")
LK_URL = "https://github.com/livekit/livekit/releases/download/v1.13.1/livekit_1.13.1_linux_amd64.tar.gz"
REPO = E.get("LAB_REPO", "arvidkarthik2000-hue/open-cascade")
START = time.time()
DEADLINE = START + float(E.get("LAB_HOURS", "4")) * 3600
IDLE_S = float(E.get("LAB_IDLE_MIN", "30")) * 60
SECRETS = sorted({v for k, v in E.items() if k.endswith(("_KEY", "_TOKEN", "_PAT", "_SECRET")) and len(v) >= 12},
                 key=len, reverse=True)
KEYS_PASSED = ("SARVAM_API_KEY", "CARTESIA_API_KEY", "DEEPGRAM_API_KEY", "ELEVEN_API_KEY", "HF_TOKEN")
AGENT_ENV = {"LIVEKIT_URL": "ws://127.0.0.1:7880", "LIVEKIT_API_KEY": "devkey", "LIVEKIT_API_SECRET": "secret",
             "MODEL_BASE_URL": "http://127.0.0.1:8000/v1", "MODEL_NAME": "call"}
WEIGHTS = E.get("LAB_WEIGHTS", "ego-ai/Gemma-4-31B-Persona-Voice-W4A16")
SERVERS = {  # name -> (command, extra environment, health URL)
    "vllm": (["sh", "serve/vllm.sh", WEIGHTS], {"GPU_MEM": E.get("LAB_GPU_MEM", "0.70"), "MAX_LEN": "6144",
              # FlashInfer's sampler compiles a CUDA kernel at start, which fails against the image's CUDA 12.8 headers
              "VLLM_USE_FLASHINFER_SAMPLER": "0"},
             "http://127.0.0.1:8000/v1/models"),
    # aiden (Qwen3-TTS, Apache-2.0), not the default Breeze TTS 2: its terms (non-commercial) are the user's to accept
    "speech": (["sh", "serve/speech.sh", "cuda", "--stt", "--tts", "", "--voice", "aiden"], {}, "http://127.0.0.1:8301/health"),
    "speech_ryan": (["sh", "serve/speech.sh", "cuda", "--tts", "", "--voice", "ryan"], {}, "http://127.0.0.1:8301/health"),
    "maya": (["sh", "serve/maya_tts.sh"], {"PORT": "8302"}, "http://127.0.0.1:8302/health"),
    # the English recognizer alone (Parakeet), next to Maya, for English calls on Maya's voice
    "stt_en": (["sh", "serve/speech.sh", "cuda", "--stt", "--port", "8304"], {}, "http://127.0.0.1:8304/health"),
    "indic_stt": (["sh", "serve/indic_stt.sh", "--language", "ta", "--backend",
                   "indicconformer" if E.get("HF_TOKEN") else "whisper"], {}, "http://127.0.0.1:8303/health"),
    "indic_stt_whisper": (["sh", "serve/indic_stt.sh", "--language", "ta", "--backend", "whisper"], {},
                          "http://127.0.0.1:8303/health"),
    # IndicConformer with its CTC decoder: one pass, against RNNT's step-by-step search
    "indic_stt_ctc": (["sh", "serve/indic_stt.sh", "--language", "ta", "--backend", "indicconformer", "--decoder", "ctc"],
                      {}, "http://127.0.0.1:8303/health"),
    "livekit": ([LK, "--dev", "--bind", "127.0.0.1", "--node-ip", "127.0.0.1"], {}, "http://127.0.0.1:7880"),
}
running = {}
status = {"run": RUN, "phase": "starting", "done": [], "failed": {}, "skipped": {}, "started": time.strftime("%H:%M:%S")}
last_push = 0.0


def redact(text):
    for s in SECRETS:
        text = text.replace(s, "***")
    return text


def say(msg):
    line = time.strftime("%H:%M:%S ") + redact(str(msg))
    print(line, flush=True)
    with open(LOGS / "lab.log", "a") as f:
        f.write(line + "\n")
    try:  # the container's own log, which Vast's API serves: a second way to read the run
        with open("/proc/1/fd/1", "a") as f:
            f.write("".join(f"[lab] {part}\n" for part in line.splitlines()))
    except OSError:
        pass


def git(*args, check=False):
    return subprocess.run(["git", "-C", str(RES), *args], capture_output=True, text=True, check=check)


def setup_results():
    """the lab-results branch, cloned (public: no token needed to read it, so queue.json works either way); with no
    GH_PAT the results go to the container log instead (lab/dump.py), and nothing is pushed"""
    if E.get("GH_PAT"):
        owner = REPO.split("/")[0]
        cred = Path.home() / ".git-credentials"
        cred.write_text(f"https://{owner}:{E['GH_PAT']}@github.com\n")
        cred.chmod(0o600)
    else:
        E["LAB_DUMP_ALWAYS"] = "1"  # the callers' environment: every finished experiment into the container log
        say("no GH_PAT: results go to the container log (lab/dump.py), not to GitHub")
    for k, v in (("user.name", "open-cascade lab"), ("user.email", "lab@localhost")) + (
            (("credential.helper", "store"),) if E.get("GH_PAT") else ()):
        subprocess.run(["git", "config", "--global", k, v], check=True)
    RES.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("remote", "add", "origin", f"https://github.com/{REPO}.git")
    if git("fetch", "-q", "origin", "lab-results").returncode == 0:
        git("checkout", "-q", "-B", "lab-results", "FETCH_HEAD")
    else:  # the first run: a branch with no history of its own
        git("symbolic-ref", "HEAD", "refs/heads/lab-results")
    OUT.mkdir(parents=True, exist_ok=True)


def bootstrap():
    """uv, livekit-server and the agent's environment; a failure here is pushed like any other"""
    steps = [("uv", f"command -v {UV} || curl -LsSf https://astral.sh/uv/install.sh | sh"),
             ("livekit-server", f"test -x {LK} || (mkdir -p {BIN} && curl -sSL -o /tmp/lk.tgz {LK_URL} && "
                                f"tar xzf /tmp/lk.tgz -C {BIN} livekit-server)"),
             ("agent environment", f"{UV} sync --frozen")]
    for name, cmd in steps:
        r = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, env={**E, "PATH": f"{BIN}:{E['PATH']}"})
        say(f"bootstrap {name}: exit {r.returncode} {r.stderr.strip()[-500:]}")
        if r.returncode:
            raise RuntimeError(f"bootstrap failed at {name}")


def push(msg, force=False):
    global last_push
    if not force and time.time() - last_push < 120:
        return
    status.update(elapsed_min=round((time.time() - START) / 60, 1), updated=time.strftime("%H:%M:%S"), gpu=gpu_memory())
    (OUT / "status.json").write_text(json.dumps(status, indent=1))
    log = (LOGS / "lab.log").read_text(errors="replace").splitlines()[-300:] if (LOGS / "lab.log").exists() else []
    (OUT / "lab.log").write_text(redact("\n".join(log)) + "\n")
    if not E.get("GH_PAT"):
        return  # no token: lab/dump.py carries the results
    git("add", "-A")
    git("commit", "-qm", msg)
    for _ in range(4):
        if git("push", "-q", "origin", "HEAD:lab-results").returncode == 0:
            last_push = time.time()
            return
        git("pull", "-q", "--rebase", "origin", "lab-results")
        time.sleep(5)
    say("push failed")


def gpu_memory():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def healthy(url):
    """the server answers: any status below 500 counts, since a server without that health path answers 404"""
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status < 500
    except urllib.error.HTTPError as e:
        return e.code < 500
    except Exception:  # noqa: BLE001 — not listening yet
        return False


def health_note(url):
    """what a server's health page says about itself, when it says more than ok (serve/indic_stt.py: backend, decoder,
    where ONNX Runtime put the model)"""
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            body = r.read(400).decode(errors="replace").strip()
    except Exception:  # noqa: BLE001
        return ""
    return "" if body.lower() in ("", "ok") else f": {body[:240]}"


def log_tail(name, n=3):
    path = LOGS / f"{name}.log"
    if not path.exists():
        return "(no log yet)"
    lines = [l.strip()[-200:] for l in path.read_text(errors="replace").replace("\r", "\n").splitlines() if l.strip()]
    return " | ".join(lines[-n:])


def start(name):
    if name in running and running[name].poll() is None:
        return
    cmd, extra, _ = SERVERS[name]
    say(f"starting {name}")
    running[name] = subprocess.Popen(cmd, cwd=ROOT, env={**E, **extra}, start_new_session=True,
                                     stdout=open(LOGS / f"{name}.log", "a"), stderr=subprocess.STDOUT)


def wait(name, timeout):
    url = SERVERS[name][2]
    end = time.time() + timeout
    began, told = time.time(), time.time()
    while time.time() < end:
        if healthy(url):
            say(f"{name} ready after {(time.time() - began) / 60:.1f} min ({gpu_memory()}){health_note(url)}")
            return True
        if running[name].poll() is not None:
            break
        time.sleep(5)
        if time.time() - told > 120:
            told = time.time()
            say(f"waiting for {name} ({(time.time() - began) / 60:.0f} min, {gpu_memory()}): {log_tail(name)}")
        push(f"waiting for {name}")
    lines = (LOGS / f"{name}.log").read_text(errors="replace").splitlines()
    causes = [l for l in lines if any(w in l for w in ("Error", "error:", "memory", "Memory", "Exception", "assert"))]
    say(f"{name} did not come up:\n" + "\n".join(causes[-25:] + ["--- last lines:"] + lines[-15:]))
    return False


def stop(name):
    p = running.pop(name, None)
    if p and p.poll() is None:
        say(f"stopping {name}")
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        time.sleep(3)


def port_free(port):
    import socket
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def caller_audio(code, voice, url="http://127.0.0.1:8302"):
    out = AUDIO / code
    r = subprocess.run([UV, "run", "--frozen", "python", "lab/make_audio.py", "--script", f"lab/scripts/{code}.json",
                        "--out", str(out), "--voice", voice, "--url", url], cwd=ROOT, capture_output=True, text=True,
                       timeout=1800, env=E)
    say(f"caller audio {code} ({url}): {r.returncode} {r.stdout.strip()[-300:]} {r.stderr.strip()[-600:]}")
    if r.returncode:
        shutil.rmtree(out, ignore_errors=True)  # a half-made set would skip lines
    return r.returncode == 0


def all_caller_audio():
    """Maya 2 Native (Nakul, a male voice) for all three; if it will not start: Qwen3-TTS's ryan for English, and
    Sarvam's API for Tamil and Hindi when there is a key"""
    start("maya")
    if wait("maya", 1800):
        for code in ("en", "ta", "hi"):
            caller_audio(code, "Nakul")
    stop("maya")
    if not (AUDIO / "en").exists():
        start("speech_ryan")
        if wait("speech_ryan", 1800):
            caller_audio("en", "ryan", "http://127.0.0.1:8301")
        stop("speech_ryan")
    for code in ("ta", "hi"):
        if not (AUDIO / code).exists() and E.get("SARVAM_API_KEY"):
            caller_audio(code, "shubh", "sarvam")


def experiment(group, exp, calls):
    folder = OUT / exp["id"]
    folder.mkdir(parents=True, exist_ok=True)
    env = {**AGENT_ENV, **group.get("base", {}), **exp.get("env", {})}
    (folder / "env.json").write_text(json.dumps(env, indent=1))  # no secrets: those are only in E
    for k in KEYS_PASSED:
        if E.get(k):
            env[k] = E[k]
    while not port_free(8081):  # the last agent's health port
        time.sleep(1)
    alog = LOGS / f"agent-{exp['id']}.log"
    agent = subprocess.Popen([UV, "run", "--frozen", "python", "agent.py", "start"], cwd=ROOT,
                             env={**{k: v for k, v in E.items() if k in ("PATH", "HOME", "HF_HOME", "HF_TOKEN")}, **env},
                             start_new_session=True, stdout=open(alog, "w"), stderr=subprocess.STDOUT)
    try:
        end = time.time() + 240
        while time.time() < end and "registered worker" not in alog.read_text(errors="replace"):
            if agent.poll() is not None:
                raise RuntimeError("the agent stopped")
            time.sleep(1)
        else:
            if "registered worker" not in alog.read_text(errors="replace"):
                raise RuntimeError("the agent did not register")
        r = subprocess.run([UV, "run", "--frozen", "python", "lab/caller.py", "--script", f"lab/scripts/{group['script']}.json",
                            "--audio", str(AUDIO / group["script"]), "--calls", str(calls), "--out", str(folder),
                            "--tag", exp["id"], "--record", "1"], cwd=ROOT, capture_output=True, text=True,
                           timeout=calls * 480, env={**E, **AGENT_ENV})
        (folder / "caller.txt").write_text(redact(r.stdout[-8000:] + r.stderr[-4000:]))
        if r.returncode:
            raise RuntimeError(f"caller exited {r.returncode}")
    finally:
        if agent.poll() is None:
            os.killpg(agent.pid, signal.SIGTERM)
            try:
                agent.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(agent.pid, signal.SIGKILL)
        keep = [l for l in alog.read_text(errors="replace").splitlines()
                if any(w in l for w in (" turn:", "reply gap", "error", "Error", "Traceback", "language", "prompt:"))]
        (folder / "agent.log").write_text(redact("\n".join(keep[-400:])) + "\n")
    wav = folder / "call1.wav"
    if wav.exists() and shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "libopus", "-b:a", "32k",
                        str(folder / "call1.ogg")])
        wav.unlink()
    row = report.summarize(folder)
    say(f"{exp['id']}: median {row['gap_median']} p90 {row['gap_p90']} missed {row['missed']} "
        f"cut-in {row['cut_into_pause']}")


def write_report():
    rows = [report.summarize(d) for d in sorted(OUT.iterdir()) if d.is_dir() and any(d.glob("call*.json"))]
    (OUT / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (OUT / "report.md").write_text(f"# Lab run {RUN}\n\nGPU: {gpu_memory()}\n\n" + report.table(rows) + "\n")
    for r in rows:  # into the container log too: readable through Vast's API even when GitHub pushes stop
        say("ROW " + json.dumps({k: r[k] for k in ("experiment", "replies", "missed", "gap_median", "gap_p90", "gap_max",
                                                   "cut_into_pause", "cut_in_other", "hello_median", "stages")}))


def run_group(group, exps, calls):
    missing = [k for k in group.get("needs", []) if not E.get(k)]
    if missing:
        for x in exps:
            status["skipped"][x["id"]] = f"needs {', '.join(missing)}"
        say(f"skipping {group['name']}: needs {missing}")
        return
    for name in [n for n in list(running) if n not in ("vllm", "livekit", *group.get("servers", []))]:
        stop(name)
    for name in group.get("servers", []):
        start(name)
    for name in group.get("servers", []):
        if not wait(name, 1800):
            for x in exps:
                status["failed"][x["id"]] = f"{name} did not start"
            return
    for x in exps:
        if time.time() > DEADLINE:
            return
        status["phase"] = x["id"]
        push(f"running {x['id']}", force=True)
        try:
            experiment(group, x, calls)
            status["done"].append(x["id"])
        except Exception as e:  # noqa: BLE001 — one experiment's failure must not stop the run
            status["failed"][x["id"]] = redact(str(e))
            say(f"{x['id']} failed: {e}")
        write_report()
        push(f"{x['id']} done", force=True)


def destroy_self():
    cid = E.get("CONTAINER_ID") or E.get("VAST_CONTAINERLABEL", "").replace("C.", "")
    if not (cid and E.get("VAST_API_KEY")):
        say("no CONTAINER_ID or VAST_API_KEY: not destroying myself")
        return
    req = urllib.request.Request(f"https://console.vast.ai/api/v0/instances/{cid}/", method="DELETE",
                                 headers={"Authorization": f"Bearer {E['VAST_API_KEY']}"})
    try:
        urllib.request.urlopen(req, timeout=30)
    except Exception as e:  # noqa: BLE001
        say(f"self-destroy failed: {e}")


def main():
    LOGS.mkdir(exist_ok=True)
    AUDIO.mkdir(exist_ok=True)
    E["PATH"] = f"{BIN}:{E.get('PATH', '')}"
    setup_results()
    status["phase"] = "bootstrap"
    push("booted", force=True)
    try:
        bootstrap()
    except Exception as e:  # noqa: BLE001
        status["phase"] = f"bootstrap failed: {e}"
        push("bootstrap failed", force=True)
        destroy_self()
        return
    plan = json.loads((ROOT / "lab" / E.get("LAB_PLAN", "plan.json")).read_text())
    calls = int(E.get("LAB_CALLS", plan.get("calls", 3)))
    say(f"run {RUN}: {gpu_memory()}; keys: {[k for k in KEYS_PASSED if E.get(k)]}")
    start("livekit")
    start("vllm")
    status["phase"] = "model"
    if not wait("vllm", 3600):
        status["phase"] = "the model server did not start"
        push("model failed", force=True)
        destroy_self()
        return
    status["phase"] = "caller audio"  # after the model is up: vLLM aborts if memory changes while it starts
    all_caller_audio()
    status["caller_audio"] = sorted(p.name for p in AUDIO.iterdir())
    groups = {g["name"]: g for g in plan["groups"]}
    for g in plan["groups"]:
        if (AUDIO / g["script"]).exists():
            run_group(g, g["experiments"], calls)
        else:
            for x in g["experiments"]:
                status["skipped"][x["id"]] = "no caller audio"
    status["phase"] = "waiting for queue.json"
    push("plan done", force=True)
    idle_since = time.time()
    while time.time() < DEADLINE and time.time() - idle_since < IDLE_S:
        time.sleep(30)
        git("pull", "-q", "--rebase", "origin", "lab-results")
        queue = OUT / "queue.json"
        todo = [x for x in (json.loads(queue.read_text()) if queue.exists() else [])
                if x["id"] not in status["done"] and x["id"] not in status["failed"]]
        if todo:
            idle_since = time.time()
            branch = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                                    text=True).stdout.strip()
            pulled = subprocess.run(["git", "-C", str(ROOT), "pull", "-q", "origin", branch], capture_output=True, text=True)
            subprocess.run([UV, "sync", "--frozen"], cwd=ROOT, capture_output=True)
            say(f"code updated before the queue: {pulled.returncode}")
            for x in todo:
                g = groups[x["group"]]
                run_group(g, [x], int(x.get("calls", calls)))
            status["phase"] = "waiting for queue.json"
            push("queue done", force=True)
            idle_since = time.time()  # idle from the end of the batch: a batch can run longer than LAB_IDLE_MIN
    status["phase"] = "finished"
    push("finished", force=True)
    destroy_self()


if __name__ == "__main__":
    main()
