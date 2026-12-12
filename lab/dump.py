"""Copies finished experiments into the lab machine's container log (fork, lab/), once GitHub pushes have failed.

Vast's API serves that log, so the results can still be read from outside: each finished experiment folder (one with
call1.ogg, which the orchestrator writes after the last call) goes out once, as a gzipped tar in base64 lines:
    [b64] <run>/<experiment> <part> <parts> <base64>
plus the run's summary files, as <run>/_run, every time. lab/undump.py puts them back together. LAB_DUMP_ALWAYS=1: whatever GitHub does.

usage: python lab/dump.py /root/res/<run> [--own <experiment folder>]   (the caller starts it after its last call)"""
import argparse, base64, fcntl, io, os, tarfile, time
from pathlib import Path

LOG = os.environ.get("LAB_LOG_PATH", "/proc/1/fd/1")
SENT = Path(os.environ.get("LAB_DUMPED_DIR", "/root/logs/dumped"))
CHUNK = 440  # Vast's log feed cuts every line at 500 characters
PUSH_LOG = Path(os.environ.get("LAB_PUSH_LOG", "/root/logs/lab.log"))  # the orchestrator's log: "push failed" in it


def pack(folder, names=None, as_name=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(folder.iterdir()):
            if p.is_file() and (names is None or p.name in names):
                tar.add(p, arcname=f"{as_name or folder.name}/{p.name}")
    return base64.b64encode(buf.getvalue()).decode()


def send(key, data, out):
    parts = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)] or [""]
    for i, part in enumerate(parts, 1):
        out.write(f"[b64] {key} {i} {len(parts)} {part}\n")
        out.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="the run's results folder")
    p.add_argument("--own", help="the experiment just called: wait (up to 4 min) until the orchestrator has finished it")
    args = p.parse_args()
    if args.own:
        end = time.time() + 240
        while not (Path(args.own) / "call1.ogg").exists() and time.time() < end:
            time.sleep(3)
        time.sleep(15)  # its summary and agent.log are written around the recording
    run = Path(args.run)
    if not os.environ.get("LAB_DUMP_ALWAYS") and "push failed" not in (
            PUSH_LOG.read_text(errors="replace") if PUSH_LOG.exists() else ""):
        return  # GitHub takes the results: no second copy needed
    SENT.mkdir(parents=True, exist_ok=True)
    with open(SENT / ".lock", "w") as lock, open(LOG, "a") as out:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for folder in sorted(d for d in run.iterdir() if d.is_dir()):
            mark = SENT / f"{run.name}--{folder.name}"
            if (folder / "call1.ogg").exists() and not mark.exists():
                send(f"{run.name}/{folder.name}", pack(folder), out)
                mark.touch()
        send(f"{run.name}/_run", pack(run, {"summary.json", "report.md", "status.json"}, "_run"), out)


if __name__ == "__main__":
    main()
