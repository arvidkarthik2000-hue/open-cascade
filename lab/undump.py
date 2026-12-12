"""Puts lab/dump.py's base64 lines back into files (fork, lab/).

usage: python lab/undump.py <container log> <out folder>
Each <run>/<experiment> is unpacked into <out folder>/<run>/; for a key sent more than once, the last whole copy wins."""
import base64, io, sys, tarfile
from pathlib import Path


def main(log, out):
    copies = {}  # key -> list of finished copies; each copy is parts in order
    current = {}
    for line in Path(log).read_text(errors="replace").splitlines():
        at = line.find("[b64] ")
        if at < 0:
            continue
        try:
            key, i, n, data = line[at + 6:].split(" ", 3)
            i, n = int(i), int(n)
        except ValueError:
            continue
        if i == 1:
            current[key] = []
        parts = current.get(key)
        if parts is None or len(parts) != i - 1:
            current.pop(key, None)  # a gap: this copy is incomplete
            continue
        parts.append(data.strip())
        if i == n:
            copies.setdefault(key, []).append("".join(parts))
            current.pop(key)
    for key, found in sorted(copies.items()):
        run = key.split("/")[0]
        try:
            with tarfile.open(fileobj=io.BytesIO(base64.b64decode(found[-1])), mode="r:gz") as tar:
                tar.extractall(Path(out) / run, filter="data")
                print(key, len(tar.getnames()), "files")
        except Exception as e:  # noqa: BLE001
            print(key, "unreadable:", e)


if __name__ == "__main__":
    main(*sys.argv[1:3])
