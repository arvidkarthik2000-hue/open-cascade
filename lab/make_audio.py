"""Make the scripted caller's lines (fork, lab/): each line of a script spoken by a voice server with OpenAI's
/v1/audio/speech (Maya 2 Native by default, in a male voice, so the caller never sounds like the agent). A line with
"parts" is said in pieces with "pause_s" of silence between them: a mid-sentence pause the agent must not cut into.
usage: python lab/make_audio.py --script lab/scripts/ta.json --out lab/audio/ta [--url http://127.0.0.1:8302] [--voice Nakul]"""
import argparse, io, json, urllib.request, wave
from pathlib import Path

import numpy as np


def speak(url, text, language, voice):
    body = {"input": text, "voice": voice, "response_format": "wav"}
    if language:
        body["language"] = language
    req = urllib.request.Request(url.rstrip("/") + "/v1/audio/speech", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    with wave.open(io.BytesIO(data)) as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0]
    return x, rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8302")
    p.add_argument("--voice", default="Nakul")
    a = p.parse_args()
    script = json.loads(Path(a.script).read_text())
    language = (script.get("language") or "en").split("-")[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for line in script["lines"]:
        path = out / f"{line['id']}.wav"
        if path.exists():
            continue
        pieces, rate = [], 24000
        for i, part in enumerate(line.get("parts") or [line["text"]]):
            x, rate = speak(a.url, part, language, a.voice)
            if i:
                pieces.append(np.zeros(int(rate * line.get("pause_s", 0.7)), np.int16))
            pieces.append(x)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(np.concatenate(pieces).tobytes())
        print(f"{line['id']}: {sum(len(x) for x in pieces) / rate:.1f} s", flush=True)


if __name__ == "__main__":
    main()
