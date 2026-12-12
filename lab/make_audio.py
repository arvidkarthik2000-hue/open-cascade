"""Make the scripted caller's lines (fork, lab/): each line of a script spoken by a voice server with OpenAI's
/v1/audio/speech (Maya 2 Native by default, in a male voice, so the caller never sounds like the agent). A line with
"parts" is said in pieces with "pause_s" of silence between them: a mid-sentence pause the agent must not cut into.
usage: python lab/make_audio.py --script lab/scripts/ta.json --out lab/audio/ta [--url http://127.0.0.1:8302] [--voice Nakul]"""
import argparse, base64, io, json, os, urllib.request, wave
from pathlib import Path

import numpy as np


def wav_or_pcm(data, rate=24000):
    """a WAV file, or raw 16-bit mono PCM (serve/speech.py answers that) -> (samples, rate)"""
    if data[:4] != b"RIFF":
        return np.frombuffer(data[: len(data) // 2 * 2], np.int16), rate
    with wave.open(io.BytesIO(data)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0], w.getframerate()


def speak(url, text, language, voice):
    if url == "sarvam":  # Sarvam's API (SARVAM_API_KEY): bulbul:v3's male voice shubh speaks every Indian language
        body = {"text": text, "target_language_code": f"{language}-IN", "model": "bulbul:v3", "speaker": "shubh"}
        req = urllib.request.Request("https://api.sarvam.ai/text-to-speech", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "api-subscription-key": os.environ["SARVAM_API_KEY"]})
        with urllib.request.urlopen(req, timeout=120) as r:
            return wav_or_pcm(base64.b64decode(json.loads(r.read())["audios"][0]))
    body = {"input": text, "voice": voice, "response_format": "wav", "seed": 7}  # Maya: the same audio every run
    if language:
        body["language"] = language
    req = urllib.request.Request(url.rstrip("/") + "/v1/audio/speech", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return wav_or_pcm(r.read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8302", help='a voice server, or "sarvam" for Sarvam\'s API')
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
