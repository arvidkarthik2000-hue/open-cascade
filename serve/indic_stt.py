"""Local speech to text in Indian languages (fork addition), for STT_PROVIDER=openai-compatible, on 127.0.0.1:8303.
  POST /v1/audio/transcriptions  OpenAI-style: multipart `file` (WAV) and `language` (ta, hi, ...; what the agent sends
                                 for LANGUAGE) -> {"text": ...}. AI4Bharat's IndicConformer 600M multilingual: one model,
                                 the 22 scheduled languages, MIT licence. Its Hugging Face repo is gated: accept its terms
                                 there and `huggingface-cli login` before the first start.
  GET  /health                   200 once the model is loaded.
Not streaming, like the upstream Parakeet server: LiveKit's voice detector cuts the turn, then the whole turn is sent.
usage: python indic_stt.py [--language ta] [--decoder rnnt|ctc] [--port 8303]      (run by indic_stt.sh)"""
import argparse, asyncio, io, os, wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web

MODEL = "ai4bharat/indic-conformer-600m-multilingual"
CODES = {"as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat",
         "sd", "ta", "te", "ur"}  # the model's language heads
ALIASES = {"od": "or"}  # Sarvam's code for Odia
RATE = 16000
WORKER = ThreadPoolExecutor(1)  # one turn at a time keeps memory flat; a second caller waits for the first


def wav_to_float(wav_bytes):
    """16-bit WAV bytes -> (mono float32 in [-1, 1], sample rate)"""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("send 16-bit WAV")
    return np.frombuffer(frames, np.int16).reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768, rate


def language_of(value, default):
    """the request's language ("ta", "ta-IN", "od") -> one of CODES, or ValueError (the 400)"""
    code = (value or default).split("-")[0].lower()
    code = ALIASES.get(code, code)
    if code not in CODES:
        raise ValueError(f"language {value!r}: IndicConformer speaks {', '.join(sorted(CODES))}")
    return code


def load(decoder):
    """-> recognize(audio float32, rate, code) -> text, with the model on the GPU when there is one"""
    import torch, torchaudio
    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True)
    if torch.cuda.is_available() and hasattr(model, "to"):
        try:
            model = model.to("cuda")
        except Exception:  # the remote code runs ONNX sessions of its own: they pick the GPU themselves, or stay on the CPU
            pass

    def recognize(audio, rate, code):
        wav = torch.from_numpy(audio).unsqueeze(0)
        if rate != RATE:
            wav = torchaudio.functional.resample(wav, rate, RATE)
        with torch.inference_mode():
            out = model(wav, code, decoder)
        return (out[0] if isinstance(out, (list, tuple)) else out or "").strip()
    sessions = getattr(model, "models", {}).values()  # the remote code's ONNX Runtime sessions: the first provider runs
    recognize.info = {"backend": "indicconformer", "decoder": decoder,
                      "providers": sorted({x.get_providers()[0] for x in sessions if hasattr(x, "get_providers")})}
    return recognize


def load_whisper():
    """-> recognize(audio, rate, code) with OpenAI's Whisper large-v3 turbo (MIT, not gated): weaker than IndicConformer
    on Indian languages, but needs no Hugging Face login"""
    import torch, torchaudio
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    name = "openai/whisper-large-v3-turbo"
    model = AutoModelForSpeechSeq2Seq.from_pretrained(name, torch_dtype=dtype).to(device)
    processor = AutoProcessor.from_pretrained(name)

    def recognize(audio, rate, code):
        wav = torch.from_numpy(audio)
        if rate != RATE:
            wav = torchaudio.functional.resample(wav, rate, RATE)
        features = processor(wav.numpy(), sampling_rate=RATE, return_tensors="pt").input_features.to(device, dtype)
        with torch.inference_mode():
            ids = model.generate(features, language=code, task="transcribe", max_new_tokens=200)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return recognize


def transcriber(recognize, default):
    """recognize -> transcribe(wav bytes, language) -> text. An empty result is asked again once with 0.25 s of silence
    each side (short single words get dropped by CTC/RNNT models; the upstream Parakeet server does the same)."""
    def transcribe(wav_bytes, language):
        code = language_of(language, default)
        audio, rate = wav_to_float(wav_bytes)
        if not len(audio):
            return ""
        pad = np.zeros(rate // 4, np.float32)
        return collapse_repeats(recognize(audio, rate, code) or recognize(np.concatenate([pad, audio, pad]), rate, code))
    return transcribe


def collapse_repeats(text, keep=2, limit=4):
    """A word said over and over, more than `limit` times running, down to `keep`: Whisper's runaway loop on a laugh
    ("ஹா ஹா ஹா ..." to its token limit), which the model would otherwise read as the caller's turn"""
    words, out, i = text.split(), [], 0
    while i < len(words):
        j = i
        while j < len(words) and words[j] == words[i]:
            j += 1
        out += words[i:j] if j - i <= limit else words[i:i + keep]
        i = j
    return text if len(out) == len(words) else " ".join(out)


def app(transcribe, info=None):
    info = info or {}
    run = asyncio.get_running_loop().run_in_executor

    async def transcriptions(request):
        form = await request.post()
        if "file" not in form:
            return web.Response(status=400, text="send the audio as multipart field `file`")
        try:
            text = await run(WORKER, transcribe, form["file"].file.read(), form.get("language"))
        except (ValueError, EOFError, wave.Error) as e:
            return web.Response(status=400, text=str(e))
        return web.json_response({"text": text})

    async def health(request):
        return web.json_response({"ok": True, **info})

    a = web.Application(client_max_size=64 * 1024**2)
    a.router.add_get("/health", health)
    a.router.add_post("/v1/audio/transcriptions", transcriptions)
    return a


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--language", default="ta", help="used when a request names none")
    p.add_argument("--decoder", choices=("rnnt", "ctc"), default="rnnt", help="rnnt: more accurate; ctc: a little faster")
    p.add_argument("--port", type=int, default=8303)
    p.add_argument("--backend", choices=("indicconformer", "whisper"), default="indicconformer",
                   help="whisper: Whisper large-v3 turbo, when the gated IndicConformer is not an option")
    a = p.parse_args()
    language_of(a.language, a.language)  # a typo fails here, not on the first call
    recognize = await asyncio.get_running_loop().run_in_executor(
        WORKER, *((load, a.decoder) if a.backend == "indicconformer" else (load_whisper,)))
    info = getattr(recognize, "info", {"backend": a.backend})
    print(f"recognizer: {info}", flush=True)
    runner = web.AppRunner(app(transcriber(recognize, a.language), info))
    await runner.setup()
    host = os.environ.get("HOST", "127.0.0.1")  # this computer only
    await web.TCPSite(runner, host, a.port).start()
    print(f"Indian-language speech to text on http://{host}:{a.port}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
