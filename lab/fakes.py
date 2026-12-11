"""Stand-in model servers for checking the lab without a GPU (fork, lab/): one port answering like an OpenAI-style chat
model, speech-to-text server and voice, each after a set delay. A reply's timing then has to come out at roughly
the sum of the delays plus the turn-taking waits, which checks the caller's clock.
usage: FAKE_TTFT=0.2 FAKE_STT=0.1 FAKE_TTS=0.1 python lab/fakes.py --port 8399"""
import argparse, asyncio, json, math, os, time

import numpy as np
from aiohttp import web

TTFT, STT, TTS = (float(os.environ.get(k, d)) for k, d in (("FAKE_TTFT", "0.2"), ("FAKE_STT", "0.1"), ("FAKE_TTS", "0.1")))
REPLY = "Oh nice. Tell me a little more about that?"


async def chat(request):
    body = await request.json()
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    await asyncio.sleep(TTFT)
    for i, word in enumerate(REPLY.split(" ")):
        chunk = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": body.get("model", "fake"),
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": ("" if i == 0 else " ") + word},
                              "finish_reason": None}]}
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await asyncio.sleep(0.02)
    done = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": "fake",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    await resp.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
    await resp.write_eof()
    return resp


async def transcribe(request):
    await request.post()
    await asyncio.sleep(STT)
    return web.json_response({"text": "I went to the market today and it was really crowded"})


async def speech(request):
    body = await request.json()
    await asyncio.sleep(TTS)
    seconds = max(0.6, 0.06 * len(body.get("input", "")))  # about as long as the sentence would take to say
    t = np.arange(int(24000 * seconds)) / 24000
    tone = 0.3 * np.sin(2 * math.pi * 220 * t) * np.minimum(1, np.minimum(t, seconds - t) * 20)
    return web.Response(body=(tone * 32767).astype(np.int16).tobytes(), content_type="audio/pcm")


async def models(request):
    return web.json_response({"object": "list", "data": [{"id": "fake", "object": "model"}]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8399)
    a = web.Application(client_max_size=64 * 1024**2)
    a.router.add_post("/v1/chat/completions", chat)
    a.router.add_post("/v1/audio/transcriptions", transcribe)
    a.router.add_post("/v1/audio/speech", speech)
    a.router.add_get("/v1/models", models)
    a.router.add_get("/health", lambda r: web.Response(text="ok"))
    web.run_app(a, host="127.0.0.1", port=p.parse_args().port, print=None)


if __name__ == "__main__":
    main()
