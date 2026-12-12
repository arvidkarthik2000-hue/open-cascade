"""Scripted caller (fork, lab/): joins a call the way the page does, speaks recorded lines into it, and times each reply
where a caller would hear it: from the last sound of the caller's line to the first sound of the agent's answer.

It also records the call (stereo WAV: caller left, agent right) and keeps what the agent heard and said (LiveKit's
lk.transcription streams). One JSON per call.

usage: python lab/caller.py --script lab/scripts/ta.json --audio lab/audio/ta --calls 3 --out results/ta-base
needs: a running room server (LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET) and the agent (agent.py start)."""
import argparse, asyncio, json, math, os, random, subprocess, sys, time, uuid, wave
from pathlib import Path

import numpy as np
from livekit import api, rtc

RATE = 48000  # the room's audio rate
FRAME = RATE // 100  # 10 ms
VOICED_DB = -48.0  # a frame louder than this is sound (the agent's TTS is clean: silence is near digital zero)
QUIET_S = 0.8  # the agent's turn is over after this much quiet (its sentences are joined by shorter gaps)
WAIT_S = 7.0  # no sound by then: a missed reply (the silence nudge would start at SILENCE_NUDGE_S=8)


def load_wav(path, rate=RATE):
    """16-bit WAV -> int16 mono at rate, with leading and trailing silence trimmed (so the line ends where speech ends)"""
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).mean(axis=1)
    if sr != rate:  # linear resampling is enough for a test caller
        t = np.arange(0, len(x) * rate // sr) * (sr / rate)
        x = np.interp(t, np.arange(len(x)), x)
    x = x.astype(np.float32)
    env = np.convolve(np.abs(x), np.ones(rate // 50) / (rate // 50), mode="same")
    loud = np.flatnonzero(env > 10 ** (-40 / 20) * 32768)
    if len(loud):
        x = x[max(0, loud[0] - rate // 50): loud[-1] + rate // 50]
    return x.astype(np.int16)


def db(frame):
    x = frame.astype(np.float32) / 32768
    return 20 * math.log10(math.sqrt(float(np.mean(x * x))) + 1e-9)


class Call:
    def __init__(self, url, token):
        self.url, self.token = url, token
        self.room = rtc.Room()
        self.source = rtc.AudioSource(RATE, 1, queue_size_ms=30)
        self.pending = []  # caller audio frames waiting to go out; END marks the end of a line
        self.line_done = asyncio.Event()
        self.last_voiced = 0.0
        self.sent = []  # (t, int16 frame) the caller sent, for the recording
        self.heard = []  # (t, int16 frame, dB) of the agent
        self.last_sound = 0.0  # when the agent was last heard
        self.first_sound_after = {}  # mark -> first agent sound at or after it
        self.marks = []
        self.text = []  # lk.transcription segments: (t, who, text)
        self.t0 = time.perf_counter()

    async def start(self, metadata, attributes):
        self.room.on("track_subscribed", lambda track, pub, who: asyncio.ensure_future(self.listen(track))
                     if track.kind == rtc.TrackKind.KIND_AUDIO else None)
        self.room.register_text_stream_handler("lk.transcription", lambda reader, who: asyncio.ensure_future(
            self.transcript(reader, who)))
        await self.room.connect(self.url, self.token)
        track = rtc.LocalAudioTrack.create_audio_track("mic", self.source)
        await self.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        self.feeder = asyncio.ensure_future(self.feed())

    async def feed(self):
        """the microphone: pending speech, else silence, in real time (capture_frame waits while its 30 ms queue is full,
        so a line's end is known to within 30 ms)"""
        silence = np.zeros(FRAME, np.int16)
        while True:
            chunk = self.pending.pop(0) if self.pending else silence
            if isinstance(chunk, str):  # END
                self.line_done.set()
                continue
            await self.source.capture_frame(rtc.AudioFrame(chunk.tobytes(), RATE, 1, FRAME))
            if chunk is not silence:
                self.last_voiced = time.perf_counter()
                self.sent.append((self.last_voiced, chunk))

    async def listen(self, track):
        async for ev in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
            t = time.perf_counter()
            x = np.frombuffer(ev.frame.data, np.int16).copy()
            level = db(x)
            self.heard.append((t, x, level))
            if level > VOICED_DB:
                self.last_sound = t
                for m in self.marks:
                    self.first_sound_after.setdefault(m, t) if t >= m else None

    async def transcript(self, reader, who):
        text = await reader.read_all()
        if text.strip():
            self.text.append((round(time.perf_counter() - self.t0, 2), "caller" if who.startswith("caller-") else "agent",
                              text.strip()))

    def mark(self):
        t = time.perf_counter()
        self.marks.append(t)
        return t

    async def say(self, audio):
        """queue a line and wait until its last frame has gone out -> when the caller's speech ended"""
        self.line_done.clear()
        self.pending.extend([audio[i:i + FRAME] for i in range(0, len(audio) - FRAME + 1, FRAME)] + ["END"])
        await self.line_done.wait()
        return self.last_voiced

    async def first_sound(self, mark, timeout):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if mark in self.first_sound_after:
                return self.first_sound_after[mark]
            await asyncio.sleep(0.005)
        return None

    async def quiet(self, timeout=30.0):
        """wait until the agent has been quiet for QUIET_S"""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end and time.perf_counter() - self.last_sound < QUIET_S:
            await asyncio.sleep(0.02)

    def record(self, path):
        """stereo 16 kHz: caller left, agent right, placed at the times they were sent and heard"""
        if not (self.sent or self.heard):
            return
        end = max([t for t, _ in self.sent] + [t for t, _, _ in self.heard]) - self.t0 + 0.2
        out = np.zeros((int(end * 16000) + 1600, 2), np.int16)
        for col, frames in ((0, [(t, x) for t, x in self.sent]), (1, [(t, x) for t, x, _ in self.heard])):
            for t, x in frames:
                y = np.convolve(x.astype(np.float32), np.ones(3) / 3, mode="same")[::3].astype(np.int16)  # 48 -> 16 kHz
                i = int((t - self.t0) * 16000) - len(y)
                if i >= 0:
                    out[i:i + len(y), col] = y[: len(out) - i]
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes(out.tobytes())

    async def stop(self):
        self.feeder.cancel()
        await self.room.disconnect()


async def one_call(args, script, audio, n):
    room = f"lab-{args.tag}-{n}-{uuid.uuid4().hex[:6]}"
    attrs = {"language": script["language"]} if script.get("language") else {}
    token = (api.AccessToken(os.environ.get("LIVEKIT_API_KEY", "devkey"), os.environ.get("LIVEKIT_API_SECRET", "secret"))
             .with_identity(f"caller-{uuid.uuid4().hex[:6]}").with_metadata(script.get("prompt", ""))
             .with_attributes(attrs).with_grants(api.VideoGrants(room_join=True, room=room)).to_jwt())
    call = Call(os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880"), token)
    joined = call.mark()
    await call.start(script.get("prompt", ""), attrs)
    hello = await call.first_sound(joined, 30)
    turns = []
    await call.quiet()
    rng = random.Random(f"{args.tag}-{n}")
    for line in script["lines"]:
        await asyncio.sleep(rng.uniform(0.3, 0.8))  # the caller's own breath before speaking
        started = call.mark()
        ended = await call.say(audio[line["id"]])
        heard = await call.first_sound(started, WAIT_S + (ended - started))
        early = heard is not None and heard < ended - 0.05  # the agent spoke while the caller was still talking
        if early:  # it was cut off by the caller's own voice (barge-in): time the answer after the line instead
            await call.quiet(10)
            after = call.mark()
            heard = await call.first_sound(after, WAIT_S) if time.perf_counter() - ended < WAIT_S else None
        gap = None if heard is None else round(heard - ended, 3)
        await call.quiet()
        turns.append({"id": line["id"], "text": line["text"], "seconds": round(len(audio[line["id"]]) / RATE, 2),
                      "gap": gap, "early": early, "pause": bool(line.get("pause_s"))})
        print(f"  {line['id']:>4}  gap {gap if gap is not None else 'MISSED':>6}  {'EARLY ' if early else ''}{line['text'][:50]}",
              flush=True)
    await asyncio.sleep(1.0)
    if n <= args.record:
        call.record(Path(args.out) / f"call{n}.wav")
    await call.stop()
    return {"room": room, "hello": None if hello is None else round(hello - joined, 3), "turns": turns,
            "transcript": call.text}


def lab_env(out):
    """The experiment's settings (env.json, which the orchestrator writes before the agent starts); {} when absent"""
    return json.loads((out / "env.json").read_text()) if (out / "env.json").exists() else {}


def sidecar_stt(out):
    """An experiment whose env.json (the orchestrator writes it before the agent starts) has LAB_SIDECAR_STT_PORT gets
    the local English recognizer (Parakeet, serve/speech.py --stt) on that port, next to its group's own servers: for
    English calls on a voice server made for Indian languages. Started once, left running."""
    port = lab_env(out).get("LAB_SIDECAR_STT_PORT")
    if not port:
        return
    import urllib.request
    url = f"http://127.0.0.1:{port}/health"

    def up():
        try:
            return urllib.request.urlopen(url, timeout=2).status == 200
        except Exception:  # noqa: BLE001 — not listening yet
            return False
    if not up():
        root = Path(__file__).resolve().parent.parent
        log = open(f"/root/logs/sidecar-stt-{port}.log" if Path("/root/logs").is_dir() else os.devnull, "a")
        subprocess.Popen(["sh", "serve/speech.sh", "cuda", "--stt", "--port", str(port)], cwd=root, start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        end = time.time() + 900
        while not up():
            if time.time() > end:
                raise SystemExit(f"the recognizer on port {port} did not start")
            time.sleep(2)
    print(f"recognizer on port {port} is up", flush=True)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True)
    p.add_argument("--audio", required=True, help="folder with <line id>.wav")
    p.add_argument("--calls", type=int, default=3)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="x")
    p.add_argument("--record", type=int, default=1, help="record the first this many calls")
    args = p.parse_args()
    sidecar_stt(Path(args.out))
    if code := lab_env(Path(args.out)).get("LAB_SCRIPT"):  # another script than the group's (lab/scripts/<code>.json)
        args.script = str(Path(args.script).with_name(f"{code}.json"))
        args.audio = str(Path(args.audio).with_name(code))
        print(f"script {args.script}, audio {args.audio}", flush=True)
    script = json.loads(Path(args.script).read_text())
    audio = {line["id"]: load_wav(Path(args.audio) / f"{line['id']}.wav") for line in script["lines"]}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for n in range(1, args.calls + 1):
        print(f"call {n}/{args.calls} ({args.tag})", flush=True)
        result = await one_call(args, script, audio, n)
        (Path(args.out) / f"call{n}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        await asyncio.sleep(2)  # let the agent leave the room
    run = Path(args.out).resolve().parent
    if run.parent == Path("/root/res") and os.access("/proc/1/fd/1", os.W_OK):
        # on the lab machine: copy finished experiments into the container log too (lab/dump.py), once the
        # orchestrator has finished this one; detached, with no pipes held, so the orchestrator does not wait for it
        subprocess.Popen([sys.executable, str(Path(__file__).with_name("dump.py")), str(run), "--own", str(args.out)],
                         start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    asyncio.run(main())
