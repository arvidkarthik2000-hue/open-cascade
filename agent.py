"""The voice agent: a LiveKit room -> VAD + turn detector + STT -> your model (any OpenAI-style /v1) -> TTS -> the room.
Run: `uv run agent.py dev` (or `start` in production). Every setting is in .env (see .env.example).
Fork: calls in Indian languages (LANGUAGE, CALL_LANGUAGES; kit/langs.py, docs/INDIC.md), Sarvam speech and model, the
laugh tag each voice reads, turn-detection settings, and each turn's latency in the log."""
import asyncio
import logging
import os
from pathlib import Path

import aiohttp
from dotenv import load_dotenv
from livekit.agents import (DEFAULT_API_CONNECT_OPTIONS, Agent, AgentSession, APIConnectionError, APIStatusError, APITimeoutError,
                            JobContext, JobProcess, WorkerOptions, cli, inference, llm, tokenize, tts, utils)
from livekit.plugins import cartesia, deepgram, elevenlabs, openai, sarvam, silero

from kit.helpers import (MAX_PROMPT, config, hello, for_call, latency_line, latency_summary, laugh_tag, nudge, system_prompt,
                         turn_note)
from kit.langs import LaughTags

load_dotenv(Path(__file__).parent / ".env")  # this repo's .env only: never one in a folder above it
CFG = config(os.environ)
log = logging.getLogger("open-cascade")
SENTENCE_TIMEOUT_S = 30  # your own TTS server: one sentence's audio within this, or the sentence fails
SARVAM_SILENCE_MS = 400  # Sarvam's own end of speech: its default 1000 ms stacks with the endpointing delay (docs/INDIC.md)


def _set(**kw):  # only the settings given in .env; the plugin's own default otherwise
    return {k: v for k, v in kw.items() if v}


def speech_request(cfg, text, timeout):
    """Add your own TTS here: the HTTP request for one sentence to a server at TTS_BASE_URL.
    TTS_FORM=json: OpenAI's /v1/audio/speech body, raw PCM back. TTS_FORM=form: multipart `text` and `voice`.
    The reply is played as WAV if the server says audio/wav, else as 16-bit mono PCM at TTS_SAMPLE_RATE.
    Fork: in an Indian language the JSON body also names it ("language": "ta"; Maya 2 Native needs it), "model" is left
    out when TTS_MODEL is blank, and TTS_EXTRA_BODY is merged in."""
    url = cfg["TTS_BASE_URL"].rstrip("/") + "/v1/audio/speech"
    headers = {"Authorization": f"Bearer {cfg['TTS_API_KEY']}"} if cfg["TTS_API_KEY"] else {}
    if cfg["TTS_FORM"] == "form":
        body = aiohttp.FormData({"text": text, "voice": cfg["TTS_VOICE"]}, default_to_multipart=True)
        return utils.http_context.http_session().post(url, data=body, headers=headers, timeout=timeout)
    body = {**_set(model=cfg["TTS_MODEL"]), "input": text, "voice": cfg["TTS_VOICE"], "response_format": "pcm"}
    if cfg.get("LANG"):
        body["language"] = cfg["LANG"].code
    body.update(cfg.get("TTS_EXTRA_BODY") or {})
    return utils.http_context.http_session().post(url, json=body, headers=headers, timeout=timeout)


class SpeechServer(tts.TTS):
    def __init__(self, cfg):
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=cfg["TTS_SAMPLE_RATE"], num_channels=1)
        self.cfg = cfg

    def synthesize(self, text, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return _Sentence(tts=self, input_text=text, conn_options=conn_options)


class _Sentence(tts.ChunkedStream):
    async def _run(self, out):
        timeout = aiohttp.ClientTimeout(total=SENTENCE_TIMEOUT_S, sock_connect=self._conn_options.timeout)
        try:
            async with speech_request(self._tts.cfg, self.input_text, timeout) as r:
                if r.status == 409:  # busy: retried, like a connection error
                    raise APIConnectionError(f"TTS server busy (409): {await r.text()}")
                if r.status >= 400:  # LiveKit retries 5xx, 408 and 429, never other 4xx
                    raise APIStatusError(await r.text(), status_code=r.status)
                out.initialize(request_id=utils.shortuuid(), sample_rate=self._tts.sample_rate, num_channels=1,
                               mime_type="audio/wav" if "wav" in r.content_type else "audio/pcm")
                async for chunk in r.content.iter_chunked(4096):
                    out.push(chunk)
                out.flush()
        except TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e


def stt_language(cfg):
    """The call language as the speech-to-text provider names it ("" = the plugin's own default, English).
    STT_LANGUAGE wins: deepgram multi (code-switching), sarvam unknown (it detects the language)."""
    if cfg["STT_LANGUAGE"]:
        return cfg["STT_LANGUAGE"]
    lang = cfg["LANG"]
    if cfg["STT_PROVIDER"] == "sarvam":
        return (lang.sarvam or lang.bcp47) if lang else (cfg["LANGUAGE"] or "en-IN")
    return lang.code if lang else cfg["LANGUAGE"]


def make_stt(cfg):
    p, model, language = cfg["STT_PROVIDER"], cfg["STT_MODEL"], stt_language(cfg)
    if p == "sarvam":
        # streaming Saaras (22 Indian languages and English; code-mixed speech): partials every 0.5 s, its own end of
        # speech after SARVAM_SILENCE_MS (the turn detector still decides the turn unless TURN_DETECTION=stt)
        return sarvam.STTRealtime(model=model or "saaras:v4", language=language, mode=cfg["STT_MODE"] or "transcribe",
                                  stream_type="fast", endpointing="vad", vad_min_silence_ms=SARVAM_SILENCE_MS,
                                  vad_min_speech_ms=80)
    if p == "deepgram":
        return deepgram.STT(**_set(model=model, language=language))
    if p == "openai":
        return openai.STT(**_set(model=model, language=language))
    # local (serve/speech.py) or your own server; each turn's audio goes out when the voice detector says speech ended
    return openai.STT(base_url=cfg["STT_BASE_URL"], api_key=cfg["STT_API_KEY"] or "none",
                      model=model or ("local" if p == "local" else "whisper-1"), use_realtime=False,
                      **_set(language=language))


def sarvam_voice(model, code):
    """-> (model, speaker) when TTS_VOICE is blank: a Bulbul v4 Flash persona made for the language (its name carries the
    language: ritu_hi_conversation), conversation styles first; bulbul:v3's default multilingual speaker where v4 Flash
    has no persona for the language yet (Malayalam, Odia)"""
    from livekit.plugins.sarvam.models import BULBUL_V4_FLASH_SPEAKERS
    if model != "bulbul:v4-flash":
        return model, None
    tag = "_" + code.split("-")[0] + "_"
    mine = [s for s in BULBUL_V4_FLASH_SPEAKERS if tag in s]
    for style in ("conversational", "conversation", "companion", "customer", "social", "assistant", ""):
        for s in mine:
            if s.endswith(style):
                return model, s
    return "bulbul:v3", None


def make_tts(cfg):
    p, model, voice, lang = cfg["TTS_PROVIDER"], cfg["TTS_MODEL"], cfg["TTS_VOICE"], cfg["LANG"]
    if p == "cartesia":
        kw = _set(model=model, voice=voice)
        if lang:  # sonic-3 and later speak Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Odia
            kw.update(language=lang.code, word_timestamps=False)  # word timing is for en, de, es and fr only
        return cartesia.TTS(**kw)
    if p == "elevenlabs":
        return elevenlabs.TTS(**_set(model=model, voice_id=voice, language=lang.code if lang else ""))
    if p == "openai":
        return sentences(openai.TTS(**_set(model=model, voice=voice)), cfg)
    if p == "sarvam":
        code = (lang.sarvam or lang.bcp47) if lang else (cfg["LANGUAGE"] or "en-IN")
        model, default = sarvam_voice(model or "bulbul:v4-flash", code)
        # linear16: raw PCM, no mp3 to decode; a smaller first buffer for a sooner first sound
        return sarvam.TTS(target_language_code=code, model=model, speaker=voice or default, speech_sample_rate=24000,
                          output_audio_codec="linear16", min_buffer_size=30)
    return sentences(SpeechServer(cfg), cfg)  # local (serve/speech.py) or openai-compatible


def sentences(voice, cfg):
    """A voice that takes whole sentences gets them from LiveKit's sentence splitter, which holds back a sentence shorter
    than 20 characters until the next one arrives: a quick "Oh nice." then waits for the sentence after it.
    SENTENCE_MIN_CHARS lowers that floor (blank: LiveKit's own splitter, as upstream)."""
    if cfg["SENTENCE_MIN_CHARS"] is None:
        return voice
    split = tokenize.blingfire.SentenceTokenizer(min_sentence_len=cfg["SENTENCE_MIN_CHARS"], stream_context_len=4,
                                                 retain_format=True)
    return tts.StreamAdapter(tts=voice, sentence_tokenizer=split)


def make_llm(cfg):
    if cfg["MODEL_PROVIDER"] == "sarvam":  # Sarvam's own client: it signs requests with SARVAM_API_KEY
        model = cfg["MODEL_NAME"] if cfg["MODEL_NAME"] != "call" else "sarvam-105b-conversations"
        return sarvam.LLM(model=model, temperature=cfg["MODEL_TEMPERATURE"], **_set(extra_body=cfg["MODEL_EXTRA_BODY"]))
    return openai.LLM(model=cfg["MODEL_NAME"], base_url=cfg["MODEL_BASE_URL"], api_key=cfg["MODEL_API_KEY"],
                      temperature=cfg["MODEL_TEMPERATURE"], extra_body=cfg["MODEL_EXTRA_BODY"])


def turn_handling(cfg):
    """TURN_DETECTION=model (upstream): v1-mini, LiveKit's local end-of-turn model, which listens to the audio; it is
    calibrated for 14 languages, Hindi among them, and other languages run on the English threshold unless
    EOT_THRESHOLDS sets theirs. stt: the speech-to-text provider's end of speech (Sarvam's). vad: silence alone.
    Interruption by VAD: the default "adaptive" detector is a LiveKit Cloud service, refused without Cloud keys."""
    detect = cfg["TURN_DETECTION"]
    if detect == "model":  # without it, dev mode asks LiveKit Cloud's hosted one
        detect = inference.TurnDetector(version="v1-mini", **_set(unlikely_threshold=cfg["EOT_THRESHOLDS"]))
    handling = {"turn_detection": detect, "interruption": {"mode": "vad"}}
    if cfg["PREEMPTIVE_TTS"]:  # the voice starts on the likely reply while the turn is still being confirmed
        handling["preemptive_generation"] = {"preemptive_tts": True}
    ends = {k: v for k, v in (("min_delay", cfg["ENDPOINT_MIN_S"]), ("max_delay", cfg["ENDPOINT_MAX_S"])) if v is not None}
    if ends:
        handling["endpointing"] = ends
    return handling


async def swap_laughs(text, tag):
    """the model's [laughter] -> the tag this voice laughs at, or nothing (kit/langs.py, LaughTags)"""
    swap = LaughTags(tag)
    async for chunk in text:
        if out := swap.push(chunk):
            yield out
    if rest := swap.flush():
        yield rest


class Call(Agent):
    def __init__(self, room, prompt, cfg=CFG):
        super().__init__(instructions=prompt)
        self.room, self.cfg = room, cfg

    async def llm_node(self, chat_ctx, tools, model_settings):
        """Puts this turn's note right after the caller's line, on a copy: the note never stays in the history.
        No note when a system message already follows the line (the hello, a silence nudge)."""
        items = chat_ctx.items
        users = [i for i, item in enumerate(items) if getattr(item, "role", None) == "user"]
        if users and not any(getattr(item, "role", None) == "system" for item in items[users[-1] + 1:]):
            note = turn_note(items[users[-1]].text_content, f"{self.room}-{len(users)}", self.cfg)
            if note:
                chat_ctx = chat_ctx.copy()
                chat_ctx.items.insert(users[-1] + 1, llm.ChatMessage(role="system", content=[note]))
        return Agent.default.llm_node(self, chat_ctx, tools, model_settings)

    def tts_node(self, text, model_settings):
        return Agent.default.tts_node(self, swap_laughs(text, laugh_tag(self.cfg)), model_settings)


def prewarm(proc: JobProcess):
    # VAD_MIN_SILENCE_S: how long a quiet stretch must last before the detector says speech ended (Silero's default 0.55)
    proc.userdata["vad"] = silero.VAD.load(**_set(min_silence_duration=CFG["VAD_MIN_SILENCE_S"]))


async def entrypoint(ctx: JobContext):
    caller = await ctx.wait_for_participant()
    # the voice and the language picked on the page ride in the caller's token (web/server.py checks both)
    voice, language = caller.attributes.get("voice"), caller.attributes.get("language")
    cfg = for_call(CFG, language, voice)
    session = AgentSession(
        stt=make_stt(cfg),
        llm=make_llm(cfg),
        tts=make_tts(cfg),
        vad=ctx.proc.userdata["vad"],
        turn_handling=turn_handling(cfg),
        # the caller counts as "away" after this much quiet on both sides: that is when a silence prompt is asked for
        user_away_timeout=cfg["SILENCE_NUDGE_S"] or None,
    )
    said = {"n": 0}

    @session.on("user_state_changed")
    def _on_user(ev):
        if ev.new_state == "speaking":
            said["n"] = 0
        elif ev.new_state == "away":
            # 1 s after the goodbye has played, so its tail reaches the caller; deleting the room ends the call on the page too
            nudge(session, said, log, hang_up=lambda: asyncio.get_running_loop().call_later(1.0, ctx.delete_room))

    gaps = []  # each reply's gap: the caller stops speaking -> the agent starts (LiveKit's e2e_latency)

    @session.on("conversation_item_added")
    def _on_item(ev):
        role, metrics = getattr(ev.item, "role", None), getattr(ev.item, "metrics", None) or {}
        if line := latency_line(role, metrics):
            log.info("%s turn: %s", role, line)
            if role == "assistant":
                gaps.append(metrics.get("e2e_latency"))

    async def _summary():
        if line := latency_summary(gaps):
            log.info("call %s: %s", ctx.room.name, line)
    ctx.add_shutdown_callback(_summary)

    prompt = system_prompt(caller.metadata[:MAX_PROMPT], cfg)  # the page's prompt rides in the caller's token
    log.info("prompt: %d characters (%d from the caller); voice %s; language %s", len(prompt), len(caller.metadata),
             cfg["TTS_VOICE"] or "default", cfg["LANGUAGE"] or "English")
    await session.start(agent=Call(ctx.room.name, prompt, cfg), room=ctx.room)
    if cfg["HELLO_NOTE"]:
        session.generate_reply(instructions=hello(cfg))


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
