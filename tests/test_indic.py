"""Fork: calls in Indian languages. Config, prompt, per-turn cues, laugh tags, latency lines, the providers the agent
builds, the page's language picker and the local IndicConformer server. No network, no models."""
import asyncio, base64, io, json, os, sys, threading, urllib.error, urllib.request, wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from kit import langs
from kit.helpers import (BANDS, GOODBYE, SPOKEN, call_languages, config, for_call, latency_line, latency_summary, laugh_tag,
                         size_note, system_prompt, turn_note)

SARVAM = {"STT_PROVIDER": "sarvam", "TTS_PROVIDER": "sarvam", "SARVAM_API_KEY": "k"}
TAMIL = config({**SARVAM, "LANGUAGE": "ta-IN"})
HINDI = config({**SARVAM, "LANGUAGE": "hi-IN"})


# ---- settings

def test_language_settings():
    assert TAMIL["LANGUAGE"] == "ta-IN" and TAMIL["LANG"].name == "Tamil" and TAMIL["CALL_LANGUAGES"] == ["ta-IN"]
    assert TAMIL["SPEECH_SECTION"]  # blank: on in an Indian language
    assert not config({**SARVAM, "LANGUAGE": "ta-IN", "SPEECH_SECTION": "0"})["SPEECH_SECTION"]
    english = config({})
    assert english["LANGUAGE"] == "" and english["LANG"] is None and not english["SPEECH_SECTION"]
    assert config({**SARVAM, "LANGUAGE": "en-IN"})["LANGUAGE"] == "en-IN"  # English, Indian voices and recognition


@pytest.mark.parametrize("env, says", [
    ({"LANGUAGE": "ta-IN"}, "STT_PROVIDER=local .* does not hear Tamil"),
    ({"LANGUAGE": "hi-IN", "STT_PROVIDER": "sarvam", "SARVAM_API_KEY": "k"}, "TTS_PROVIDER=local .* does not speak Hindi"),
    ({**SARVAM, "LANGUAGE": "xx-IN"}, "language 'xx-IN'"),
    ({"STT_PROVIDER": "sarvam"}, "needs SARVAM_API_KEY"),
    ({"MODEL_PROVIDER": "sarvam"}, "MODEL_PROVIDER=sarvam needs SARVAM_API_KEY"),
    ({**SARVAM, "TURN_DETECTION": "magic"}, "TURN_DETECTION='magic'"),
    ({**SARVAM, "EOT_THRESHOLDS": '{"ta": 2}'}, "EOT_THRESHOLDS"),
    ({**SARVAM, "TTS_VOICES": "[1]"}, "TTS_VOICES"),
    ({**SARVAM, "TTS_EXTRA_BODY": "{bad"}, "TTS_EXTRA_BODY is not valid JSON"),
])
def test_bad_settings_fail_at_start(env, says):
    with pytest.raises(ValueError, match=says):
        config(env)


def test_call_languages_and_per_call_settings():
    env = {**SARVAM, "LANGUAGE": "ta-IN", "CALL_LANGUAGES": "hi-IN, en-IN, ta, hi-IN",
           "TTS_VOICES": '{"hi-IN": "ritu_hi_conversation", "ta": "vijay_ta_narration"}', "TTS_VOICE": "shubh"}
    assert call_languages(env) == ["ta-IN", "hi-IN", "en-IN"]
    assert call_languages({}) == ["en"] and call_languages({"CALL_LANGUAGES": "ta-IN"}) == ["en", "ta-IN"]
    cfg = config(env)
    assert cfg["TTS_VOICE"] == "vijay_ta_narration"  # TTS_VOICES by base code
    hindi = for_call(cfg, "hi-IN")
    assert hindi["LANG"].code == "hi" and hindi["TTS_VOICE"] == "ritu_hi_conversation"
    english = for_call(cfg, "en-IN")
    assert english["LANG"] is None and english["LANGUAGE"] == "en-IN" and english["TTS_VOICE"] == "shubh"
    assert not english["SPEECH_SECTION"] and hindi["SPEECH_SECTION"]
    assert for_call(cfg, "fr-FR")["LANGUAGE"] == "ta-IN"  # not offered: the default
    assert for_call(cfg, "hi-IN", voice="my-clip")["TTS_VOICE"] == "my-clip"  # picked on the page wins


# ---- prompt

def test_indian_language_prompt():
    prompt = system_prompt("You are Meena, a florist in Mylapore.", TAMIL)
    assert prompt.startswith("You are Meena") and SPOKEN in prompt
    assert prompt.endswith("answer in theirs.")  # the language line last
    assert "every line you say is in Tamil" in prompt and "not a switch: stay in Tamil" in prompt
    assert "## how you sound" in prompt and "இருக்கு not இருக்கிறது" in prompt  # kit/speech.ta.md
    assert "This call is in Tamil:" in prompt and "English letters" in prompt
    native = system_prompt("x", {**TAMIL, "MIXED_SCRIPT": "native"})
    assert "in Tamil script, spelled the way they sound" in native
    telugu = system_prompt("x", config({**SARVAM, "LANGUAGE": "te-IN"}))
    assert "in Telugu, talking the way Telugu speakers" in telugu and "{name}" not in telugu  # kit/speech.indic.md
    assert "This call is in" not in system_prompt("x", config({}))  # English: as upstream


# ---- per-turn notes

@pytest.mark.parametrize("cfg, line", [
    (TAMIL, "சரி வரேன்"), (TAMIL, "சரி, அப்புறம் பேசலாம்"), (TAMIL, "seri varen da"), (TAMIL, "ok bye"),
    (HINDI, "अच्छा ठीक है, अब चलता हूँ"), (HINDI, "phir baat karte hain"), (HINDI, "chalo bye"),
])
def test_goodbye_in_the_call_language(cfg, line):
    assert turn_note(line, "s", cfg) == GOODBYE


@pytest.mark.parametrize("cfg, line", [
    (HINDI, "मैं उसका ध्यान रखता हूँ"), (HINDI, "हम रोज़ मिलते हैं"), (HINDI, "टाटा की गाड़ी ली"),
    (TAMIL, "நான் ஒரு பை வாங்கினேன்"), (TAMIL, "நேத்து நான் கிளம்பினேன்"),
])
def test_no_goodbye_on_lookalikes(cfg, line):  # a false goodbye makes the agent say goodbye mid-call
    assert turn_note(line, "s", cfg) != GOODBYE


@pytest.mark.parametrize("cfg, line", [
    (TAMIL, "இப்போ கட் பண்ணிடுவேன்"), (TAMIL, "வாய மூடு"), (TAMIL, "நாளைக்கு காலைல ஞாபகப்படுத்து"),
    (HINDI, "फोन काट दूँगा मैं"), (HINDI, "चुप कर यार"), (HINDI, "मुझे कल सुबह याद दिला देना"),
])
def test_no_size_note_when_the_moment_has_a_job(cfg, line):
    assert size_note(line, "s", cfg["LANG"]) is None


def test_size_notes_are_seconds_in_an_indian_language():
    notes = {size_note("இன்னிக்கு office-ல ஒரே tension", f"s{i}", TAMIL["LANG"]) for i in range(60)}
    assert notes <= set(langs.SPOKEN_BANDS.values()) and len(notes) > 1
    assert all("seconds" in n or "one or two words" in n for n in notes)
    assert size_note("I finally fixed the bike", "s") in BANDS.values()  # English: the trained word counts


def test_questions_are_never_bare():  # a question gets at least a short sentence back
    for i in range(80):
        assert size_note("நீ எங்க இருக்க", f"q{i}", TAMIL["LANG"]) != langs.SPOKEN_BANDS["bare"]
        assert size_note("तुम कहाँ हो", f"q{i}", HINDI["LANG"]) != langs.SPOKEN_BANDS["bare"]


def test_indic_words_survive_the_edges():  # Python's \b splits Indic words at vowel signs; the cues must not
    assert langs.cue(TAMIL["LANG"], "question", "நீ எங்க இருக்க")
    assert not langs.cue(TAMIL["LANG"], "question", "நான் வீட்டுல இருக்கேன்")
    assert langs.cue(HINDI["LANG"], "question", "kya baat hai")
    assert not langs.cue(HINDI["LANG"], "question", "maine khana kha liya")


# ---- the laugh

@pytest.mark.parametrize("env, tag", [
    ({}, "[laughter]"), ({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"}, "[laughter]"),
    ({"TTS_PROVIDER": "elevenlabs", "ELEVEN_API_KEY": "k", "TTS_MODEL": "eleven_v3_conversational"}, "[laughs]"),
    ({"TTS_PROVIDER": "elevenlabs", "ELEVEN_API_KEY": "k"}, ""),  # turbo/flash would read the tag aloud
    (SARVAM, ""), ({**SARVAM, "LAUGH_TAG": "none"}, ""), ({**SARVAM, "LAUGH_TAG": "[laughs]"}, "[laughs]"),
])
def test_laugh_tag_by_voice(env, tag):
    assert laugh_tag(config(env)) == tag


def test_laugh_tags_split_across_chunks():
    swap = langs.LaughTags("[laughs]")
    assert "".join([swap.push("ha, good one [laugh"), swap.push("ter] no way"), swap.flush()]) == "ha, good one [laughs] no way"
    swap = langs.LaughTags("")
    assert "".join([swap.push("அய்யோ [laughter] சரி "), swap.push("[laughs"), swap.push("]"), swap.flush()]) == "அய்யோ சரி "
    swap = langs.LaughTags("")
    assert "".join([swap.push("a [bracket"), swap.push(" that never closes"), swap.flush()]) == "a [bracket that never closes"


# ---- latency lines

def test_latency_lines():
    assert latency_line("assistant", {"e2e_latency": 1.234, "llm_node_ttft": 0.4}) == "llm_node_ttft 0.40s, e2e_latency 1.23s"
    assert latency_line("user", {"end_of_turn_delay": 0.61}) == "end_of_turn_delay 0.61s"
    assert latency_line("system", {"e2e_latency": 1}) is None and latency_line("assistant", {}) is None
    assert latency_summary([1.0, 2.0, 3.0, None]) == "reply gap median 2.00 s, p90 3.00 s, max 3.00 s over 3 replies"
    assert latency_summary([]) is None


# ---- the providers the agent builds (constructed only: nothing is sent)

@pytest.fixture(scope="module")
def agent():
    os.environ.update(STT_PROVIDER="local", TTS_PROVIDER="local", SARVAM_API_KEY="k", CARTESIA_API_KEY="k",
                      ELEVEN_API_KEY="k", DEEPGRAM_API_KEY="k")
    import agent
    return agent


def test_sarvam_stt_and_tts(agent):
    stt = agent.make_stt({**TAMIL, "STT_MODE": "codemix"})
    assert stt.model == "saaras:v4" and stt._opts.language == "ta-IN" and stt._opts.mode == "codemix"
    tts = agent.make_tts(TAMIL)
    assert tts._opts.target_language_code == "ta-IN" and tts._opts.speaker.endswith(("_ta_narration", "_ta_ads"))
    assert agent.make_tts(HINDI)._opts.speaker.endswith(("_hi_conversational", "_hi_conversation"))  # those styles first
    odia = config({**SARVAM, "LANGUAGE": "or-IN"})
    assert agent.make_tts(odia)._opts.target_language_code == "od-IN"  # Sarvam's code for Odia
    assert agent.stt_language({**HINDI, "STT_LANGUAGE": "unknown"}) == "unknown"


def test_other_voices_get_the_language(agent):
    cart = agent.make_tts(config({"STT_PROVIDER": "sarvam", "SARVAM_API_KEY": "k", "TTS_PROVIDER": "cartesia",
                                  "CARTESIA_API_KEY": "k", "TTS_MODEL": "sonic-3.6", "LANGUAGE": "ta-IN"}))
    assert cart._opts.language == "ta" and cart._opts.word_timestamps is False
    eleven = agent.make_tts(config({"STT_PROVIDER": "sarvam", "SARVAM_API_KEY": "k", "TTS_PROVIDER": "elevenlabs",
                                    "ELEVEN_API_KEY": "k", "LANGUAGE": "hi-IN"}))
    assert eleven._opts.language == "hi"
    upstream = agent.make_tts(config({"TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "k"}))
    assert upstream._opts.language == "en"  # English: the plugin's own default, as upstream


def test_turn_handling(agent):
    assert agent.turn_handling(config({}))["turn_detection"].__class__.__name__ == "TurnDetector"
    th = agent.turn_handling(config({**SARVAM, "LANGUAGE": "ta-IN", "TURN_DETECTION": "stt", "ENDPOINT_MIN_S": "0.25"}))
    assert th["turn_detection"] == "stt" and th["endpointing"] == {"min_delay": 0.25}
    assert "endpointing" not in agent.turn_handling(config({}))


def test_own_tts_server_hears_the_language(agent, monkeypatch):
    from aiohttp import web
    from livekit.agents import APIConnectOptions, utils
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return web.Response(body=b"\0\0" * 2400, content_type="audio/pcm")

    async def go():
        app = web.Application()
        app.router.add_post("/v1/audio/speech", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        utils.http_context._new_session_ctx()
        cfg = config({**SARVAM, "TTS_PROVIDER": "openai-compatible", "TTS_BASE_URL": f"http://127.0.0.1:{port}",
                      "LANGUAGE": "ta-IN", "TTS_VOICE": "Kayal", "TTS_EXTRA_BODY": '{"speed": 1.05}'})
        try:
            await agent.SpeechServer(cfg).synthesize("வணக்கம்", conn_options=APIConnectOptions(max_retry=0)).collect()
        finally:
            await utils.http_context.http_session().close()
            await runner.cleanup()
    asyncio.run(go())
    assert seen == {"input": "வணக்கம்", "voice": "Kayal", "response_format": "pcm", "language": "ta", "speed": 1.05}


# ---- the page

@pytest.fixture(scope="module")
def site():
    os.environ.update(LIVEKIT_API_KEY="devkey", LIVEKIT_API_SECRET="a-test-secret-of-at-least-32-chars",
                      LANGUAGE="ta-IN", CALL_LANGUAGES="hi-IN,en-IN")
    sys.path.insert(0, str(Path(__file__).parent.parent / "web"))
    import server
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    for k in ("LANGUAGE", "CALL_LANGUAGES"):
        os.environ.pop(k, None)


def test_the_page_offers_the_languages_and_the_token_carries_one(site):
    with urllib.request.urlopen(site + "/languages") as r:
        got = json.loads(r.read())
    assert got["default"] == "ta-IN" and [l["code"] for l in got["languages"]] == ["ta-IN", "hi-IN", "en-IN"]
    assert got["languages"][0]["native"] == "தமிழ்"

    def token(body):
        req = urllib.request.Request(site + "/token", data=json.dumps(body).encode(), method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                claims = json.loads(r.read())["token"].split(".")[1]
                return 200, json.loads(base64.urlsafe_b64decode(claims + "=="))
        except urllib.error.HTTPError as e:
            return e.code, None
    code, claims = token({"prompt": "x", "language": "hi-IN"})
    assert code == 200 and claims["attributes"] == {"language": "hi-IN"}
    assert token({"prompt": "x", "language": "fr-FR"})[0] == 400


# ---- the local IndicConformer server (serve/indic_stt.py), with a stand-in for the model

def test_indic_stt_server():
    sys.path.insert(0, str(Path(__file__).parent.parent / "serve"))
    import indic_stt
    calls = []

    def recognize(audio, rate, code):
        calls.append((len(audio), rate, code))
        return "" if len(calls) == 1 else "வணக்கம்"  # empty first: the server asks again with silence around it
    transcribe = indic_stt.transcriber(recognize, "ta")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.zeros(8000)).astype(np.int16).tobytes())
    assert transcribe(buf.getvalue(), "ta") == "வணக்கம்"
    assert calls == [(8000, 16000, "ta"), (16000, 16000, "ta")]
    assert indic_stt.language_of("od-IN", "ta") == "or" and indic_stt.language_of(None, "hi") == "hi"
    with pytest.raises(ValueError, match="IndicConformer speaks"):
        indic_stt.language_of("fr", "ta")


# ---- latency settings and the lab's report

def test_latency_settings(agent):
    cfg = config({"VAD_MIN_SILENCE_S": "0.3", "PREEMPTIVE_TTS": "1", "SENTENCE_MIN_CHARS": "6"})
    assert cfg["VAD_MIN_SILENCE_S"] == 0.3 and cfg["PREEMPTIVE_TTS"] and cfg["SENTENCE_MIN_CHARS"] == 6
    assert agent.turn_handling(cfg)["preemptive_generation"] == {"preemptive_tts": True}
    assert "preemptive_generation" not in agent.turn_handling(config({}))
    voice = agent.make_tts(cfg)
    assert voice.__class__.__name__ == "StreamAdapter" and voice.capabilities.streaming
    assert agent.make_tts(config({})).__class__.__name__ == "SpeechServer"  # blank: LiveKit's own splitter, as upstream


def test_lab_report(tmp_path):
    sys.path.insert(0, str(Path(__file__).parent.parent / "lab"))
    import report
    call = {"hello": 1.5, "turns": [{"gap": 1.2, "early": False, "pause": False}, {"gap": None, "early": False, "pause": False},
                                    {"gap": 0.9, "early": True, "pause": True}, {"gap": 1.5, "early": False, "pause": False}]}
    (tmp_path / "call1.json").write_text(json.dumps(call))
    (tmp_path / "agent.log").write_text("assistant turn: llm_node_ttft 0.40s, e2e_latency 1.10s\n"
                                        "assistant turn: llm_node_ttft 0.20s, e2e_latency 0.90s\n")
    row = report.summarize(tmp_path)
    assert (row["replies"], row["missed"], row["gap_median"], row["cut_into_pause"]) == (3, 1, 1.2, "1/1")
    assert row["stages"] == {"llm_node_ttft": 0.3, "e2e_latency": 1.0}
    assert "**1.20**" in report.table([row])


def test_vad_silence_floor_with_the_turn_detector():
    with pytest.raises(ValueError, match="below 0.25"):
        config({"VAD_MIN_SILENCE_S": "0.2"})
    assert config({"VAD_MIN_SILENCE_S": "0.25"})["VAD_MIN_SILENCE_S"] == 0.25
    assert config({"VAD_MIN_SILENCE_S": "0.2", "TURN_DETECTION": "vad"})["VAD_MIN_SILENCE_S"] == 0.2


def test_hello_in_the_call_language():
    from kit.helpers import HELLO, hello
    assert hello(HINDI) == HELLO.replace("Greet them in one short line", "Greet them in Hindi, in one short line")
    assert hello(config({})) == HELLO  # English: as upstream


def test_whisper_loop_collapsed():
    sys.path.insert(0, str(Path(__file__).parent.parent / "serve"))
    import indic_stt
    assert indic_stt.collapse_repeats("ஹா " * 60 + "சரி") == "ஹா ஹா சரி"
    assert indic_stt.collapse_repeats("ஹா ஹா, இருக்கலாம்.") == "ஹா ஹா, இருக்கலாம்."  # as said: kept
    assert indic_stt.collapse_repeats("बाय बाय बाय बाय") == "बाय बाय बाय बाय"  # four is still speech
    assert indic_stt.collapse_repeats("no no no no no no") == "no no"


def test_stt_health_says_which_recognizer():
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    sys.path.insert(0, str(Path(__file__).parent.parent / "serve"))
    import indic_stt

    async def ask():
        info = {"backend": "indicconformer", "decoder": "ctc", "providers": ["CUDAExecutionProvider"]}
        client = TestClient(TestServer(indic_stt.app(lambda *a: "x", info)))
        await client.start_server()
        try:
            r = await client.get("/health")
            return r.status, await r.json()
        finally:
            await client.close()
    status, body = asyncio.run(ask())
    assert status == 200 and body == {"ok": True, "backend": "indicconformer", "decoder": "ctc",
                                      "providers": ["CUDAExecutionProvider"]}
