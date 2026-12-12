"""The prompt kit's helpers and the config. Pure Python (no LiveKit import), so the tests need nothing installed.

size_note: the reply-length note put after each caller line (BANDS and the seeded band draw). It gives no note when the
moment has a job: a goodbye, a hang-up threat, rudeness, a request. HELLO opens the call, GOODBYE answers a goodbye,
and a quiet line gets NEXT_WORD, then CHECK_IN, then GIVE_UP."""
import hashlib, json, os, random, re, statistics
from pathlib import Path

from kit import langs

KIT = Path(__file__).parent

BANDS = {
    'bare': "This turn: just react, one to three words. No question.",
    'short': "This turn: one short spoken sentence, about five to ten words. No question unless you need one.",
    'mid': "This turn: two or three spoken sentences, about twelve to twenty-five words, joined with and, so, but.",
    'long': ("This turn: they asked for it, so give it: thirty to forty spoken words, a little run of thought, joined with and, so, but, "
             "the way people talk when they get going. One point, no list."),
}
ASK = re.compile(r"\?|\b(what should|what do you|should i|do i|how do i|any (?:idea|tips)|recommend|where should|which)\b", re.I)
NEWS = re.compile(r"\b(guess what|so,? |okay,? so|i (?:got|did|tried|found|bought|finally)|my \w+ (?:just|told|came|is))\b", re.I)
BYE = re.compile(r"\b(bye|talk soon|gotta go|let you go|i'?ll let you|off to|going to go)\b", re.I)
THREAT = re.compile(r"\b(?:hang up|end (?:the|this) call|i'?m (?:gonna|going to) hang up)\b", re.I)
RUDE = re.compile(r"\b(?:shut up|fuck (?:you|off)|you'?re (?:useless|stupid|an idiot|boring)|idiot|moron)\b", re.I)
REQUEST = re.compile(r"\b(?:book|remind me|text me|call me back|weather|what time|play (?:me|something)|send)\b", re.I)
QUESTION = re.compile(r"\?|^\s*(?:what|how|why|where|when|who|which|should|do|does|did|is|are|can|could|would|will)\b", re.I)

MAX_PROMPT = 8000  # characters of the caller's prompt the page may send
DEFAULT_PROMPT = ("You're Mika, twenty-seven, and you've just picked up a call from someone new. You work mornings at a small bakery, you have too many plants, and you're nosy about people in a nice way. Talk like a real person on the phone: short, casual, a little playful. Ask them things, react honestly, laugh when something's funny, and say so when you don't know. If they ask whether you're an AI, say yes, a voice made by Ego, then carry on.")  # with no prompt and no PROMPT_FILE; also the page's starting text
SPOKEN = ("Everything you write is spoken aloud on a phone call: write only the words you would say. No lists, markdown, "
          "emoji or stage directions. Write numbers and times the way you would say them.")
HELLO = ("The caller just connected and nothing has been said yet. Greet them in one short line, as your prompt says you "
         "are; do not offer a list of what you can do.")


def hello(cfg):
    """HELLO, in the call's language for an Indian language: the first line sets the language the model keeps to"""
    lang = cfg.get("LANG")
    return HELLO if not lang else HELLO.replace("Greet them in one short line", f"Greet them in {lang.name}, in one short line")


GOODBYE = "They asked to end the call. Say goodbye in one short line, your own words. Nothing else."
NEXT_WORD = (
    "It has gone quiet for a few seconds since your last line. Read the conversation and decide whose word is next. "
    "If they asked you for something you cannot do, say so in one short sentence. If you asked them something and "
    "they have not answered, it is theirs: check, in one short line in your own voice, that they are still with you. "
    "Otherwise carry the conversation on in one short line."
)
CHECK_IN = (
    "It has gone quiet. In one short sentence, in your own voice, ask whether they are there and say you cannot hear "
    "them, like \"hey, are you there? I can't hear you.\" Then listen. Do not say goodbye yet."
)
GIVE_UP = (
    "You asked whether they were there and heard nothing back. In one short sentence, in your own voice, say you are "
    "not hearing anything, they should call you back, and goodbye, like \"I'm not hearing anything, just call me back. "
    "Bye.\" Say nothing after it; the line will drop on its own."
)
QUIET = (NEXT_WORD, CHECK_IN, GIVE_UP)  # one per stretch of quiet, in this order; after GIVE_UP the call ends


def _draw(seed, weights):
    rnd = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    return rnd.choices(list(weights), list(weights.values()))[0]


ENGLISH_CUES = {"bye": BYE, "threat": THREAT, "rude": RUDE, "request": REQUEST, "ask": ASK, "news": NEWS,
                "question": QUESTION}


def _has(kind, caller, lang):
    """the English cue, or the call language's (kit/langs.py): code-mixed callers use both"""
    return bool(ENGLISH_CUES[kind].search(caller)) or langs.cue(lang, kind, caller)


def size_note(caller, seed, lang=None):
    """-> a BANDS line (SPOKEN_BANDS in an Indian language), or None when the moment has a job (goodbye, threat, rude,
    a request). lang: a kit.langs.Lang, or None for the English call."""
    c = caller or ""
    if any(_has(k, c, lang) for k in ("bye", "threat", "rude", "request")):
        return None
    if _has("ask", c, lang):
        w = {'bare': 0.05, 'short': 0.3, 'mid': 0.4, 'long': 0.25}
    elif _has("news", c, lang) or len(c.split()) >= (lang.long_words if lang else 14):
        w = {'bare': 0.15, 'short': 0.35, 'mid': 0.35, 'long': 0.15}
    else:
        w = {'bare': 0.12, 'short': 0.38, 'mid': 0.35, 'long': 0.15}
    b = _draw(seed, w)
    if b == "bare" and _has("question", c, lang):
        b = _draw("q|" + seed, {"short": 0.6, "mid": 0.4})
    return (langs.SPOKEN_BANDS if lang else BANDS)[b]


def turn_note(caller, seed, cfg):
    """The system note that goes right after the caller's line this turn, or None."""
    lang = cfg.get("LANG")
    if cfg["GOODBYE_NOTE"] and _has("bye", caller or "", lang):
        return GOODBYE
    return size_note(caller, seed, lang) if cfg["SIZE_NOTE"] else None


def system_prompt(caller_prompt, cfg):
    """The caller's prompt from the page, else PROMPT_FILE, else DEFAULT_PROMPT; then the speech section if on (the
    call language's in an Indian language), then SPOKEN, the one line every voice call needs, then the language line
    (Indian languages only)."""
    prompt = caller_prompt.strip() or (cfg["PROMPT_FILE"] and (KIT.parent / cfg["PROMPT_FILE"]).read_text().strip()) \
        or DEFAULT_PROMPT
    lang = cfg.get("LANG")
    if cfg["SPEECH_SECTION"]:
        prompt += "\n\n" + (langs.speech_section(lang) if lang else (KIT / "speech.md").read_text())
    prompt += "\n\n" + SPOKEN
    if lang:  # last, nearest the conversation: a model tuned on English calls drifts back to English without it
        prompt += "\n\n" + langs.language_line(lang, cfg.get("MIXED_SCRIPT", "latin"))
    return prompt


def nudge(session, said, log, hang_up):
    """Into a stretch of quiet: QUIET[said["n"]] (NEXT_WORD, then CHECK_IN, then GIVE_UP and hang_up() once it has
    played). said: {"n": prompts since the caller last spoke}. Nothing while the session is closing (the caller hung
    up); a closing session's refusal is logged as info, not raised. -> the prompt asked for, or None."""
    if said["n"] >= len(QUIET) or session._is_closing():
        return None
    prompt = QUIET[said["n"]]
    try:
        handle = session.generate_reply(instructions=prompt)
    except RuntimeError as e:
        if "AgentSession is closing" not in str(e):
            raise
        log.info("silence prompt dropped: the session is closing")
        return None
    said["n"] += 1
    if prompt is GIVE_UP:
        handle.add_done_callback(lambda h: None if h.interrupted else hang_up())  # they spoke over it: stay on
    else:
        session.reset_away_timer()  # the user is "away"; back to listening, so the timer runs again after this line
    return prompt


DEFAULTS = {
    "MODEL_PROVIDER": "openai-compatible",
    "MODEL_BASE_URL": "http://127.0.0.1:8000/v1", "MODEL_API_KEY": "none", "MODEL_NAME": "call",
    "MODEL_TEMPERATURE": "0.9", "MODEL_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}',
    "LANGUAGE": "", "CALL_LANGUAGES": "", "MIXED_SCRIPT": "latin",
    "STT_PROVIDER": "local", "STT_MODEL": "", "STT_BASE_URL": "", "STT_API_KEY": "", "STT_LANGUAGE": "", "STT_MODE": "",
    "TTS_PROVIDER": "local", "TTS_MODEL": "", "TTS_VOICE": "", "TTS_VOICES": "{}", "TTS_BASE_URL": "", "TTS_API_KEY": "",
    "TTS_FORM": "json", "TTS_SAMPLE_RATE": "24000", "TTS_EXTRA_BODY": "{}", "LAUGH_TAG": "",
    "TURN_DETECTION": "model", "EOT_THRESHOLDS": "{}", "ENDPOINT_MIN_S": "", "ENDPOINT_MAX_S": "", "VAD_MIN_SILENCE_S": "",
    "PREEMPTIVE_TTS": "0", "SENTENCE_MIN_CHARS": "",
    "PROMPT_FILE": "", "SPEECH_SECTION": "", "SIZE_NOTE": "1", "HELLO_NOTE": "1", "GOODBYE_NOTE": "1",
    "SILENCE_NUDGE_S": "8",
}
CHOICES = {"STT_PROVIDER": ("local", "deepgram", "openai", "openai-compatible", "sarvam"),
           "TTS_PROVIDER": ("local", "cartesia", "elevenlabs", "openai", "openai-compatible", "sarvam"),
           "TTS_FORM": ("json", "form"), "MODEL_PROVIDER": ("openai-compatible", "sarvam"),
           "STT_MODE": ("", "transcribe", "codemix", "translit", "verbatim"), "MIXED_SCRIPT": ("latin", "native"),
           "TURN_DETECTION": ("model", "stt", "vad"), "SPEECH_SECTION": ("", "0", "1")}
# serve/speech.py, which ./up.sh starts for STT_PROVIDER=local or TTS_PROVIDER=local (a blank *_BASE_URL means these)
LOCAL_URL = {"STT": "http://127.0.0.1:8301/v1", "TTS": "http://127.0.0.1:8301"}
MIN_VAD_SILENCE_S = 0.25  # livekit-agents 1.8: the turn detector needs the voice detector's silence at least this long
KEYS = {"deepgram": "DEEPGRAM_API_KEY", "openai": "OPENAI_API_KEY", "cartesia": "CARTESIA_API_KEY",
        "elevenlabs": "ELEVEN_API_KEY", "sarvam": "SARVAM_API_KEY"}
FLAGS = ("SIZE_NOTE", "HELLO_NOTE", "GOODBYE_NOTE", "PREEMPTIVE_TTS")
# the local speech server speaks English and European languages only (Parakeet TDT 0.6B v3; Breeze TTS 2, Qwen3-TTS)
NO_INDIC = {"STT": ("STT_PROVIDER=local (Parakeet) does not hear {name}: use STT_PROVIDER=sarvam (SARVAM_API_KEY), "
                    "deepgram, or openai-compatible with serve/indic_stt.sh (docs/INDIC.md)"),
            "TTS": ("TTS_PROVIDER=local (Breeze TTS 2, Qwen3-TTS) does not speak {name}: use TTS_PROVIDER=sarvam, cartesia, "
                    "elevenlabs, or openai-compatible with serve/maya_tts.sh (docs/INDIC.md)")}


def _json(cfg, key, check):
    """a JSON setting -> its value; check(value) says whether it has the right shape"""
    try:
        value = json.loads(cfg[key])
    except ValueError as e:
        raise ValueError(f"{key} is not valid JSON: {e}") from None
    if not check(value):
        raise ValueError(f"{key}={cfg[key]}: not the shape .env.example describes")
    return value


def call_languages(env):
    """LANGUAGE, then CALL_LANGUAGES (comma-separated), as codes the page offers (bcp47, "en" for English); the first is
    the default. Unknown codes -> ValueError."""
    out = []
    for v in [(env.get("LANGUAGE") or "").strip()] + (env.get("CALL_LANGUAGES") or "").split(","):
        if v.strip() or not out:
            lang, bcp = langs.parse(v)
            code = bcp or "en"
            if code not in out:
                out.append(code)
    return out


def config(env):
    """env (os.environ) -> settings, with defaults. Unknown providers, missing keys and bad JSON fail here, at start.
    The result is set for the default call language; for_call() sets it for another one."""
    cfg = {k: (env.get(k) or "").strip() or v for k, v in DEFAULTS.items()}
    for k, ok in CHOICES.items():
        if cfg[k] not in ok:
            raise ValueError(f"{k}={cfg[k]!r}: use one of {', '.join(o or '(blank)' for o in ok)}")
    for k in ("STT", "TTS"):
        if cfg[f"{k}_PROVIDER"] == "local":
            cfg[f"{k}_BASE_URL"] = cfg[f"{k}_BASE_URL"] or LOCAL_URL[k]
        if cfg[f"{k}_PROVIDER"] == "openai-compatible" and not cfg[f"{k}_BASE_URL"]:
            raise ValueError(f"{k}_PROVIDER=openai-compatible needs {k}_BASE_URL")
        key = KEYS.get(cfg[f"{k}_PROVIDER"])
        if key and not (env.get(key) or "").strip():
            raise ValueError(f"{k}_PROVIDER={cfg[f'{k}_PROVIDER']} needs {key} (set it in .env)")
    if cfg["MODEL_PROVIDER"] == "sarvam" and not (env.get("SARVAM_API_KEY") or "").strip():
        raise ValueError("MODEL_PROVIDER=sarvam needs SARVAM_API_KEY (set it in .env)")
    cfg["CALL_LANGUAGES"] = call_languages(env)
    for code in cfg["CALL_LANGUAGES"]:
        lang, _ = langs.parse(code)
        for k in ("STT", "TTS"):
            if lang and cfg[f"{k}_PROVIDER"] == "local":
                raise ValueError(NO_INDIC[k].format(name=lang.name))
    for k in FLAGS:
        cfg[k] = cfg[k] == "1"
    cfg["MODEL_TEMPERATURE"] = float(cfg["MODEL_TEMPERATURE"])
    cfg["MODEL_EXTRA_BODY"] = _json(cfg, "MODEL_EXTRA_BODY", lambda v: isinstance(v, dict))
    cfg["TTS_EXTRA_BODY"] = _json(cfg, "TTS_EXTRA_BODY", lambda v: isinstance(v, dict))
    cfg["TTS_VOICES"] = _json(cfg, "TTS_VOICES", lambda v: isinstance(v, dict) and all(
        isinstance(x, str) for x in v.values()))
    cfg["EOT_THRESHOLDS"] = _json(cfg, "EOT_THRESHOLDS", lambda v: isinstance(v, dict) and all(
        isinstance(x, (int, float)) and 0 < x < 1 for x in v.values()))
    for k in ("ENDPOINT_MIN_S", "ENDPOINT_MAX_S", "VAD_MIN_SILENCE_S"):
        cfg[k] = float(cfg[k]) if cfg[k] else None
    if cfg["TURN_DETECTION"] == "model" and cfg["VAD_MIN_SILENCE_S"] is not None and \
            cfg["VAD_MIN_SILENCE_S"] < MIN_VAD_SILENCE_S:
        # LiveKit refuses the session at the first call (no reply, an error in the agent's log): say so at start instead
        raise ValueError(f"VAD_MIN_SILENCE_S={cfg['VAD_MIN_SILENCE_S']:g} is below {MIN_VAD_SILENCE_S:g} s, the least "
                         "LiveKit's turn detector (TURN_DETECTION=model) works with: raise it, or set TURN_DETECTION=vad")
    cfg["TTS_SAMPLE_RATE"] = int(cfg["TTS_SAMPLE_RATE"])
    cfg["SENTENCE_MIN_CHARS"] = int(cfg["SENTENCE_MIN_CHARS"]) if cfg["SENTENCE_MIN_CHARS"] else None
    cfg["SILENCE_NUDGE_S"] = float(cfg["SILENCE_NUDGE_S"])
    cfg["SPEECH_SECTION_SET"] = cfg["SPEECH_SECTION"]  # "" (blank) = on for an Indian language, off for English
    cfg["TTS_VOICE_SET"] = cfg["TTS_VOICE"]
    return for_call(cfg)


def for_call(cfg, language=None, voice=None):
    """The settings for one call: language (a code from CALL_LANGUAGES, from the page; else the default) and voice
    (picked on the page; else TTS_VOICES for the language, else TTS_VOICE). -> a new dict with LANGUAGE (bcp47, "" for
    the upstream English call), LANG (kit.langs.Lang or None), SPEECH_SECTION and TTS_VOICE set."""
    code = language if language in cfg["CALL_LANGUAGES"] else cfg["CALL_LANGUAGES"][0]
    lang, bcp = langs.parse("" if code == "en" else code)
    section = cfg["SPEECH_SECTION_SET"]
    voices = cfg["TTS_VOICES"]
    pick = voice or voices.get(bcp) or (lang and voices.get(lang.code)) or (not lang and voices.get("en")) \
        or cfg["TTS_VOICE_SET"]
    return {**cfg, "LANGUAGE": bcp, "LANG": lang, "TTS_VOICE": pick or "",
            "SPEECH_SECTION": section == "1" or (section == "" and lang is not None)}


def laugh_tag(cfg):
    """What the model's [laughter] becomes for this voice: LAUGH_TAG ("none" removes it), else by provider. Cartesia and
    the local Breeze TTS 2 laugh at [laughter]; ElevenLabs v3/v4 at [laughs]; Sarvam and OpenAI voices have no laugh
    tag and would read one aloud. openai-compatible: [laughter] as upstream (set LAUGH_TAG for your server)."""
    if cfg["LAUGH_TAG"]:
        return "" if cfg["LAUGH_TAG"].lower() == "none" else cfg["LAUGH_TAG"]
    p = cfg["TTS_PROVIDER"]
    if p in ("local", "cartesia", "openai-compatible"):
        return "[laughter]"
    if p == "elevenlabs" and cfg["TTS_MODEL"].startswith(("eleven_v3", "eleven_v4")):
        return "[laughs]"
    return ""


# ---- per-turn latency, from LiveKit's metrics on each chat message (logged by agent.py; README, Latency)
TURN_TIMES = {"user": ("end_of_turn_delay", "transcription_delay"),
              "assistant": ("llm_node_ttft", "llm_node_ttfs", "tts_node_ttfb", "e2e_latency")}


def latency_line(role, metrics):
    """-> 'e2e_latency 1.41s, llm_node_ttft 0.38s, ...' for a chat message's metrics, or None when it has none"""
    times = [(k, metrics[k]) for k in TURN_TIMES.get(role, ()) if isinstance(metrics.get(k), (int, float))]
    return ", ".join(f"{k} {v:.2f}s" for k, v in times) or None


def latency_summary(values):
    """reply gaps in seconds -> 'reply gap median 1.42 s, p90 2.10 s, max 2.80 s over 12 replies', or None"""
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    p90 = v[min(len(v) - 1, round(0.9 * (len(v) - 1)))]
    return f"reply gap median {statistics.median(v):.2f} s, p90 {p90:.2f} s, max {v[-1]:.2f} s over {len(v)} replies"


def platform(system, machine, nvidia):
    """Where ./up.sh runs the model and the local voice: "mlx" on an Apple Silicon Mac, "cuda" with nvidia-smi, else None.
    system, machine: platform.system(), platform.machine(); nvidia: nvidia-smi is on the PATH."""
    if system == "Darwin" and machine == "arm64":
        return "mlx"
    return "cuda" if nvidia else None


# The published builds ./up.sh picks from when MODEL_WEIGHTS is blank, with their download size in GB (README, MODEL_WEIGHTS)
BUILDS = {"mlx-4bit": ("ego-ai/Gemma-4-31B-Persona-Voice-mlx-4bit", 17.3), "mlx-6bit": ("ego-ai/Gemma-4-31B-Persona-Voice-mlx-6bit", 24.9),
          "merged": ("ego-ai/Gemma-4-31B-Persona-Voice", 62.5), "W4A16": ("ego-ai/Gemma-4-31B-Persona-Voice-W4A16", 19.1)}
# download sizes of the local speech models in GB (serve/speech.sh): Parakeet; Breeze TTS 2 on a Mac (4-bit), on NVIDIA (bf16);
# a Qwen3-TTS preset voice
SPEECH_GB = {"stt": 0.67, "mlx": 3.0, "cuda": 7.7, "preset": 2.5}
HOSTED_SPEECH = ("In .env set hosted speech: STT_PROVIDER=deepgram with DEEPGRAM_API_KEY, and TTS_PROVIDER=cartesia with "
                 "CARTESIA_API_KEY (or openai, elevenlabs; README, Choosing providers). Then ./up.sh again.")
HOSTED = ("Run the model somewhere else and the rest here: in .env set MODEL_BASE_URL to any OpenAI-compatible /v1 endpoint "
          "(a hosted API or your own server), with MODEL_API_KEY and MODEL_NAME. " + HOSTED_SPEECH +
          " The room server, the agent and the page still run on this computer.")


def pick_weights(engine, mem_gb, gpu_gb, local_speech):
    """The build for this machine when MODEL_WEIGHTS is blank -> (BUILDS key, why, settings ./up.sh sets unless already set).
    Key None: no local route, and why says what to do. engine: platform(); mem_gb: memory (a Mac); gpu_gb: the first GPU's
    memory (NVIDIA); local_speech: STT_PROVIDER or TTS_PROVIDER is local. Limits: README, What Mac you need and the NVIDIA table."""
    mem, gpu = f"{mem_gb:.0f} GB of memory", f"GPU with {gpu_gb:.0f} GB"
    if engine == "mlx":
        if mem_gb >= 64:
            return "mlx-6bit", f"{mem}: room for the 6-bit build (a whole call peaks near 37 GB)", {}
        if mem_gb >= 48 or (mem_gb >= 36 and not local_speech):
            return "mlx-4bit", f"{mem}: the 4-bit build (a whole call with local speech peaked at 29.7 GB)", {}
        if mem_gb >= 36:
            return None, (f"{mem}: the 4-bit model fits only with hosted speech (with local speech a call peaked at 29.7 GB, "
                          "and macOS lets the GPU use about 28 GB of 36). " + HOSTED_SPEECH), {}
        return None, (f"{mem}: too little for the model here (17.6 GB of weights; macOS lets the GPU use about three "
                      "quarters of memory). " + HOSTED), {}
    if engine == "cuda":
        if gpu_gb >= 70:
            return "merged", f"{gpu}: the merged weights, FP8 at load", {}
        if gpu_gb >= 44:  # a 48 GB card shows about 45 GiB
            return "merged", f"{gpu}: the merged weights, FP8 at load, calls up to 2,000 tokens (about 1.7 GiB is left for them)", \
                {"MAX_LEN": "2000"}
        if gpu_gb >= 22:
            if local_speech:
                return None, f"{gpu}: the 4-bit model fits, the local voice beside it does not. " + HOSTED_SPEECH, {}
            return "W4A16", f"{gpu}: the 4-bit W4A16 build", {"GPU_MEM": "0.95"}
        return None, f"{gpu}: too little for the model (the 4-bit build is 17.4 GiB of weights). " + HOSTED, {}
    return None, HOSTED, {}


# what serve/speech.sh downloads on first start: (Hugging Face repo, GB)
STT_REPO = ("istupakov/parakeet-tdt-0.6b-v3-onnx", 0.67)
VOICE_REPO = {("mlx", "breeze"): ("mlx-community/Breeze-TTS-2-mlx-4bit", 3.0), ("cuda", "breeze"): ("BreezeBlue/Breeze-TTS-2", 7.7),
              ("mlx", "preset"): ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", 2.5),
              ("cuda", "preset"): ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", 2.5)}
ENVS_GB = {"mlx": 1, "cuda": 10}  # ponytail: rough size of the Python environments uv makes on first run (vLLM, PyTorch), not measured
LOCAL_MODEL_URLS = ("", "http://127.0.0.1:8000/v1", "http://127.0.0.1:8201/v1")


def plan(env, engine, mem_gb, gpu_gb, free_gb, cached):
    """What ./up.sh runs on this computer -> (weights, lines to print, settings to export, why it stops or None).
    env: os.environ after .env; engine: platform(); mem_gb: memory; gpu_gb: the first GPU's memory (0: none); free_gb: free
    disk where the downloads go; cached(repo): already in the Hugging Face cache. MODEL_WEIGHTS, when set, always wins."""
    cfg = config(env)
    weights = (env.get("MODEL_WEIGHTS") or "").strip()
    local_model = (env.get("MODEL_BASE_URL") or "").strip() in LOCAL_MODEL_URLS
    stt, tts = cfg["STT_PROVIDER"] == "local", cfg["TTS_PROVIDER"] == "local"
    lines, exports, get = [], {}, []
    if (local_model or stt or tts) and not engine:
        return None, lines, {}, ("This computer is neither an Apple Silicon Mac nor has an NVIDIA GPU (nvidia-smi), so the "
                                 "model and the local speech cannot run here. " + HOSTED)
    if local_model:
        if weights:
            lines.append(f"model: {weights} (MODEL_WEIGHTS)")
        else:
            key, why, exports = pick_weights(engine, mem_gb, gpu_gb, stt or tts)
            if not key:
                return None, lines, {}, why
            weights = BUILDS[key][0]
            exports = {k: v for k, v in exports.items() if not env.get(k)}
            lines.append(f"model: {weights}. {why}. MODEL_WEIGHTS in .env picks another.")
        if not os.path.isdir(weights):
            get.append((weights, {w: gb for w, gb in BUILDS.values()}.get(weights)))
    if stt:
        get.append(STT_REPO)
    if tts:
        voice = (cfg["TTS_VOICE"] or "mika").lower()
        kind = "breeze" if (KIT.parent / "serve" / "voices" / f"{voice}.wav").exists() else "preset"
        get.append((cfg["TTS_MODEL"], None) if cfg["TTS_MODEL"] else VOICE_REPO[engine, kind])
    get = [(repo, gb) for repo, gb in get if not cached(repo)]
    if get:
        need = sum(gb or 0 for _, gb in get) + ENVS_GB.get(engine, 0)
        lines.append("first start downloads: " + ", ".join(f"{r} ({gb} GB)" if gb else f"{r} (size not known here)" for r, gb in get)
                     + f", plus about {ENVS_GB.get(engine, 0)} GB of Python packages: about {need:.0f} GB. Free on disk: {free_gb:.0f} GB.")
        if need > free_gb:
            return None, lines, {}, (f"Not enough disk: about {need:.0f} GB to download, {free_gb:.0f} GB free. Free some "
                                     "space and run ./up.sh again, or download less: " + HOSTED)
    return weights, lines, exports, None
