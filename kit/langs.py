"""Call languages (fork addition): what changes when the call is in an Indian language instead of English.

LANGUAGE in .env (BCP-47: ta-IN, hi-IN, ...) picks the language; CALL_LANGUAGES adds more the page can pick per call.
Blank, en or en-US keeps the English call exactly as upstream. Pure Python (no LiveKit import), like helpers.py.

Three things change per language:
1. The prompt: a language line (speak the everyday spoken language, the English words its speakers really use, which
   script to write in) and, with SPEECH_SECTION, kit/speech.<code>.md (or the generic kit/speech.indic.md).
2. The per-turn notes. kit/helpers.py reads each caller line for a goodbye, a hang-up threat, rudeness, a request or
   a question. Its English patterns use \\b, but Python's re does not count Indic vowel signs and viramas as word
   characters, so \\b splits a Tamil or Hindi word into pieces. The cues here use whitespace and punctuation as word
   edges instead, and list both scripts: the native script (Sarvam's transcribe mode, Deepgram, IndicConformer) and
   romanized (Sarvam's codemix and translit modes). English cues still apply: code-mixed callers say "bye" and "ok".
3. The reply-length notes: in seconds of talk, not words (one Tamil word often carries what three English ones do).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

KIT = Path(__file__).parent

# word edges for Indic text: start/end of line, whitespace, ASCII and Indic punctuation (danda, double danda)
_EDGE = r"\s.,!?;:।॥\"'()\[\]{}…\-–—"
_L = rf"(?:^|(?<=[{_EDGE}]))"
_R = rf"(?=$|[{_EDGE}])"


def _cue(*patterns, whole=()):
    """patterns: regex stems, matched from a word's start (any suffix may follow: Tamil and Hindi inflect at the end).
    whole: regexes that must also end at a word's end (short words that would match inside longer ones)."""
    parts = [f"{_L}(?:{p})" for p in patterns] + [f"{_L}(?:{p}){_R}" for p in whole]
    return re.compile("|".join(parts), re.I)


@dataclass(frozen=True)
class Lang:
    code: str  # ISO 639-1 (or 639-3 where there is none): ta
    name: str  # Tamil
    native: str  # தமிழ்
    script: str  # the script its words are written in: "Tamil script"
    sarvam: str = ""  # Sarvam's BCP-47 code when it is not <code>-IN (Odia: od-IN)
    long_words: int = 14  # a caller line at least this many words long counts as news (helpers.size_note)
    cues: dict = field(default_factory=dict)  # kind -> compiled pattern; kinds: bye threat rude request ask news question

    @property
    def bcp47(self):
        return f"{self.code}-IN"


# ---- Hindi: Devanagari and romanized. हूँ/हूं and दूँगा/दूंगा are both spelled both ways, and फ़ comes as one character
# or as फ plus a nukta, so all are listed. A goodbye is the one cue with a cost when it misfires (the agent says goodbye),
# so its phrases need their call-ending context: "रखता हूँ" alone is also "I take care" (ध्यान रखता हूँ), "चलता हूँ" is also
# "I walk", "मिलते हैं" is also "we meet", and टाटा is also the company.
_HOON = r"(?:हूँ|हूं|हू)"
_PH = r"(?:फ़?|फ़)"  # फ or फ़
_NOW = r"(?:अब|चलो|ठीक है|ओके|ok|okay)"
HINDI = {
    "bye": _cue(r"अलविदा", rf"{_NOW},? (?:मैं )?चल(?:ता|ती) {_HOON}", rf"चल(?:ता|ती) {_HOON}\s*[.!।]?\s*$",
                rf"(?:{_PH}ोन|{_NOW}),? (?:मैं )?रख(?:ता|ती) {_HOON}", r"फिर बात कर", r"बाद में बात",
                r"(?:फिर|कल|जल्दी) मिलते", r"शुभ रात्रि", r"alvida", r"(?:ab|chalo|theek hai|thik hai|ok|okay),? (?:main )?"
                r"chal(?:ta|ti) h(?:oo|u)n?", r"chal(?:ta|ti) h(?:oo|u)n?\s*[.!]?\s*$",
                r"(?:phone|ab|chalo|theek hai|thik hai|ok|okay),? (?:main )?rakh(?:ta|ti) h(?:oo|u)n?", r"phir baat kar",
                r"baad m(?:ei|e)n? baat", r"(?:phir|kal|jaldi) milte", r"shubh ratri", whole=(r"बाय",)),
    "threat": _cue(rf"(?:{_PH}ोन|कॉल) काट", r"(?:काट|रख) दू[ँं]?ग[ाी]", r"(?:phone|call) (?:kaat|kat)",
                   r"(?:kaat|kat|rakh) d(?:u|oo)ng[ai]"),
    "rude": _cue(r"चुप (?:कर|हो जा|रह)", r"बकवास", r"बेवकू", r"गधा", r"गधे", r"उल्लू", r"बेकार हो", rf"{_PH}ालतू",
                 r"chup (?:kar|ho ja|reh)", r"bakwas", r"be(?:wa|v)koo?f", r"gadh[ae]", r"ullu", r"bekaar ho", r"faltu"),
    "request": _cue(r"याद दिला", r"बुक कर", r"मैसेज भेज", r"भेज दो", r"कॉल कर(?:ना| देना)", r"मौसम", r"कितने बजे",
                    r"टाइम क्या", r"गाना (?:बजा|लगा)", r"अलार्म लगा", r"yaad dila", r"book kar", r"(?:message|msg) bhej",
                    r"bhej do", r"call kar(?:na| dena)", r"mausam", r"kitne baje", r"time kya", r"gaa?na (?:baja|laga)",
                    r"alarm laga"),
    "ask": _cue(r"क्या कर(?:ूँ|ूं|ू)", r"क्या करना चाहिए", r"क्या लगता", r"क्या सोच", r"बताओ ना?", r"कौन ?सा",
                r"कहा[ँं] जा[ऊउ][ँं]?", r"कैसे कर(?:ूँ|ूं|ू)", r"कोई आइडिया", r"kya kar(?:un|u|oon)\b", r"kya karna chahiye",
                r"kya lagta", r"kya soch", r"batao na", r"kaun ?sa", r"kahan ja+u?n?", r"kaise kar(?:un|u|oon)\b",
                r"koi idea"),
    "news": _cue(r"पता है", r"सुनो", r"आज मैंने", r"अभी अभी", r"एक बात बता(?:ऊँ|ऊं|ऊ)", r"pata hai", r"suno",
                 r"aaj maine", r"abhi abhi", r"ek baat bata(?:un|u|oon)\b", r"guess kya"),
    # a question mark, a wh-word anywhere, or क्या/kya at the start or the end of the line
    "question": re.compile(rf"\?|{_L}(?:कैसे|क्यों|क्यूँ|कब|कहाँ|कहां|कौन|कितन[ाेी]|kaise|kyun|kyon|kab|kahan|kaun|kitn[aei]){_R}"
                           rf"|^\s*(?:क्या|kya){_R}|{_L}(?:क्या|kya)\s*[.!]?\s*$", re.I),
}

# ---- Tamil: Tamil script and romanized ("Tanglish"). Spoken forms (வரேன், பேசலாம்), not written ones (வருகிறேன்).
# வெ is வ plus a vowel sign, so வெ? also takes வ. No டாட்டா: Tata is also the company.
TAMIL = {
    "bye": _cue(r"போ(?:யி|ய்)ட்டு வர(?:்றே|ே)ன்", r"சரி,? வரேன்", r"வெ?ச்சி(?:ட|டு)றேன்", r"வைக்கிறேன்",
                r"அப்புறம(?:்|ா) பேச", r"பிறகு பேச", r"நாளைக்கு பேச", r"கிளம்ப(?:ு|)றேன்", r"குட் நைட்",
                r"po(?:i|yi|y)ttu varr?en", r"s[ae]ri varr?en", r"v[ae]chid(?:u|a)?r?en", r"vaikkiren",
                r"a(?:p|pp)(?:r|ur|ar)(?:o|a)m pesa", r"n(?:aa|a)la(?:i|)kk?u pesa", r"k(?:e|i)lamb(?:u|a)ren",
                whole=(r"பை,? பை",)),  # "bye" written in Tamil script; பை alone is also "bag"
    "threat": _cue(r"வெ?ச்சிடுவேன்", r"கட் பண்ண(?:ிடு|ு)வேன்", r"(?:போன|போனை|கால)\S* கட் பண்ண",
                   r"v[ae]chiduv[ae]n", r"cut pann(?:idu|u)v[ae]n", r"(?:phone|call)\S* cut pann"),
    "rude": _cue(r"வாயை? மூடு", r"முட்டாள்", r"மொக்கை", r"பைத்தியம்", r"vaa?ya?i? m(?:oo|o|u)du", r"mutt?aa?l",
                 r"mokkai", r"paith(?:i|)yam", whole=(r"லூசு", r"loosu")),
    "request": _cue(r"(?:ஞா|நியா)பகப்?ப?டுத்து", r"ஞாபகம் படுத்து", r"புக் பண்ணு", r"மெசேஜ் அனுப்பு", r"அனுப்பு",
                    r"கால் பண்ணு", r"வானிலை", r"மணி என்ன", r"டைம் என்ன", r"பாட்டு போடு", r"அலாரம் வை",
                    r"g?ny?aa?bagam? paduthu", r"book pannu", r"message anuppu", r"anuppu", r"call pannu",
                    r"mani enna", r"time enna", r"paa?ttu podu", r"alarm v[ae]"),
    "ask": _cue(r"என்ன பண்ண(?:லாம்|ணும்)", r"என்ன பண்றது", r"என்ன ந[ிெ]னைக்கிற", r"நீ என்ன சொல்ற", r"எது நல்லது",
                r"எது பெஸ்ட்", r"எங்க போலாம்", r"எப்படி பண்(?:றது|ணணும்)", r"ஐடியா", r"டிப்ஸ்", r"சஜெஸ்ட்",
                r"enna pann(?:alam|anum)", r"enna panr(?:a|)(?:dh|th|d|t)u", r"enna n(?:i|e)n(?:a|ai)kk?ira",
                r"nee enna solra", r"(?:y?ethu|y?edhu) nall?a(?:dh|th)u", r"(?:y?ethu|y?edhu) best", r"enga pol?aa?m",
                r"eppadi pan(?:radhu|rathu|nanum)"),
    "news": _cue(r"தெரியுமா", r"இன்ன(?:ி|ை)க்கு நான்", r"ஒரு விஷயம்", r"ஃபைனலா", r"th?eriyumaa?", r"inn(?:i|ai)kk?u naan",
                 r"oru vishayam", whole=(r"கேளு", r"kelu")),
    "question": re.compile(rf"\?|{_L}(?:என்ன|எப்படி|ஏன்|எப்போ|எப்போது|எப்ப|எங்க|எங்கே|யாரு|யார்|எது|எவ்வளவு|எவ்ளோ|எத்தனை"
                           rf"|enna|eppadi|epdi|yen|eppo|enga|yaaru|yaar|edhu|ethu|evlo|evvalavu|ethana){_R}", re.I),
}

LANGS = {lang.code: lang for lang in (
    Lang("hi", "Hindi", "हिन्दी", "Devanagari", cues=HINDI),
    Lang("ta", "Tamil", "தமிழ்", "Tamil script", long_words=10, cues=TAMIL),
    Lang("te", "Telugu", "తెలుగు", "Telugu script", long_words=10),
    Lang("kn", "Kannada", "ಕನ್ನಡ", "Kannada script", long_words=10),
    Lang("ml", "Malayalam", "മലയാളം", "Malayalam script", long_words=9),
    Lang("bn", "Bengali", "বাংলা", "Bengali script"),
    Lang("mr", "Marathi", "मराठी", "Devanagari", long_words=12),
    Lang("gu", "Gujarati", "ગુજરાતી", "Gujarati script"),
    Lang("pa", "Punjabi", "ਪੰਜਾਬੀ", "Gurmukhi"),
    Lang("or", "Odia", "ଓଡ଼ିଆ", "Odia script", sarvam="od-IN"),
)}
ENGLISH = ("en", "English", "English")  # code, name, native name: the upstream call


def parse(value):
    """'ta-IN', 'ta', 'TA_in', 'od-IN' -> (Lang, bcp47); English ('', 'en', 'en-IN', ...) -> (None, bcp47 or '').
    Unknown -> ValueError naming what is supported."""
    v = (value or "").strip().replace("_", "-")
    base, _, region = v.partition("-")
    base = {"od": "or"}.get(base.lower(), base.lower())
    if base in ("", "en"):
        return None, f"en-{region.upper()}" if region else ""
    if base not in LANGS:
        raise ValueError(f"language {value!r}: use en or one of {', '.join(sorted(l.bcp47 for l in LANGS.values()))}")
    return LANGS[base], LANGS[base].bcp47


def describe(value):
    """-> {"code", "name", "native"} for the page's language picker"""
    lang, bcp = parse(value)
    if lang is None:
        return {"code": bcp or "en", "name": ENGLISH[1], "native": ENGLISH[2]}
    return {"code": lang.bcp47, "name": lang.name, "native": lang.native}


def language_line(lang, mixed_script="latin"):
    """The prompt line every call in this language needs. mixed_script: how English words are written: latin (English
    letters) or native (the language's script, spelled as they sound); which one a voice reads better varies by voice."""
    english = ("in English letters" if mixed_script == "latin"
               else f"in {lang.script}, spelled the way they sound")
    return (f"This call is in {lang.name}: every line you say is in {lang.name}, the way people really talk on the phone: "
            f"everyday spoken {lang.name}, not written, formal or news {lang.name}, with the English words its speakers "
            f"really use and no more. Write {lang.name} words in {lang.script} and those English words {english}. English "
            f"words in what the caller says are ordinary {lang.name} speech, not a switch: stay in {lang.name}. Only when "
            f"the caller speaks whole sentences in English or another language, answer in theirs.")


def speech_section(lang):
    """kit/speech.<code>.md, or the generic kit/speech.indic.md with the language's name filled in"""
    own = KIT / f"speech.{lang.code}.md"
    if own.exists():
        return own.read_text()
    return (KIT / "speech.indic.md").read_text().replace("{name}", lang.name)


def cue(lang, kind, text):
    """Does this caller line carry the cue (bye, threat, rude, request, ask, news, question) in this language?"""
    pattern = lang.cues.get(kind) if lang else None
    return bool(pattern and pattern.search(text or ""))


# The reply-length notes for a call in an Indian language: seconds of talk, which mean the same in every language.
# English calls keep helpers.BANDS, the word counts the fine-tune was trained with.
SPOKEN_BANDS = {
    'bare': "This turn: just react, one or two words. No question.",
    'short': "This turn: one short spoken sentence, about two or three seconds of talk. No question unless you need one.",
    'mid': ("This turn: two or three short spoken sentences, about five to eight seconds of talk, joined the way people "
            "join them when they talk."),
    'long': ("This turn: they asked for it, so give it: about twelve to fifteen seconds of talk, a little run of thought, "
             "the way people talk when they get going. One point, no list."),
}


# ---- the laugh: the model writes [laughter] (kit/speech*.md, and the fine-tune learned it). Each voice reads a different
# tag, or none and would say the tag out loud. LAUGH_TAG blank: by provider (helpers.laugh_tag).
LAUGHS = re.compile(r"\[(?:laughter|laughs?|laughing|chuckles?)\]", re.I)


class LaughTags:
    """Rewrites laugh tags in a stream of text chunks, even when a tag is split across chunks. tag "" removes them."""

    def __init__(self, tag):
        self.tag, self.held = tag, ""

    def push(self, chunk):
        text = self.held + chunk
        self.held = ""
        cut = text.rfind("[")
        if cut != -1 and "]" not in text[cut:] and len(text) - cut <= 12:  # an open tag at the end: wait for the rest
            text, self.held = text[:cut], text[cut:]
        return self._swap(text)

    def flush(self):
        text, self.held = self.held, ""
        return self._swap(text)

    def _swap(self, text):
        out = LAUGHS.sub(self.tag, text)
        return re.sub(r"[ \t]{2,}", " ", out) if not self.tag else out
