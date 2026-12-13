# Indian-language calls: how this fork works, and how to get open-cascade quality in Tamil and Hindi

This fork of [egotv/open-cascade](https://github.com/egotv/open-cascade) adds calls in Hindi, Tamil, Telugu, Kannada,
Malayalam, Bengali, Marathi, Gujarati, Punjabi and Odia. English calls behave as upstream: the prompt and every
per-turn note were checked against upstream's code over 2,042 cases, and all 86 upstream tests still pass. One deliberate
change: a voice with no laugh tag (OpenAI, ElevenLabs before v3) no longer reads "[laughter]" aloud.

## 1. What open-cascade actually is

**It is one agent running a cascade: not two agents, and not a speech-to-speech model.** Each call gets one LiveKit
agent (`agent.py`). Inside it, five separate models run one after another:

```
caller's mic ──WebRTC──> LiveKit room ──> Silero VAD ──> end-of-turn model ──> speech to text
                                                                                     │
caller's speaker <──WebRTC── LiveKit room <── text to speech <── LLM (persona + per-turn notes)
```

It is "live": audio streams both ways, the caller can interrupt (barge-in by VAD), and the voice starts speaking from
the first sentence. But it is **turn-based (half-duplex)**: it waits for the caller to finish before it answers.
OpenAI's GPT-Live-1, which it was compared with, is a single full-duplex model that listens and speaks at the same time
and hands reasoning to a separate text model.

| part | local default | the blind-test build |
|---|---|---|
| room (WebRTC) | `livekit-server --dev` | same |
| voice activity | Silero VAD | same |
| end of turn | LiveKit turn-detector `v1-mini` (an audio model, local) | same |
| speech to text | NVIDIA Parakeet TDT 0.6B v3, int8 ONNX, on the CPU, not streaming | Deepgram `nova-3` |
| the replies | `ego-ai/Gemma-4-31B-Persona-Voice`: Gemma 4 31B fine-tuned for short spoken replies, thinking off, temperature 0.9 | same, hosted |
| voice | Breeze TTS 2 (non-commercial licence) or Qwen3-TTS presets | Cartesia `sonic-3.6`, voice "Cathy" |

**Where the "human" comes from.** Not from one model. Three things together:
1. **The fine-tune.** In their tests an AI judge preferred it to base Gemma 4 31B 68% of the time, and to GPT-Live 72%.
2. **The prompt kit** (`kit/`). Before each reply, a hidden note sets its length (a random draw of four bands, from a
   one-to-three-word reaction to thirty or forty words). There are also notes for hello, goodbye and silences, plus a style guide
   (`kit/speech.md`) that asks for disfluencies ("it's, uh, a lot", "I- I didn't") and real laughs via the `[laughter]` tag.
3. **The voice.** The blind test used Cartesia, and callers' top reasons were the voice, the flow and the laugh.

**Latency (their measurements: from the end of the caller's audio to the start of the reply's audio, median):**

| setup | reply gap |
|---|---|
| A100 80 GB, fully local | 1.83 s (max 2.96 s) |
| Mac Studio M5 Ultra, fully local | 2.02 s (max 4.68 s) |
| A40 48 GB | 2.17 s |
| Mac 4-bit, 7-turn scripted call | 1.48 s |
| GPT-Live (same method, 418 replies) | 1.79 s |

So it is about as fast as GPT-Live, not faster. On the fully local Mac, roughly 0.65 s goes to getting the transcript
after the caller stops: a 0.55 s silence wait, then non-streaming Parakeet. The model's first sentence takes most of the
rest, and the voice's first audio adds only 0.1 to 0.2 s.

## 2. Can we get the same quality in Indian languages?

**The pipeline: yes, today.** Every part of it now has a strong Indian-language option. Gemma 4 31B, the base of their
fine-tune, is one of the strongest open models on Indic benchmarks:
- [VakyArth](https://arxiv.org/pdf/2609.01788) found it more reliable than Sarvam-105B.
- On Sarvam's own voice-agent benchmark (Samvaad Bench), it scored 68.0, against 68.7 for Sarvam's voice-tuned 105B.

**The "sounds like a person" part: partly, and that is where the work is.** What does not carry over by itself:

| gap | why | what this fork does | what is still needed |
|---|---|---|---|
| The fine-tune's manner is English | It learned English fillers ("like", "you know") and English rhythm | A Tamil/Hindi speech section (`kit/speech.ta.md`, `speech.hi.md`): spoken forms, not written (இருக்கு, not இருக்கிறது), Tanglish/Hinglish, native fillers, gender in Hindi verbs; plus a language line | An Indian-language persona fine-tune (section 6). This is the moat. |
| The per-turn notes read English only | Upstream's cues are English words; and Python's `\b` splits Indic words at vowel signs, so Indic cues cannot use it | Cue lists for Hindi and Tamil, in native script and romanized, with goodbye look-alikes guarded ("ध्यान रखता हूँ" is not a goodbye; neither is Tata); length notes in seconds of talk | Cue lists for the other eight languages, from native speakers (30 minutes each) |
| The laugh | Only some voices read `[laughter]`; the rest say it aloud | Converted per voice: Cartesia `[laughter]`, ElevenLabs v3 `[laughs]`, stripped for Sarvam and OpenAI | Test whether laughs sound natural in Tamil |
| The end-of-turn model | Calibrated for 14 languages, Hindi among them. Tamil runs on the English threshold. | `EOT_THRESHOLDS`, `TURN_DETECTION`, `ENDPOINT_MIN_S` in `.env` | Tune on 30+ real Tamil calls |
| The speech-to-text | Parakeet does not know Indian languages | Sarvam Saaras v4 (streaming, code-mixed), or IndicConformer locally | Check accuracy on 8 kHz phone audio if you go to telephony |

## 3. Three ways to run it

| | A. Hosted Indic speech (start here) | B. Sovereign, all local | C. Native speech-to-speech (benchmark only) |
|---|---|---|---|
| speech to text | Sarvam Saaras v4 | IndicConformer 600M (`serve/indic_stt.sh`) | built in |
| replies | Gemma persona model on your RTX 4090 (GGUF Q4_K_M), or `sarvam-105b-conversations` | Gemma 4 31B (or 26B A4B MoE for speed) | built in |
| voice | Cartesia sonic-3.6 (it laughs) or Sarvam Bulbul v4 Flash | Maya 2 Native (`serve/maya_tts.sh`) | built in |
| hardware | the 4090 (or none, with Sarvam's model) | about 30 GB of GPU: a 48 GB card, or two GPUs | none |
| licences | Apache model; hosted terms for speech | MIT and Apache-2.0 throughout (Maya's Mimi codec CC-BY-4.0) | provider terms |
| use it for | the first Tamil/Hindi demo, this week | your own data never leaves your servers | the bar to beat: Gemini Live, GPT-Live-1, Gnani Inya VoiceOS (research preview) |

A fully local stack does not fit on one 24 GB card: the 31B Q4 model alone takes about 20.6 GiB at a 16k context, and
Maya 2 Native needs 7.7 GB more. Rent a 48 GB card on Vast.ai for B, or put the model on the 4090 and the voice on another GPU.

### A. Hosted Indic speech, model on your RTX 4090

```sh
# the model, in WSL on the 4090 (README, llama.cpp)
llama-server --hf-repo ego-ai/Gemma-4-31B-Persona-Voice-GGUF --hf-file Gemma-4-31B-Persona-Voice-Q4_K_M.gguf \
  --jinja --reasoning off -ngl 999 -fa on -c 16384 --alias call --host 127.0.0.1 --port 8090
```

```ini
LANGUAGE=ta-IN
CALL_LANGUAGES=hi-IN,en-IN
MODEL_BASE_URL=http://127.0.0.1:8090/v1
MODEL_NAME=call
STT_PROVIDER=sarvam
STT_MODE=codemix               # English words come back in English letters, like the model writes them
SARVAM_API_KEY=...
TTS_PROVIDER=cartesia          # the voice that won the blind test, in Tamil; or sarvam
TTS_MODEL=sonic-3.6
TTS_VOICES={"ta-IN": "<Tamil voice id>", "hi-IN": "<Hindi voice id>"}
CARTESIA_API_KEY=...
```

Then `./up.sh` and open http://127.0.0.1:8080. A language picker appears on the page when `CALL_LANGUAGES` offers more
than one. To use Sarvam's own model instead of the 4090, set `MODEL_PROVIDER=sarvam`, `MODEL_TEMPERATURE=0.6` and leave
`MODEL_BASE_URL` blank. Sarvam reports a median first token of about 125 ms for that model.

Voices: with `TTS_PROVIDER=sarvam` and no `TTS_VOICE`, the fork picks a Bulbul v4 Flash voice made for the call language,
preferring conversation styles. That gives a conversational Hindi persona, but v4 Flash's Tamil personas are narration
and ad styles (and it has no Malayalam or Odia voices yet). For a conversational Tamil voice, try Cartesia's Tamil voices,
or `TTS_MODEL=bulbul:v3` with a v3 speaker. Listen first: Sarvam's playground, Cartesia's voice library.

### B. Everything local

```sh
sh serve/indic_stt.sh --language ta        # IndicConformer on :8303 (accept its terms on Hugging Face, then huggingface-cli login)
sh serve/maya_tts.sh                       # Maya 2 Native on :8302 (NVIDIA, CUDA 12.8 drivers)
```

```ini
LANGUAGE=ta-IN
STT_PROVIDER=openai-compatible
STT_BASE_URL=http://127.0.0.1:8303/v1
STT_MODEL=indicconformer
TTS_PROVIDER=openai-compatible
TTS_BASE_URL=http://127.0.0.1:8302
TTS_VOICE=Kayal                            # Maya's Tamil + English voice; Ahana, Vaidehi, Nakul... speak 11 languages
LAUGH_TAG=[laughs]                         # best effort in Maya 2 Native
```

Maya 2 Native (Apache-2.0, Oct 2026) streams 24 kHz audio in 11 Indian languages and English. It ranked second on
VoiceArena's Hindi real-time leaderboard, behind Cartesia sonic-3.6. Both servers ran on an A40 with the model on 12
and 13 December 2026 (section 4). Without a Hugging Face login, `sh serve/indic_stt.sh --backend whisper` serves
Whisper large-v3 turbo instead (MIT, not gated): it works, but it is slower and hears Tamil worse (section 4).
`--decoder ctc` decodes in one pass instead of RNNT's step-by-step search; on our calls both were as fast and as
accurate.

## 4. Latency in Indian languages, and how to tune it

Measured on 12 and 13 December 2026 with `lab/` (the scripted caller), everything local on one A40 48 GB: the model
`Gemma-4-31B-Persona-Voice-W4A16` on vLLM, Maya 2 Native for every voice, IndicConformer (or Whisper large-v3 turbo,
as marked) for Tamil and Hindi, Parakeet for English. Each row: 2 calls of 10 lines, so 20 replies; the gap runs from the caller's last sound to the
agent's first, as the caller hears it. The caller's voice is Maya's too (male, Nakul), so real callers will be harder on
the recognizer. Two lines per call stop for 0.7 s mid-sentence; "cut in" counts how often the agent answered there.

| call | settings | median gap | p90 | cut into a pause | where the time goes (medians) |
|---|---|---|---|---|---|
| English | defaults | 1.93 s | 2.83 s | 0/4 | turn end 0.96 s, first sentence 0.50 s, first audio 0.06 s |
| English | tuned | 1.67 s | 2.86 s | 0/4 | turn end 0.62 s |
| English | fast | 1.60 s | 2.84 s | 0/4 | turn end 0.63 s |
| Tamil, IndicConformer | defaults | 1.72 s | 2.03 s | 0/4 | turn end 0.85 s, first sentence 0.48 s, first audio 0.06 s |
| Tamil, IndicConformer | fast | 1.41 s | 1.74 s | 2/4 | turn end 0.58 s |
| Tamil, IndicConformer CTC | fast | 1.48 s | 1.88 s | 0/4 | turn end 0.56 s |
| Tamil, Whisper | fast | 2.05 s | 2.57 s | 1/4 | turn end 1.05 s (same machine and calls as the rows above) |
| Hindi, IndicConformer | defaults | 1.77 s | 2.11 s | 0/4 | turn end 0.88 s, first sentence 0.62 s, first audio 0.06 s |
| Hindi, IndicConformer CTC | defaults | 1.51 s | 1.87 s | 0/4 | turn end 0.82 s |
| Hindi, IndicConformer | tuned | 1.35 s | 1.64 s | 0/4 | turn end 0.63 s; 1 of 20 replies over 7 s |
| Hindi, IndicConformer CTC | tuned | 1.60 s | 2.21 s | 0/4 | turn end 0.64 s |
| Hindi, Whisper | defaults | 2.69 s | 3.03 s | 0/4 | turn end 1.49 s; 2 of 20 replies over 7 s (same machine and calls) |
| English, Qwen3-TTS preset (`aiden`) | defaults | 6.95 s | 10.9 s | 1/4 | first audio 5.08 s; 5 of 20 replies over 7 s |

The IndicConformer rows and the two Whisper rows beside them ran on one machine with the same caller audio (run
20261213-1036 on the `lab-results` branch). The English rows ran on 12 December on another A40, where Whisper gave
Tamil 2.47 s (defaults) and Hindi 2.44 s (defaults) and 1.75 s (tuned, 1 of 4 pauses cut into).

tuned: `VAD_MIN_SILENCE_S=0.3 ENDPOINT_MIN_S=0.3 SENTENCE_MIN_CHARS=6`. fast: `VAD_MIN_SILENCE_S=0.25
ENDPOINT_MIN_S=0.2 SENTENCE_MIN_CHARS=6 PREEMPTIVE_TTS=1`. Upstream measures 2.17 s on an A40 with its own voice.

What the numbers say:
- **The model is not the slow part.** First token 0.11 to 0.14 s, first sentence 0.3 to 0.6 s, in every language.
- **The voice must stream.** Maya's first audio comes in 0.06 s. The Qwen3-TTS presets on NVIDIA (`TTS_VOICE=aiden`
  with the local speech server) make a whole sentence before any sound: 4 to 5 s, and replies that never come in time.
  Use Maya (`serve/maya_tts.sh`) for English too (`TTS_PROVIDER=openai-compatible`, `TTS_BASE_URL=http://127.0.0.1:8302`,
  `TTS_VOICE=Nivedita`, as measured), or upstream's Breeze voice if its non-commercial terms suit you.
- **In Tamil and Hindi, use IndicConformer.** It ends a turn 0.5 to 0.7 s sooner than Whisper turbo and brings both
  languages to English's pace: 1.4 to 1.8 s. Whisper is the fallback with no Hugging Face login.
- **RNNT or CTC: either.** CTC's one-pass decoding saved 20 to 60 ms per turn; the gaps differed by less than the
  call-to-call spread. The server's default stays RNNT.
- **Watch the mid-sentence pauses.** With Whisper, Hindi answered into them at the tuned and fast settings; with
  IndicConformer, Hindi tuned never did, and Tamil fast did 2 times in 4 with RNNT and none with CTC. Two calls per row
  is a small sample: test with your own callers before you push it.
- **Recommended:** English `fast`; Tamil and Hindi on IndicConformer, Tamil `fast` and Hindi `tuned`.
- **VAD_MIN_SILENCE_S has a floor of 0.25 s** with LiveKit's turn detector: below it LiveKit refuses every call (no
  reply at all), so the agent now refuses to start with it.

Every call logs its own numbers to `logs/agent.log`:

```
user turn: end_of_turn_delay 0.62s, transcription_delay 0.31s
assistant turn: llm_node_ttft 0.41s, llm_node_ttfs 0.58s, tts_node_ttfb 0.19s, e2e_latency 1.37s
call call-1a2b3c4d: reply gap median 1.41 s, p90 1.92 s, max 2.80 s over 23 replies
```

Quality, from the same calls (`lab/quality.py`): before a fix to the prompt, one Hindi call went mostly English (12
of 28 lines in Hindi); the language line now comes last and says English words from the caller are not a switch, and
the greeting is asked for in the call's language: 25 of 25 lines in Hindi at the defaults. Tamil stayed in Tamil
throughout. On the same Tamil calls IndicConformer made half Whisper turbo's errors (character error rate 0.19 to 0.21
against 0.43, counting the English words both write in Tamil script as errors); in Hindi the two were level (0.19
against 0.16). Whisper once looped "ஹா ஹா ..." to its token limit on a laugh: the server now cuts such runs.

The levers, in the order they usually pay off. Change one at a time and compare over 30 or more calls:
1. **The end-of-turn wait.** Sarvam's own default is 1,000 ms of silence before a segment closes, and it stacks with
   LiveKit's 0.5 s minimum. This fork sets Sarvam's to 400 ms. After that: `ENDPOINT_MIN_S=0.3`, and for Tamil,
   `EOT_THRESHOLDS={"ta": 0.2}` (lower answers sooner but cuts in more).
2. **The model's first sentence.** The 26B A4B MoE (3.8B of its parameters active per token) makes tokens much faster
   than the 31B dense model. `sarvam-105b-conversations` hosted is another option.
3. **Distance.** Sarvam runs in India, and Cartesia offers India hosting. From Chennai that saves round trips over US endpoints.
4. **The voice's first audio.** Sarvam Bulbul v4 Flash: under 250 ms; Cartesia: under 100 ms (vendor figures).

Sarvam's guide for LiveKit agents treats a p50 under 0.9 s and a p95 under 1.8 s as good. That is the target.

## 5. Settings this fork adds

| setting | what |
|---|---|
| `LANGUAGE`, `CALL_LANGUAGES` | the call language (BCP-47), and more the page can pick per call |
| `MIXED_SCRIPT` | `latin` (English words in English letters) or `native` (in the language's script). A/B it: voices differ |
| `MODEL_PROVIDER=sarvam` | Sarvam's API for the replies (`sarvam-105b-conversations`) |
| `STT_PROVIDER=sarvam`, `STT_MODE`, `STT_LANGUAGE` | Saaras v4 streaming; transcribe / codemix / translit / verbatim |
| `TTS_PROVIDER=sarvam`, `TTS_VOICES`, `TTS_EXTRA_BODY` | Bulbul v4 Flash; a voice per language; extra JSON for your own server |
| `LAUGH_TAG` | what `[laughter]` becomes (blank: per voice) |
| `TURN_DETECTION`, `EOT_THRESHOLDS`, `ENDPOINT_MIN_S`, `ENDPOINT_MAX_S` | turn-taking |
| `SPEECH_SECTION` | blank now means on for Indian languages, off for English (as upstream) |

Cartesia and ElevenLabs get the call language automatically. Deepgram, OpenAI and your own servers get it too.

## 6. The fine-tune: the real gap

Ego's edge over base Gemma came from fine-tuning on spoken conversation, not from the pipeline. The same move in Tamil
and Hindi is what turns "a good Indian voice agent" into "sounds like a person":

1. **Data.** Start with 3,000 to 5,000 short phone dialogues per language, across many personas and moods:
   - transcripts of natural conversational speech, such as AI4Bharat's IndicVoices (check each dataset's licence);
   - role-played calls recorded with consent, transcribed with Saaras v4 in `verbatim` mode, which keeps the fillers;
   - synthetic dialogues from a strong model, each edited by a native speaker. Unedited synthetic Tamil drifts formal.
2. **Format.** Train with exactly what the agent sends at run time: persona + `speech.<lang>.md` + language line +
   `SPOKEN`, the per-turn length note after each caller line, and the human's real next turn as the target.
3. **Recipe.** LoRA (r 64) on `google/gemma-4-31B-it` with thinking off; or on the 26B A4B for latency. One to three
   epochs on a rented 80 GB GPU. Serve the adapter as upstream already supports:
   `ADAPTER=<folder> sh serve/vllm.sh google/gemma-4-31B-it`.
4. **Judge.** Same test as Ego's: show a judge model real call lines and two candidate replies, and ask which could pass
   as the real next turn. Judge in Tamil, and spot-check the judge against native speakers.

## 7. Proving it: a blind test like theirs

Use 30 or more paid native-speaker callers per language. Each makes two blind calls of up to 5 minutes in random order,
with the same persona: ours against Gemini Live (it speaks Tamil and Hindi) or GPT-Live-1. Callers score 1 to 5 for
"sounds like a real person", "voice" and "replies", then pick one overall. Log the reply gaps, false interruptions and
the transcripts. Ego's English result was 17 to 9 with 5 ties: that is the number to beat.

## 8. Known limits

- Measured: the local stacks only (section 4), with a synthetic caller. Not yet run: the hosted stacks (Sarvam,
  Cartesia, Deepgram, ElevenLabs: no keys), real callers, more than one call per GPU. Unit tests: 140.
- Cue lists exist for Hindi and Tamil only. The other languages use English cues and question marks.
- The default local voice, Breeze TTS 2, is non-commercial and English-only. For anything you sell, use Maya 2 Native,
  Sarvam, Cartesia or ElevenLabs.
- Call audio sent to a hosted provider is personal data under the DPDP Act. Prefer India-hosted processing, and tell
  callers the voice is an AI.
