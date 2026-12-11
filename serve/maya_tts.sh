#!/bin/sh
# Local voice in Indian languages (fork addition): Maya Research's Maya 2 Native, with its own OpenAI-style server
# (POST /v1/audio/speech, GET /health), on http://127.0.0.1:8302. In .env:
#   TTS_PROVIDER=openai-compatible  TTS_BASE_URL=http://127.0.0.1:8302  TTS_VOICE=Kayal  LAUGH_TAG=[laughs]
#   sh serve/maya_tts.sh                       PORT=8302 SEATS=1 HOST=127.0.0.1 are the defaults
# Apache-2.0 (weights and code; Kyutai's Mimi codec inside is CC-BY-4.0). Assamese, Bengali, English, Gujarati, Hindi,
# Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu; 20 built-in voices (Tamil: Kayal, Ahana, Vaidehi, Malini,
# Charvi, Jahnavi, Anirban, Nakul, Vasant, Siddhant, Satvik). Linux with an NVIDIA GPU and CUDA 12.8 drivers: one seat
# (one call speaking at a time) takes about 7.7 GB, 9.2 GB while loading. The weights download on first start.
# The agent sends {"input", "voice", "language", "response_format": "pcm"}: 24 kHz 16-bit mono, streamed as made.
# No watermark: say on the call that the voice is synthetic, and clone only voices you have permission to use.
# The package comes from Maya Research's GitHub repo, unpinned: pin a commit (@<sha>) once one works for you.
set -eu
exec uv run --no-project --python 3.12 --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --with "maya3[server] @ git+https://github.com/MayaResearch/maya2-native" \
  python -m maya3.server --ckpt maya-research/maya2-native --host "${HOST:-127.0.0.1}" --port "${PORT:-8302}" \
  --max-seats "${SEATS:-1}"
