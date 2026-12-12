#!/bin/sh
# Local speech to text in Indian languages (serve/indic_stt.py) on http://127.0.0.1:8303 (fork addition). In .env:
#   STT_PROVIDER=openai-compatible  STT_BASE_URL=http://127.0.0.1:8303/v1  STT_MODEL=indicconformer
#   sh serve/indic_stt.sh [--language ta] [--decoder rnnt|ctc] [--port 8303]
# AI4Bharat IndicConformer 600M multilingual (MIT), downloaded on first start into the Hugging Face cache. Its repo is
# gated: accept the terms at https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual and run
# `huggingface-cli login` first. uv makes the Python environment on first run. With NVIDIA (nvidia-smi), ONNX Runtime's
# GPU build; otherwise the CPU one.
set -eu
# torch 2.9.1 as serve/speech.sh pins it (CUDA 12.8 wheels: drivers from the 12.x line on), so the two share uv's cache.
if command -v nvidia-smi >/dev/null 2>&1; then ort=onnxruntime-gpu==1.22.0; else ort=onnxruntime==1.22.0; fi
exec uv run --no-project --python 3.12 --with aiohttp --with numpy --with "transformers>=4.46,<5" --with torch==2.9.1 \
  --with torchaudio==2.9.1 --with onnx --with "$ort" --with huggingface-hub \
  python "$(dirname "$0")/indic_stt.py" "$@"
