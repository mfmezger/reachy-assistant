#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_VERSION="${PYTHON_VERSION:-3.13}"
TTS_VENV_DIR="${TTS_VENV_DIR:-.venv-tts}"
TTS_PYTHON_BIN="${TTS_PYTHON_BIN:-$TTS_VENV_DIR/bin/python}"
UV_CACHE_DIR="${UV_CACHE_DIR:-.uv-cache}"

echo "Creating TTS virtual environment at $TTS_VENV_DIR"
uv venv "$TTS_VENV_DIR" --python "$PYTHON_VERSION"

echo "Installing qwen-tts runtime into $TTS_VENV_DIR"
UV_CACHE_DIR="$UV_CACHE_DIR" uv pip install \
  --python "$TTS_PYTHON_BIN" \
  qwen-tts \
  soundfile

echo
echo "TTS environment ready."
echo "Set this in your .env if needed:"
echo "TTS_PYTHON_BIN=$TTS_PYTHON_BIN"
