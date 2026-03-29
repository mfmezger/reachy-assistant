# Reachyyy

Local speech loop for Reachy Mini:

- capture microphone audio from Reachy over the SDK media channel
- endpoint speech locally on a Linux machine
- transcribe with `CohereLabs/cohere-transcribe-03-2026`
- generate replies with `Qwen/Qwen3.5-4B`
- synthesize speech with `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- play the reply back through Reachy

## Target runtime

This project is meant to run on a Linux or Windows machine with an NVIDIA GPU.
Reachy itself stays on the network as the robot/audio endpoint.

## Why this shape

Reachy provides the microphones and speaker.
The Linux box provides the GPU for STT, LLM, and TTS.
That keeps heavy inference off the robot.

## Reachy microphone path

The intended capture path is Reachy's own microphone array via the Reachy Mini SDK media API.
For Wireless units, the remote media backend is `webrtc`.

The code targets the newer SDK interface with explicit `host` and `port` support.

## Setup on Linux or Windows

1. Install Python and `uv`.
2. Create the environment:

```bash
uv sync --group gpu
```

3. Install the correct NVIDIA PyTorch build if the default wheel selection is wrong for your CUDA stack.
4. Create `.env`:

```bash
REACHY_HOST=192.168.178.95
REACHY_PORT=8000
REACHY_MEDIA_BACKEND=webrtc
STT_MODEL_ID=CohereLabs/cohere-transcribe-03-2026
LLM_MODEL_ID=Qwen/Qwen3.5-4B
TTS_MODEL_ID=Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
TTS_LANGUAGE=English
TTS_SPEAKER=Aiden
MODEL_DEVICE=cuda:0
MODEL_DTYPE=bfloat16
```

5. Create a separate TTS environment because `qwen-tts` conflicts with the newer `reachy-mini` dependency line in the main app environment:

```bash
uv venv .venv-tts --python 3.13
UV_CACHE_DIR=.uv-cache uv pip install --python .venv-tts/bin/python qwen-tts soundfile
```

6. Run:

```bash
uv run reachyyy
```

To pre-download the configured model repositories into the local Hugging Face cache:

```bash
uv run reachyyy-download-models
```

If you want to skip the TTS model download:

```bash
uv run reachyyy-download-models --skip-tts
```

## Windows note

The Python code in this repo is OS-portable.
The real support boundary on Windows is your CUDA/PyTorch runtime stack.
If the default `uv sync --group gpu` selection is not correct for your driver/CUDA version, install the matching PyTorch wheel set manually inside the environment and then re-run `uv sync`.

## Current scope

This is a first-pass non-streaming pipeline:

- simple RMS-based endpoint detection
- one utterance in, one reply out
- no barge-in handling yet
- no gesture layer yet

## Notes

- The local development machine for this repo is macOS, so the Linux/Windows NVIDIA runtime was scaffolded but not executed here.
- TTS runs in a separate Python environment via `TTS_PYTHON_BIN` so the main app can keep the newer `reachy-mini` SDK line.
