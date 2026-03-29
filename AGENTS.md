# AGENTS.md

## Purpose

This repository hosts a local voice interaction pipeline for Reachy Mini.

Target behavior:

- capture microphone audio from Reachy Mini itself
- detect when a person starts and stops speaking
- transcribe the utterance with `CohereLabs/cohere-transcribe-03-2026`
- generate a reply with `Qwen/Qwen3.5-4B`
- synthesize speech with `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- play the generated audio back through Reachy Mini

This repo is intended to run on a separate machine with an NVIDIA GPU.
Reachy stays on the network as the robot and audio endpoint.

## Runtime assumptions

- Main target OS: Linux `x86_64` with NVIDIA GPU
- Secondary target OS: Windows `AMD64` with NVIDIA GPU
- Development host may be macOS, but macOS is not the intended inference runtime
- Reachy Mini is reachable over the network
- Reachy microphone and speaker are accessed through the Reachy Mini SDK media layer

## High-level architecture

Core modules live in [`src/reachyyy`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy):

- [`config.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/config.py): environment-driven settings
- [`vad.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/vad.py): local endpoint detection
- [`stt.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/stt.py): Cohere local transcription wrapper
- [`llm.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/llm.py): Qwen response generation
- [`tts.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/tts.py): Qwen speech synthesis
- [`reachy.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/reachy.py): Reachy microphone/speaker transport
- [`app.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/app.py): orchestration loop
- [`__main__.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/__main__.py): CLI entrypoint

## Ground rules for agents

1. Keep the control model simple.
One process should own the conversation loop and robot media I/O.
Do not introduce multiple competing controllers for Reachy.

2. Keep heavy inference off the robot.
Reachy is the audio and robot endpoint, not the main inference box.
Do not redesign this repo around running STT, LLM, or TTS directly on the robot unless explicitly requested.

3. Prefer direct, testable changes.
This codebase is early-stage.
Avoid speculative abstractions, framework churn, and premature plugin systems.

4. Preserve turn-based behavior unless asked to add streaming.
The current pipeline is:
audio capture -> VAD -> STT -> LLM -> TTS -> playback.
Do not silently convert it into a streaming architecture.

5. Keep Reachy I/O separate from model logic.
Robot/media transport belongs in [`reachy.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/reachy.py).
Model code belongs in the dedicated `stt`, `llm`, and `tts` modules.

6. Use environment-based configuration.
Runtime parameters should come from `.env` or environment variables through [`config.py`](/Users/mfm/Projects/reachy/reachyyy/src/reachyyy/config.py).
Do not hardcode machine-specific paths, credentials, CUDA assumptions, or IPs beyond safe defaults.

7. Be conservative about dependency changes.
GPU runtimes are fragile.
If changing `torch`, `transformers`, `qwen-tts`, CUDA assumptions, or OS-specific packaging, explain the reason clearly in the final response.

8. Do not regress Reachy microphone usage.
The intended microphone source is Reachy Mini itself, via the SDK media API.
Do not replace this with a local USB microphone path unless explicitly requested.

9. Treat Windows support as best-effort portability.
The Python code should stay portable.
But do not claim Windows CUDA runtime support is verified unless it was actually tested.

10. Keep failure modes explicit.
If Reachy is unreachable, the daemon is down, media is unavailable, or model initialization fails, prefer direct errors over silent fallback behavior.

## Coding guidance

- Prefer small modules and short functions.
- Match the existing straightforward style.
- Avoid global mutable state unless there is a clear reason.
- Add comments only when the code would otherwise be hard to parse.
- Use ASCII by default.
- Do not add new framework layers just to look clean.

## Model-specific guidance

### STT

- Primary STT target: `CohereLabs/cohere-transcribe-03-2026`
- Assume local inference through `transformers` unless the user requests another serving stack
- Preserve sample rate handling carefully
- Do not silently resample in multiple places

### LLM

- Primary LLM target: `Qwen/Qwen3.5-4B`
- Keep prompts concise and task-driven
- Default behavior should favor short spoken replies unless the user asks otherwise

### TTS

- Primary TTS target: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- Default to built-in voices, not voice cloning
- Keep speaker, language, and style configurable from environment

## Reachy-specific guidance

- If the SDK supports direct `host` and `port`, prefer that over fragile discovery
- Do not assume Zenoh auto-discovery works reliably across machines
- If the SDK path is unreliable but the robot HTTP API is reachable, say so explicitly and consider a direct API path if appropriate
- Only one app/process should actively control the robot at a time

## Verification expectations

When changing code, verify at the highest level possible in the current environment:

- minimum: syntax check
- preferred: import or CLI smoke check
- if hardware/network is available: live Reachy connectivity check
- if GPU environment is available: one end-to-end local model smoke test

If verification could not be performed, state that plainly.

## Typical commands

Create or update the environment:

```bash
uv sync --group gpu
```

Print runtime config:

```bash
uv run reachyyy --print-config
```

Run the app:

```bash
uv run reachyyy
```

## Known limitations

- The current VAD is a simple RMS threshold implementation
- The current pipeline is non-streaming
- Gesture and motion behaviors are not implemented yet
- Windows support is scaffolded, not verified in this repo
- Actual GPU compatibility depends on the installed CUDA/PyTorch stack

## Preferred next steps

If expanding this repo, the best next improvements are:

1. replace simple RMS VAD with a stronger local VAD
2. add structured logging
3. add interruption and barge-in handling
4. add reply playback state and optional gesture synchronization
5. add lightweight end-to-end smoke tests for non-hardware modules
