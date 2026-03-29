from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(slots=True)
class Settings:
    reachy_host: str = os.getenv("REACHY_HOST", "192.168.178.95")
    reachy_port: int = int(os.getenv("REACHY_PORT", "8000"))
    reachy_robot_name: str = os.getenv("REACHY_ROBOT_NAME", "reachy_mini")
    reachy_media_backend: str = os.getenv("REACHY_MEDIA_BACKEND", "webrtc")
    record_chunk_seconds: float = float(os.getenv("RECORD_CHUNK_SECONDS", "0.25"))
    vad_start_threshold: float = float(os.getenv("VAD_START_THRESHOLD", "0.015"))
    vad_stop_threshold: float = float(os.getenv("VAD_STOP_THRESHOLD", "0.008"))
    vad_min_speech_seconds: float = float(os.getenv("VAD_MIN_SPEECH_SECONDS", "0.3"))
    vad_silence_seconds: float = float(os.getenv("VAD_SILENCE_SECONDS", "0.8"))
    stt_model_id: str = os.getenv(
        "STT_MODEL_ID", "CohereLabs/cohere-transcribe-03-2026"
    )
    llm_model_id: str = os.getenv("LLM_MODEL_ID", "Qwen/Qwen3.5-4B")
    tts_model_id: str = os.getenv(
        "TTS_MODEL_ID", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    )
    tts_language: str = os.getenv("TTS_LANGUAGE", "English")
    tts_speaker: str = os.getenv("TTS_SPEAKER", "Aiden")
    tts_style: str = os.getenv(
        "TTS_STYLE", "Speak in a warm, concise, helpful tone."
    )
    device: str = os.getenv("MODEL_DEVICE", "cuda:0")
    torch_dtype: str = os.getenv("MODEL_DTYPE", "bfloat16")
    system_prompt: str = os.getenv(
        "SYSTEM_PROMPT",
        (
            "You are Reachy Mini. Reply briefly, clearly, and conversationally. "
            "Avoid long answers unless the user asks for detail."
        ),
    )


def load_settings() -> Settings:
    return Settings()
