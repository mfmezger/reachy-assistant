from __future__ import annotations

import os
import re
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_phrase(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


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
    stt_language: str = os.getenv("STT_LANGUAGE", "en")
    llm_model_id: str = os.getenv("LLM_MODEL_ID", "Qwen/Qwen3.5-4B")
    llm_max_new_tokens: int = int(os.getenv("LLM_MAX_NEW_TOKENS", "512"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    llm_top_p: float = float(os.getenv("LLM_TOP_P", "0.8"))
    tts_model_id: str = os.getenv(
        "TTS_MODEL_ID", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    )
    tts_language: str = os.getenv("TTS_LANGUAGE", "English")
    tts_speaker: str = os.getenv("TTS_SPEAKER", "Aiden")
    tts_style: str = os.getenv(
        "TTS_STYLE", "Speak in a warm, concise, helpful tone."
    )
    tts_python_bin: str = os.getenv("TTS_PYTHON_BIN", ".venv-tts/bin/python")
    tts_attn_implementation: str = os.getenv(
        "TTS_ATTN_IMPLEMENTATION", "flash_attention_2"
    )
    device: str = os.getenv("MODEL_DEVICE", "cuda:0")
    torch_dtype: str = os.getenv("MODEL_DTYPE", "bfloat16")
    trust_remote_code: bool = _env_bool("TRUST_REMOTE_CODE", True)
    wake_phrase: str = os.getenv("WAKE_PHRASE", "hello sir")
    followup_window_seconds: float = float(os.getenv("FOLLOWUP_WINDOW_SECONDS", "20"))
    stop_command: str = os.getenv("STOP_COMMAND", "stop")
    system_prompt: str = os.getenv(
        "SYSTEM_PROMPT",
        (
            "You are Reachy Mini. Reply briefly, clearly, and conversationally. "
            "Return only the final spoken reply. Do not include reasoning, plans, "
            "drafts, analysis, bullet points, options, or labels like 'Tone' or "
            "'Drafting the Response'. Avoid long answers unless the user asks for detail."
        ),
    )

    @property
    def normalized_wake_phrase(self) -> str:
        return _normalize_phrase(self.wake_phrase)

    @property
    def normalized_stop_command(self) -> str:
        return _normalize_phrase(self.stop_command)


def load_settings() -> Settings:
    return Settings()
