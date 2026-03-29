from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from reachyyy.config import Settings


class LocalStt:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline = None

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        pipeline = self._get_pipeline()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            sf.write(temp_path, audio, sample_rate)
            result = pipeline(str(temp_path))
        finally:
            temp_path.unlink(missing_ok=True)
        text = result["text"] if isinstance(result, dict) else str(result)
        return text.strip()

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                task="automatic-speech-recognition",
                model=self.settings.stt_model_id,
                device=self.settings.device,
            )
        return self._pipeline
