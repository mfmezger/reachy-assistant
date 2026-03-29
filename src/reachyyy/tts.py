from __future__ import annotations

from pathlib import Path
import tempfile

import soundfile as sf

from reachyyy.config import Settings


class LocalTts:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None

    def synthesize_to_wav(self, text: str) -> Path:
        model = self._get_model()
        wavs, sample_rate = model.generate_custom_voice(
            text=text,
            language=self.settings.tts_language,
            speaker=self.settings.tts_speaker,
            instruct=self.settings.tts_style,
        )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            output = Path(handle.name)
        sf.write(output, wavs[0], sample_rate)
        return output

    def _get_model(self):
        if self._model is None:
            import torch
            from qwen_tts import Qwen3TTSModel

            dtype = getattr(torch, self.settings.torch_dtype)
            self._model = Qwen3TTSModel.from_pretrained(
                self.settings.tts_model_id,
                device_map=self.settings.device,
                dtype=dtype,
            )
        return self._model
