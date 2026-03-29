from __future__ import annotations

import numpy as np

from reachyyy.config import Settings


class LocalStt:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._processor = None
        self._model = None

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        processor, model = self._get_runtime()
        results = model.transcribe(
            processor=processor,
            language=self.settings.stt_language,
            audio_arrays=[audio],
            sample_rates=[sample_rate],
            punctuation=True,
            compile=False,
            pipeline_detokenization=False,
        )
        if not results:
            return ""
        return str(results[0]).strip()

    def _get_runtime(self):
        if self._processor is None or self._model is None:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            dtype = getattr(torch, self.settings.torch_dtype)
            self._processor = AutoProcessor.from_pretrained(
                self.settings.stt_model_id,
                trust_remote_code=self.settings.trust_remote_code,
            )
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.settings.stt_model_id,
                trust_remote_code=self.settings.trust_remote_code,
                dtype=dtype,
            )
            self._model.to(self.settings.device)
            self._model.eval()
        return self._processor, self._model
