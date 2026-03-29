from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class VoiceActivityDetector:
    sample_rate: int
    start_threshold: float
    stop_threshold: float
    min_speech_seconds: float
    silence_seconds: float
    _speech_frames: list[np.ndarray] = field(default_factory=list)
    _speaking: bool = False
    _speech_duration: float = 0.0
    _silence_duration: float = 0.0

    def push(self, chunk: np.ndarray) -> np.ndarray | None:
        mono = self._to_mono(chunk)
        if mono.size == 0:
            return None
        level = float(np.sqrt(np.mean(np.square(mono), dtype=np.float64)))
        duration = mono.shape[0] / self.sample_rate

        if not self._speaking:
            if level >= self.start_threshold:
                self._speech_frames.append(mono)
                self._speech_duration += duration
                if self._speech_duration >= self.min_speech_seconds:
                    self._speaking = True
                    self._silence_duration = 0.0
            else:
                self._reset_pre_roll()
            return None

        self._speech_frames.append(mono)
        if level <= self.stop_threshold:
            self._silence_duration += duration
        else:
            self._silence_duration = 0.0

        if self._silence_duration < self.silence_seconds:
            return None

        utterance = np.concatenate(self._speech_frames, axis=0)
        self.reset()
        return utterance

    def reset(self) -> None:
        self._speech_frames.clear()
        self._speaking = False
        self._speech_duration = 0.0
        self._silence_duration = 0.0

    def _reset_pre_roll(self) -> None:
        self._speech_frames.clear()
        self._speech_duration = 0.0

    @staticmethod
    def _to_mono(chunk: np.ndarray) -> np.ndarray:
        if chunk.ndim == 0 or chunk.size == 0:
            return np.empty(0, dtype=np.float32)
        if chunk.ndim == 1:
            return chunk.astype(np.float32, copy=False)
        return chunk.mean(axis=-1, dtype=np.float32)
