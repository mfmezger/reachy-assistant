from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np

from reachyyy.config import Settings


class ReachyAudioClient(AbstractContextManager["ReachyAudioClient"]):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._mini = None
        self.sample_rate = 16_000

    def __enter__(self) -> "ReachyAudioClient":
        from reachy_mini import ReachyMini

        self._mini = ReachyMini(
            host=self.settings.reachy_host,
            port=self.settings.reachy_port,
            robot_name=self.settings.reachy_robot_name,
            connection_mode="network",
            timeout=10.0,
            media_backend=self.settings.reachy_media_backend,
        )
        self._mini.media.start_recording()
        self.sample_rate = int(self._mini.media.get_audio_sample_rate())
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._mini is None:
            return
        self._mini.media.stop_recording()
        self._mini.__exit__(exc_type, exc_value, traceback)

    def read_chunk(self) -> np.ndarray:
        assert self._mini is not None
        sample = self._mini.media.get_audio_sample()
        return np.asarray(sample, dtype=np.float32)

    def play_wav(self, path: Path) -> None:
        assert self._mini is not None
        self._mini.media.upload_sound(str(path))
        self._mini.media.play_sound(path.name)
