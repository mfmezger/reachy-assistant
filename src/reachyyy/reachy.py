from __future__ import annotations

from contextlib import AbstractContextManager
import inspect
from pathlib import Path

from loguru import logger
import numpy as np
import requests

from reachyyy.config import Settings


class ReachyAudioClient(AbstractContextManager["ReachyAudioClient"]):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._mini = None
        self.sample_rate = 16_000

    def __enter__(self) -> "ReachyAudioClient":
        from reachy_mini import ReachyMini

        signature = inspect.signature(ReachyMini)
        if "host" in signature.parameters and "port" in signature.parameters:
            self._mini = ReachyMini(
                host=self.settings.reachy_host,
                port=self.settings.reachy_port,
                robot_name=self.settings.reachy_robot_name,
                connection_mode="network",
                timeout=10.0,
                media_backend=self.settings.reachy_media_backend,
            )
        else:
            is_local_sdk_target = self.settings.reachy_host in {"localhost", "127.0.0.1"}
            if not is_local_sdk_target:
                raise RuntimeError(
                    "The installed reachy-mini SDK does not support explicit remote "
                    "host/port connections. It falls back to Zenoh discovery instead, "
                    f"so REACHY_HOST={self.settings.reachy_host!r} and "
                    f"REACHY_PORT={self.settings.reachy_port!r} cannot be used with "
                    "reachy-mini==1.2.3. Upgrade to a newer SDK once the upstream "
                    "qwen-tts/reachy-mini dependency conflict is resolved, or run "
                    "against a local daemon."
                )
            if self.settings.reachy_port != 8000:
                raise RuntimeError(
                    "The installed reachy-mini SDK does not support explicit daemon "
                    "ports. Set REACHY_PORT=8000 or upgrade once the qwen-tts and "
                    "reachy-mini dependency conflict is resolved upstream."
                )
            self._mini = ReachyMini(
                robot_name=self.settings.reachy_robot_name,
                localhost_only=True,
                timeout=10.0,
                media_backend=self.settings.reachy_media_backend,
            )
        self._mini.media.start_recording()
        self.sample_rate = self._get_sample_rate()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._mini is None:
            return
        self._mini.media.stop_recording()
        self._mini.__exit__(exc_type, exc_value, traceback)

    def read_chunk(self) -> np.ndarray:
        assert self._mini is not None
        sample = self._mini.media.get_audio_sample()
        if sample is None:
            return np.empty(0, dtype=np.float32)
        return np.asarray(sample, dtype=np.float32)

    def play_wav(self, path: Path) -> None:
        assert self._mini is not None
        if hasattr(self._mini.media, "upload_sound"):
            logger.info("Uploading WAV to Reachy daemon: {}", path.name)
            remote_path = self._mini.media.upload_sound(str(path))
            logger.info("Uploaded WAV to Reachy daemon: {}", remote_path)
            logger.info("Requesting Reachy speaker playback: {}", path.name)
            self._mini.media.play_sound(path.name)
            return
        logger.info("Requesting Reachy speaker playback from local media path: {}", path)
        self._mini.media.play_sound(str(path))

    def stop_playback(self) -> None:
        assert self._mini is not None
        daemon_url = getattr(self._mini, "_daemon_http_url", None)
        if not daemon_url:
            logger.warning("No daemon URL available to stop playback")
            return
        try:
            requests.post(f"{daemon_url}/api/media/stop_sound", timeout=5).raise_for_status()
            logger.info("Requested Reachy speaker stop")
        except Exception as exc:
            logger.error("Failed to stop Reachy speaker playback: {}", exc)

    def _get_sample_rate(self) -> int:
        assert self._mini is not None
        media = self._mini.media
        if hasattr(media, "get_audio_sample_rate"):
            return int(media.get_audio_sample_rate())
        return int(media.get_input_audio_samplerate())
