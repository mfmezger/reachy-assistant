from __future__ import annotations

from pathlib import Path
import re
import time

from loguru import logger
import soundfile as sf

from reachyyy.config import Settings
from reachyyy.llm import LocalLlm
from reachyyy.reachy import ReachyAudioClient
from reachyyy.stt import LocalStt
from reachyyy.tts import LocalTts
from reachyyy.vad import VoiceActivityDetector


class ReachyConversationApp:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.stt = LocalStt(settings)
        self.llm = LocalLlm(settings)
        self.tts = LocalTts(settings)
        self._followup_until = 0.0

    def run_forever(self) -> None:
        with ReachyAudioClient(self.settings) as reachy:
            logger.info(
                "Connected to Reachy at {}:{} with media backend {}",
                self.settings.reachy_host,
                self.settings.reachy_port,
                self.settings.reachy_media_backend,
            )
            vad = VoiceActivityDetector(
                sample_rate=reachy.sample_rate,
                start_threshold=self.settings.vad_start_threshold,
                stop_threshold=self.settings.vad_stop_threshold,
                min_speech_seconds=self.settings.vad_min_speech_seconds,
                silence_seconds=self.settings.vad_silence_seconds,
            )
            logger.info("Listening at {} Hz", reachy.sample_rate)
            while True:
                chunk = reachy.read_chunk()
                if chunk.size == 0:
                    time.sleep(self.settings.record_chunk_seconds / 8.0)
                    continue
                utterance = vad.push(chunk)
                if utterance is None:
                    time.sleep(self.settings.record_chunk_seconds / 8.0)
                    continue
                logger.info("Detected utterance with {:.2f}s of audio", utterance.shape[0] / reachy.sample_rate)
                transcript = self.stt.transcribe(utterance, reachy.sample_rate)
                if not transcript:
                    logger.info("STT returned an empty transcript")
                    continue
                logger.info("User said:\n{}", transcript)
                prompt, used_wake_phrase, stop_requested = self._resolve_prompt(
                    transcript,
                    now=time.monotonic(),
                )
                if stop_requested:
                    logger.info("Stop command matched")
                    reachy.stop_playback()
                    self._refresh_followup_window(now=time.monotonic())
                    continue
                if prompt is None:
                    logger.info(
                        "Ignoring utterance outside follow-up window without wake phrase '{}'",
                        self.settings.wake_phrase,
                    )
                    continue
                if used_wake_phrase:
                    logger.info("Wake phrase matched")
                else:
                    logger.info("Accepted follow-up utterance inside active window")
                self._refresh_followup_window(now=time.monotonic())
                reply = self.llm.reply(prompt)
                logger.info("Assistant reply:\n{}", reply)
                try:
                    wav_path = self.tts.synthesize_to_wav(reply)
                except Exception as exc:
                    logger.error("TTS failed: {}", exc)
                    continue
                try:
                    frames, sample_rate = sf.info(wav_path).frames, sf.info(wav_path).samplerate
                    duration = frames / sample_rate if sample_rate else 0.0
                    logger.info(
                        "TTS generated WAV: {} ({:.2f}s, {} Hz)",
                        wav_path,
                        duration,
                        sample_rate,
                    )
                    reachy.play_wav(wav_path)
                    logger.info("Playback started")
                finally:
                    Path(wav_path).unlink(missing_ok=True)

    def _resolve_prompt(
        self,
        transcript: str,
        now: float,
    ) -> tuple[str | None, bool, bool]:
        normalized = self._normalize_text(transcript)
        stop_requested = self._matches_stop_command(normalized)
        if stop_requested and self._is_followup_active(now):
            return None, False, True

        wake_phrase = self.settings.normalized_wake_phrase
        if not wake_phrase:
            return transcript.strip(), False, stop_requested
        if wake_phrase not in normalized:
            if self._is_followup_active(now):
                return transcript.strip(), False, stop_requested
            return None, False, False

        pattern = re.compile(re.escape(self.settings.wake_phrase), re.IGNORECASE)
        stripped = pattern.sub("", transcript, count=1).strip(" ,.:;!?-")
        return stripped or "Hello.", True, stop_requested

    def _refresh_followup_window(self, now: float) -> None:
        self._followup_until = now + self.settings.followup_window_seconds

    def _is_followup_active(self, now: float) -> bool:
        return now <= self._followup_until

    def _matches_stop_command(self, normalized_transcript: str) -> bool:
        stop_command = self.settings.normalized_stop_command
        return bool(stop_command) and normalized_transcript == stop_command

    @staticmethod
    def _normalize_text(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
