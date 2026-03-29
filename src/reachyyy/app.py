from __future__ import annotations

from pathlib import Path
import time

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

    def run_forever(self) -> None:
        with ReachyAudioClient(self.settings) as reachy:
            vad = VoiceActivityDetector(
                sample_rate=reachy.sample_rate,
                start_threshold=self.settings.vad_start_threshold,
                stop_threshold=self.settings.vad_stop_threshold,
                min_speech_seconds=self.settings.vad_min_speech_seconds,
                silence_seconds=self.settings.vad_silence_seconds,
            )
            while True:
                utterance = vad.push(reachy.read_chunk())
                if utterance is None:
                    time.sleep(self.settings.record_chunk_seconds / 8.0)
                    continue
                transcript = self.stt.transcribe(utterance, reachy.sample_rate)
                if not transcript:
                    continue
                reply = self.llm.reply(transcript)
                wav_path = self.tts.synthesize_to_wav(reply)
                try:
                    reachy.play_wav(wav_path)
                finally:
                    Path(wav_path).unlink(missing_ok=True)
