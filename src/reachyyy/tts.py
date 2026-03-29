from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess
import tempfile

from loguru import logger

from reachyyy.config import Settings

_PROTOCOL_PREFIX = "__REACHYYY_TTS__"


class LocalTts:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._worker: subprocess.Popen[str] | None = None

    def synthesize_to_wav(self, text: str) -> Path:
        worker = self._get_worker()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            output = Path(handle.name)

        request = {
            "cmd": "synthesize",
            "text": text,
            "language": self.settings.tts_language,
            "speaker": self.settings.tts_speaker,
            "instruct": self.settings.tts_style,
            "output_path": str(output),
        }
        assert worker.stdin is not None
        worker.stdin.write(json.dumps(request) + "\n")
        worker.stdin.flush()

        response = self._read_worker_response()
        if response.get("status") != "ok":
            output.unlink(missing_ok=True)
            raise RuntimeError(str(response.get("error", "Unknown TTS worker error.")))
        return output

    def _get_worker(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker

        python_bin = shutil.which(self.settings.tts_python_bin) or self.settings.tts_python_bin
        if not Path(python_bin).exists():
            raise RuntimeError(
                "TTS_PYTHON_BIN does not exist. Create a separate TTS environment "
                f"and point TTS_PYTHON_BIN to its Python binary: {self.settings.tts_python_bin}"
            )

        worker_path = Path(__file__).with_name("tts_worker.py")
        self._worker = subprocess.Popen(
            [
                python_bin,
                str(worker_path),
                "--model-id",
                self.settings.tts_model_id,
                "--device",
                self.settings.device,
                "--dtype",
                self.settings.torch_dtype,
                "--attn-implementation",
                self.settings.tts_attn_implementation,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

        response = self._read_worker_response()
        if response.get("status") != "ready":
            raise RuntimeError(str(response.get("error", "Unknown TTS worker startup error.")))
        return self._worker

    def _read_worker_response(self) -> dict[str, str]:
        assert self._worker is not None
        assert self._worker.stdout is not None
        while True:
            line = self._worker.stdout.readline()
            if not line:
                raise RuntimeError("TTS worker exited before returning a response.")
            if not line.startswith(_PROTOCOL_PREFIX):
                logger.debug("TTS worker output: {}", line.rstrip())
                continue
            return json.loads(line[len(_PROTOCOL_PREFIX) :])

    def __del__(self) -> None:
        if self._worker is None:
            return
        if self._worker.poll() is None:
            self._worker.terminate()
