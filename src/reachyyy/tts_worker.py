from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

_PROTOCOL_PREFIX = "__REACHYYY_TTS__"


def _emit(payload: dict[str, str]) -> None:
    print(f"{_PROTOCOL_PREFIX}{json.dumps(payload)}", flush=True)


def _load_model(model_id: str, device: str, dtype_name: str, attn_implementation: str):
    dtype = getattr(torch, dtype_name)
    kwargs = {
        "device_map": device,
        "dtype": dtype,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    with contextlib.redirect_stdout(sys.stderr):
        return Qwen3TTSModel.from_pretrained(model_id, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    args = parser.parse_args()

    try:
        try:
            model = _load_model(
                model_id=args.model_id,
                device=args.device,
                dtype_name=args.dtype,
                attn_implementation=args.attn_implementation,
            )
        except Exception as exc:
            message = str(exc)
            if args.attn_implementation and "flash" in message.lower():
                print(
                    "TTS worker: requested attention backend unavailable, retrying with default attention.",
                    file=sys.stderr,
                    flush=True,
                )
                model = _load_model(
                    model_id=args.model_id,
                    device=args.device,
                    dtype_name=args.dtype,
                    attn_implementation="",
                )
            else:
                raise
    except Exception as exc:
        _emit({"status": "error", "error": f"Failed to load TTS model: {exc}"})
        raise SystemExit(1)

    _emit({"status": "ready"})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("cmd") != "synthesize":
                _emit({"status": "error", "error": "Unsupported worker command."})
                continue
            with contextlib.redirect_stdout(sys.stderr):
                wavs, sample_rate = model.generate_custom_voice(
                    text=request["text"],
                    language=request["language"],
                    speaker=request["speaker"],
                    instruct=request["instruct"],
                )
            output_path = Path(request["output_path"])
            sf.write(output_path, wavs[0], sample_rate)
            _emit({"status": "ok", "output_path": str(output_path)})
        except Exception as exc:
            _emit({"status": "error", "error": str(exc)})


if __name__ == "__main__":
    main()
