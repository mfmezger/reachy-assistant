from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from reachyyy.config import load_settings


@dataclass(slots=True)
class ModelSpec:
    name: str
    repo_id: str


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Reachyyy model repositories into the local Hugging Face cache."
    )
    parser.add_argument(
        "--skip-tts",
        action="store_true",
        help="Skip the TTS model download.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory override.",
    )
    return parser


def _download_model(spec: ModelSpec, cache_dir: str | None, token: str | None) -> None:
    print(f"Downloading {spec.name}: {spec.repo_id}")
    local_path = snapshot_download(
        repo_id=spec.repo_id,
        cache_dir=cache_dir,
        token=token,
        resume_download=True,
    )
    print(f"Cached {spec.name} at {local_path}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    cache_dir = args.cache_dir or os.getenv("HF_HOME")

    models = [
        ModelSpec(name="STT", repo_id=settings.stt_model_id),
        ModelSpec(name="LLM", repo_id=settings.llm_model_id),
    ]
    if not args.skip_tts:
        models.append(ModelSpec(name="TTS", repo_id=settings.tts_model_id))

    failures: list[tuple[ModelSpec, Exception]] = []
    for spec in models:
        try:
            _download_model(spec, cache_dir=cache_dir, token=token)
        except Exception as exc:
            failures.append((spec, exc))
            print(f"Failed to download {spec.name}: {spec.repo_id}")
            print(str(exc))

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
