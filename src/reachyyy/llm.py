from __future__ import annotations

import re

from reachyyy.config import Settings


class LocalLlm:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline = None

    def reply(self, text: str) -> str:
        pipeline = self._get_pipeline()
        prompt = [
            {"role": "system", "content": self.settings.system_prompt},
            {"role": "user", "content": text},
        ]
        result = pipeline(
            prompt,
            max_new_tokens=self.settings.llm_max_new_tokens,
            do_sample=True,
            temperature=self.settings.llm_temperature,
            top_p=self.settings.llm_top_p,
        )
        generated = result[0]["generated_text"]
        if isinstance(generated, list):
            text_out = generated[-1]["content"].strip()
        else:
            text_out = str(generated).strip()
        return self._extract_spoken_reply(text_out)

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                task="text-generation",
                model=self.settings.llm_model_id,
                device=self.settings.device,
                trust_remote_code=self.settings.trust_remote_code,
            )
        return self._pipeline

    @staticmethod
    def _extract_spoken_reply(text: str) -> str:
        cleaned = text.strip()

        option_matches = re.findall(
            r"\*?\s*Option\s*\d+\s*:\*?\s*(.+)",
            cleaned,
            flags=re.IGNORECASE,
        )
        if option_matches:
            return option_matches[0].strip(" \"'")

        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        filtered_lines: list[str] = []
        blocked_prefixes = (
            "tone:",
            "content:",
            "drafting the response:",
            "analysis:",
            "reasoning:",
            "plan:",
        )
        for line in lines:
            if line.lower().startswith(blocked_prefixes):
                continue
            filtered_lines.append(line)

        if filtered_lines:
            candidate = " ".join(filtered_lines)
        else:
            candidate = cleaned

        candidate = re.sub(r"\s+", " ", candidate).strip()
        return candidate.strip(" \"'")
