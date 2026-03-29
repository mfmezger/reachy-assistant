from __future__ import annotations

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
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        generated = result[0]["generated_text"]
        if isinstance(generated, list):
            return generated[-1]["content"].strip()
        return str(generated).strip()

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                task="text-generation",
                model=self.settings.llm_model_id,
                device=self.settings.device,
            )
        return self._pipeline
