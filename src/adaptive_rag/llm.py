"""LLM access through OpenRouter, using the OpenAI SDK.

OpenRouter exposes an OpenAI-compatible API, so swapping models is just a
different model string, with no code change. That makes it easy to compare
a cheap model against a strong one in evals.
"""

from typing import Protocol

from openai import OpenAI

from adaptive_rag.config import Settings


class LLM(Protocol):
    def complete(self, system: str, user: str, model: str | None = None, temperature: float = 0.0) -> str: ...


class OpenRouterLLM:
    def __init__(self, settings: Settings):
        if not settings.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
        self.client = OpenAI(base_url=settings.openrouter_base_url, api_key=settings.openrouter_api_key)
        self.default_model = settings.answer_model

    def complete(self, system: str, user: str, model: str | None = None, temperature: float = 0.0) -> str:
        resp = self.client.chat.completions.create(
            model=model or self.default_model,
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""
