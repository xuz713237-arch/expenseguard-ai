"""Thin wrapper around any OpenAI-compatible chat API (OpenAI, DeepSeek, Qwen, etc.).

Every AI feature in the app has a rule-based fallback, so the app still runs
without an API key. When a key is configured, the LLM is used for:
  * turning policy text into JSON rules
  * generating extra hypothetical stress-test scenarios
  * writing the narrative of the policy assessment report
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = ""
    model: str = "gpt-4o-mini"

    @property
    def enabled(self) -> bool:
        return bool(self.api_key.strip())


def chat(cfg: LLMConfig, system: str, user: str, temperature: float = 0.2) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=cfg.api_key.strip(), base_url=cfg.base_url.strip() or None)
    resp = client.chat.completions.create(
        model=cfg.model.strip() or "gpt-4o-mini",
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content or ""


def extract_json(text: str) -> Optional[object]:
    """Pull the first JSON object/array out of an LLM reply (handles ```json fences)."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None
