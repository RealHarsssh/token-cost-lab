"""
llm_clients.py - the thin layer that actually talks to an LLM.

Both clients have the same `complete()` method, so the rest of the project
doesn't care which one it gets. MockClient lets you run and test everything
offline, for free.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from tokens import count_message_tokens, count_tokens


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"   # "length" means the reply hit max_tokens and was cut off


class OpenAIClient:
    """Real OpenAI calls. Needs `pip install openai` and OPENAI_API_KEY set."""

    def __init__(self, api_key: str | None = None):
        from openai import OpenAI  # imported here so mock mode needs no openai install

        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def complete(self, messages, *, model, max_tokens, temperature=0.0) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=model,
            messages=messages,
            max_completion_tokens=max_tokens,        # hard cap on reply length
            temperature=temperature,
            response_format={"type": "json_object"},  # "JSON mode": syntactically valid JSON
        )
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            prompt_tokens=resp.usage.prompt_tokens,        # the REAL billed numbers
            completion_tokens=resp.usage.completion_tokens,
            finish_reason=choice.finish_reason,
        )


class MockClient:
    """Plays back scripted replies so you can test without an API key."""

    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.calls: list[list[dict]] = []   # every message list we were sent

    def complete(self, messages, *, model, max_tokens, temperature=0.0) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        text = self._replies.pop(0)
        return LLMResponse(
            text=text,
            prompt_tokens=count_message_tokens(messages, model),
            completion_tokens=count_tokens(text, model),
        )
