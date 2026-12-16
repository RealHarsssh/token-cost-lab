"""
tokens.py - everything about COUNTING and MANAGING tokens.

Key ideas for beginners
-----------------------
* LLMs don't read characters or words, they read TOKENS (word pieces).
  "unbelievable" might be 3 tokens; "the" is 1 token. Roughly 1 token ~ 4 English chars.
* You are billed per token (input + output), and every model has a hard limit
  (the context window) on input + output tokens combined.
* `tiktoken` is OpenAI's tokenizer library. It gives EXACT counts for OpenAI models.
  Other providers (Claude, Gemini, Mistral) use different tokenizers, so tiktoken
  is only an approximation for them.
"""
from __future__ import annotations

import math
from functools import lru_cache


@lru_cache(maxsize=None)
def get_encoding(model: str):
    """Return the tiktoken encoding for `model`, or None if unavailable.

    tiktoken downloads its vocabulary file the first time it is used, so on a
    machine with no internet it can fail. We return None instead of crashing,
    and the functions below fall back to a rough "4 characters = 1 token" rule.
    """
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:  # model name unknown to tiktoken -> use the modern default
            return tiktoken.get_encoding("o200k_base")
    except Exception:  # network error while downloading vocab, etc.
        return None


def is_exact(model: str) -> bool:
    """True if counts for this model come from a real tokenizer (not the estimate)."""
    return get_encoding(model) is not None


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count the tokens in a piece of text."""
    if not text:
        return 0
    enc = get_encoding(model)
    if enc is None:
        return math.ceil(len(text) / 4)  # rough fallback
    return len(enc.encode(text))


def count_message_tokens(messages: list[dict], model: str = "gpt-4o-mini") -> int:
    """Count tokens for a Chat Completions style message list.

    Chat messages carry a few hidden "wrapper" tokens (role markers etc.).
    These constants follow OpenAI's cookbook and are accurate for GPT-4o-era
    models to within a couple of tokens.
    """
    tokens_per_message = 3
    tokens_per_name = 1
    total = 0
    for message in messages:
        total += tokens_per_message
        for key, value in message.items():
            total += count_tokens(str(value), model)
            if key == "name":
                total += tokens_per_name
    return total + 3  # every reply is primed with <|start|>assistant<|message|>


def truncate_to_tokens(text: str, max_tokens: int, model: str = "gpt-4o-mini") -> str:
    """Cut `text` so it is at most `max_tokens` tokens (keeps the beginning)."""
    enc = get_encoding(model)
    if enc is None:
        return text[: max_tokens * 4]
    ids = enc.encode(text)
    return text if len(ids) <= max_tokens else enc.decode(ids[:max_tokens])


def split_by_tokens(
    text: str, chunk_tokens: int, overlap: int = 0, model: str = "gpt-4o-mini"
) -> list[str]:
    """Split long text into chunks of <= `chunk_tokens` tokens.

    `overlap` tokens are repeated between neighbouring chunks so a sentence cut
    at a boundary still has context on both sides. This is the same idea as the
    text-chunker in your ingestion utility, but measured in tokens, not characters.
    """
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if not 0 <= overlap < chunk_tokens:
        raise ValueError("overlap must be >= 0 and < chunk_tokens")

    enc = get_encoding(model)
    if enc is None:  # fallback: work in characters (4 chars ~ 1 token)
        units, size, ov = text, chunk_tokens * 4, overlap * 4
        decode = lambda part: part  # noqa: E731
    else:
        units, size, ov = enc.encode(text), chunk_tokens, overlap
        decode = enc.decode

    step = size - ov
    chunks = []
    for start in range(0, len(units), step):
        chunks.append(decode(units[start : start + size]))
        if start + size >= len(units):
            break
    return chunks
