"""
pricing.py - a small, EDITABLE table of model limits and prices.

!! IMPORTANT !!  Prices and limits change often and new models appear all the time.
The numbers below are ILLUSTRATIVE. Check your provider's pricing page and edit
the table (or call register_model) before trusting any dollar figure.

Prices are in US dollars per 1,000,000 tokens - the unit providers publish.
Output tokens cost several times more than input tokens, which is why capping
the length of replies (max_tokens) is the single easiest way to control cost.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    input_per_million: float    # $ per 1M input (prompt) tokens
    output_per_million: float   # $ per 1M output (completion) tokens
    context_window: int         # max input + output tokens in one request
    max_output_tokens: int      # max tokens the model may generate in one reply


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec("gpt-4o-mini", 0.15, 0.60, 128_000, 16_384),
        ModelSpec("gpt-4o", 2.50, 10.00, 128_000, 16_384),
        ModelSpec("gpt-4.1-mini", 0.40, 1.60, 1_047_576, 32_768),
        ModelSpec("gpt-4.1", 2.00, 8.00, 1_047_576, 32_768),
    ]
}


def register_model(spec: ModelSpec) -> None:
    """Add or override a model, e.g. a newer one or a non-OpenAI one."""
    MODELS[spec.name] = spec


def get_spec(model: str) -> ModelSpec:
    try:
        return MODELS[model]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise KeyError(
            f"Unknown model '{model}'. Known: {known}. "
            "Add it with pricing.register_model(ModelSpec(...))."
        ) from None


def compute_cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    """Dollar cost for a given number of input and output tokens."""
    return (
        input_tokens * spec.input_per_million + output_tokens * spec.output_per_million
    ) / 1_000_000
