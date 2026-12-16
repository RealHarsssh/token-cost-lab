"""
structured.py - force an LLM to return JSON that passes a Pydantic model.

The strategy has THREE layers (defence in depth):
  1. Tell the model the exact JSON Schema in the system prompt.
  2. Ask the API for "JSON mode" so the output is at least parseable JSON.
  3. Validate with Pydantic. If it fails, send the precise errors back to the
     model and let it fix its own answer (up to `max_attempts` times).
     If it STILL fails, raise an error - we never return unvalidated data.

Cost note: every retry re-sends the whole conversation plus the bad answer, so
retries cost more than the first call. The result reports the total.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from estimator import estimate_request
from pricing import compute_cost, get_spec

T = TypeVar("T", bound=BaseModel)


class TokenBudgetError(Exception):
    """The request would not fit in the model's limits - nothing was sent."""


class StructuredOutputError(Exception):
    """The model never produced valid data within max_attempts."""

    def __init__(self, message: str, errors: list[str]):
        super().__init__(message)
        self.errors = errors


@dataclass
class ExtractionResult(Generic[T]):
    data: T
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    cost: float
    error_history: list[str] = field(default_factory=list)


def build_system_prompt(schema: type[BaseModel], instructions: str) -> str:
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return (
        f"{instructions}\n\n"
        "Respond with ONE JSON object and nothing else - no markdown, no commentary.\n"
        "It must validate against this JSON Schema. Use only the listed keys.\n"
        f"{schema_json}"
    )


def _strip_code_fences(raw: str) -> str:
    """Models sometimes wrap JSON in ```json ... ``` even when told not to."""
    match = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL)
    return (match.group(1) if match else raw).strip()


def _format_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err["loc"]) or "(root)"
        parts.append(f"- {where}: {err['msg']}")
    return "\n".join(parts)


def extract_structured(
    client,
    text: str,
    schema: type[T],
    *,
    model: str = "gpt-4o-mini",
    max_attempts: int = 3,
    max_tokens: int = 600,
    temperature: float = 0.0,
    instructions: str = "Extract the requested information from the user's text.",
) -> ExtractionResult[T]:
    spec = get_spec(model)
    messages = [
        {"role": "system", "content": build_system_prompt(schema, instructions)},
        {"role": "user", "content": text},
    ]

    # Pre-flight check: refuse to send a request that can't possibly work.
    est = estimate_request(messages, model, expected_output_tokens=max_tokens // 2,
                           max_tokens=max_tokens)
    if not est.fits:
        raise TokenBudgetError("; ".join(est.warnings))

    prompt_total = completion_total = 0
    error_history: list[str] = []

    for attempt in range(1, max_attempts + 1):
        resp = client.complete(
            messages, model=model, max_tokens=max_tokens, temperature=temperature
        )
        prompt_total += resp.prompt_tokens
        completion_total += resp.completion_tokens

        if resp.finish_reason == "length":
            problem = (
                "Your reply was cut off because it hit the length limit. "
                "Return the same JSON object again, more concisely."
            )
        else:
            try:
                data = schema.model_validate_json(_strip_code_fences(resp.text))
                return ExtractionResult(
                    data=data,
                    attempts=attempt,
                    prompt_tokens=prompt_total,
                    completion_tokens=completion_total,
                    cost=compute_cost(spec, prompt_total, completion_total),
                    error_history=error_history,
                )
            except ValidationError as exc:  # also raised for malformed JSON
                problem = (
                    "Your previous reply failed validation:\n"
                    f"{_format_errors(exc)}\n"
                    "Return a corrected JSON object only."
                )

        error_history.append(problem)
        messages = messages + [
            {"role": "assistant", "content": resp.text},
            {"role": "user", "content": problem},
        ]

    raise StructuredOutputError(
        f"No valid {schema.__name__} after {max_attempts} attempts.", error_history
    )
