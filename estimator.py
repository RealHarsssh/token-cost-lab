"""
estimator.py - estimate tokens and dollars BEFORE you send a request.

Two numbers matter:
  * expected cost    - what you think a typical reply will cost
  * worst-case cost  - if the model uses every token you allowed via max_tokens
Budgeting on the worst case protects you from surprise bills.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pricing import compute_cost, get_spec
from tokens import count_message_tokens, is_exact


@dataclass
class CostEstimate:
    model: str
    calls: int
    input_tokens: int            # per call
    expected_output_tokens: int  # per call
    max_output_tokens: int       # per call (the cap you set)
    expected_cost: float         # total for all calls
    worst_case_cost: float       # total for all calls
    context_window: int
    context_used_pct: float      # input + max output, as % of the window
    exact: bool                  # False => token counts are a rough estimate
    fits: bool                   # False => request would be rejected
    warnings: list[str] = field(default_factory=list)

    def pretty(self) -> str:
        lines = [
            f"Model:                 {self.model}",
            f"Calls:                 {self.calls:,}",
            f"Input tokens / call:   {self.input_tokens:,}"
            + ("" if self.exact else "  (rough estimate: tiktoken data unavailable)"),
            f"Expected output / call:{self.expected_output_tokens:>8,}",
            f"max_tokens cap / call: {self.max_output_tokens:,}",
            f"Context window used:   {self.context_used_pct:.2f}%",
            f"Expected total cost:   ${self.expected_cost:,.4f}",
            f"Worst-case total cost: ${self.worst_case_cost:,.4f}",
        ]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def estimate_request(
    prompt: str | list[dict],
    model: str = "gpt-4o-mini",
    expected_output_tokens: int = 300,
    max_tokens: int = 1000,
    calls: int = 1,
) -> CostEstimate:
    """Estimate one kind of request, repeated `calls` times."""
    spec = get_spec(model)
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    input_tokens = count_message_tokens(messages, model)

    warnings: list[str] = []
    fits = True
    if max_tokens > spec.max_output_tokens:
        warnings.append(
            f"max_tokens={max_tokens:,} is above the model's output limit "
            f"({spec.max_output_tokens:,}); the API may reject it."
        )
        fits = False
    if input_tokens + max_tokens > spec.context_window:
        warnings.append(
            f"input ({input_tokens:,}) + max_tokens ({max_tokens:,}) exceeds the "
            f"{spec.context_window:,}-token context window."
        )
        fits = False
    if expected_output_tokens > max_tokens:
        warnings.append(
            "expected output is larger than max_tokens: replies will be cut off."
        )

    expected = compute_cost(spec, input_tokens, min(expected_output_tokens, max_tokens))
    worst = compute_cost(spec, input_tokens, max_tokens)
    return CostEstimate(
        model=model,
        calls=calls,
        input_tokens=input_tokens,
        expected_output_tokens=expected_output_tokens,
        max_output_tokens=max_tokens,
        expected_cost=expected * calls,
        worst_case_cost=worst * calls,
        context_window=spec.context_window,
        context_used_pct=100 * (input_tokens + max_tokens) / spec.context_window,
        exact=is_exact(model),
        fits=fits,
        warnings=warnings,
    )
