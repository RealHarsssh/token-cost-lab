import json

import pytest
from pydantic import ValidationError

from estimator import estimate_request
from llm_clients import LLMResponse, MockClient
from main import BAD_REPLY, GOOD_REPLY, SAMPLE_TICKET
from pricing import ModelSpec, compute_cost, get_spec
from schemas import SupportTicket
from structured import StructuredOutputError, TokenBudgetError, extract_structured
from tokens import count_message_tokens, count_tokens, split_by_tokens, truncate_to_tokens


# ---------- tokens ----------
def test_count_tokens_basic():
    assert count_tokens("") == 0
    assert count_tokens("hello world") >= 2


def test_truncate_respects_limit():
    long = "word " * 500
    assert count_tokens(truncate_to_tokens(long, 50)) <= 55  # fallback is approximate


def test_split_covers_text_and_validates_args():
    text = "alpha beta gamma delta " * 200
    chunks = split_by_tokens(text, 100, overlap=10)
    assert len(chunks) > 1
    assert all(count_tokens(c) <= 110 for c in chunks)
    with pytest.raises(ValueError):
        split_by_tokens(text, 10, overlap=10)


def test_message_tokens_exceed_plain_text():
    msgs = [{"role": "user", "content": "hi there"}]
    assert count_message_tokens(msgs) > count_tokens("hi there")


# ---------- pricing / estimator ----------
def test_cost_math():
    spec = ModelSpec("t", 1.0, 2.0, 1000, 500)
    assert compute_cost(spec, 1_000_000, 1_000_000) == pytest.approx(3.0)


def test_unknown_model_message():
    with pytest.raises(KeyError, match="register_model"):
        get_spec("nope")


def test_estimate_scales_with_calls_and_worst_case_higher():
    one = estimate_request("hello " * 100, calls=1, expected_output_tokens=100, max_tokens=500)
    many = estimate_request("hello " * 100, calls=1000, expected_output_tokens=100, max_tokens=500)
    assert many.expected_cost == pytest.approx(one.expected_cost * 1000)
    assert one.worst_case_cost > one.expected_cost


def test_estimate_flags_context_overflow():
    est = estimate_request("x " * 10, model="gpt-4o-mini", max_tokens=200_000)
    assert not est.fits and est.warnings


# ---------- schema ----------
def test_schema_accepts_good_and_rejects_bad():
    SupportTicket.model_validate_json(GOOD_REPLY)
    with pytest.raises(ValidationError):
        SupportTicket.model_validate_json(BAD_REPLY)


def test_schema_rejects_extra_keys_and_bad_email():
    data = json.loads(GOOD_REPLY)
    with pytest.raises(ValidationError):
        SupportTicket(**{**data, "extra": 1})
    with pytest.raises(ValidationError):
        SupportTicket(**{**data, "customer_email": "not-an-email"})


# ---------- structured extraction ----------
def test_retry_recovers_and_feeds_errors_back():
    client = MockClient([BAD_REPLY, GOOD_REPLY])
    result = extract_structured(client, SAMPLE_TICKET, SupportTicket)
    assert result.attempts == 2
    assert result.data.priority == "high"
    # second call must contain the validation feedback
    assert "failed validation" in client.calls[1][-1]["content"]
    assert "priority" in client.calls[1][-1]["content"]
    # retry sends MORE input tokens than first call -> cost is tracked in total
    assert result.prompt_tokens > 0 and result.cost > 0


def test_markdown_fences_are_tolerated():
    client = MockClient([f"```json\n{GOOD_REPLY}\n```"])
    assert extract_structured(client, SAMPLE_TICKET, SupportTicket).attempts == 1


def test_gives_up_with_clear_error():
    client = MockClient(["not json"] * 3)
    with pytest.raises(StructuredOutputError) as exc:
        extract_structured(client, SAMPLE_TICKET, SupportTicket, max_attempts=3)
    assert len(exc.value.errors) == 3


def test_truncated_reply_triggers_retry():
    class Truncating(MockClient):
        def complete(self, messages, **kw):
            r = super().complete(messages, **kw)
            if len(self.calls) == 1:
                r.finish_reason = "length"
            return r

    client = Truncating(["{", GOOD_REPLY])
    result = extract_structured(client, SAMPLE_TICKET, SupportTicket)
    assert result.attempts == 2


def test_preflight_blocks_oversized_request():
    with pytest.raises(TokenBudgetError):
        extract_structured(MockClient([GOOD_REPLY]), SAMPLE_TICKET, SupportTicket,
                           max_tokens=500_000)
