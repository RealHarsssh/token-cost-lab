"""
schemas.py - Pydantic models that describe the JSON we REQUIRE from the LLM.

A Pydantic model is a contract: "the data must look exactly like this".
If the LLM's JSON breaks the contract, Pydantic raises a ValidationError that
says precisely which field is wrong - and we can feed that back to the LLM.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Category(str, Enum):
    BILLING = "billing"
    BUG = "bug"
    FEATURE_REQUEST = "feature_request"
    ACCOUNT = "account"
    OTHER = "other"


class SupportTicket(BaseModel):
    # extra="forbid": unknown keys are an ERROR (that's what makes it "strict")
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=5, max_length=80, description="Short headline")
    category: Category
    priority: Literal["low", "medium", "high", "critical"]
    sentiment: Literal["negative", "neutral", "positive"]
    summary: str = Field(min_length=10, max_length=300)
    action_items: list[str] = Field(min_length=1, max_length=5)
    estimated_hours: float = Field(ge=0, le=100, description="Effort to resolve")
    customer_email: str | None = Field(
        default=None, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    )

    @field_validator("action_items")
    @classmethod
    def no_blank_actions(cls, items: list[str]) -> list[str]:
        cleaned = [i.strip() for i in items]
        if any(not i for i in cleaned):
            raise ValueError("action_items must not contain empty strings")
        return cleaned
