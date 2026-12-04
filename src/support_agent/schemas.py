"""Checked shapes for what goes in and out of the agent (Pydantic)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Ticket(BaseModel):
    id: str
    subject: str
    body: str


class Citation(BaseModel):
    passage_id: str = Field(description="Exact id from search results, e.g. 'billing-refunds#2'")
    quote: str = Field(description="Short exact quote from that passage that supports the answer", max_length=300)


class SupportAnswer(BaseModel):
    reply: str = Field(description="Reply to the customer, plain language, under 120 words")
    citations: list[Citation] = Field(default_factory=list)
    category: Literal["billing", "account", "technical", "orders", "products", "custom_formulas", "partnerships", "other"]
    escalate: bool = Field(description="True when the help center does not answer the question")
    escalate_reason: str | None = None

    @model_validator(mode="after")
    def no_uncited_answers(self) -> "SupportAnswer":
        # The rule that keeps the agent honest: an answer without a source must go to a human.
        if not self.escalate and not self.citations:
            raise ValueError("an answer that is not escalated needs at least one citation")
        if self.escalate and not self.escalate_reason:
            raise ValueError("escalations need a reason")
        return self
