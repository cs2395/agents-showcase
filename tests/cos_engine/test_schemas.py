"""Offline tests for structured CoS outputs and citation guardrails."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.ask import answer  # noqa: E402
from cos_engine.open_loops_graph import as_scored_items  # noqa: E402
from cos_engine.schemas import AskAnswer  # noqa: E402


HIT = SimpleNamespace(n=1, id="msg#1", ts="2026-10-01T10:00:00+00:00",
                      who="Casey", side="other", text="Can you send the price?")


class FakeIndex:
    def __init__(self, hits):
        self.hits = hits

    def search(self, *args, **kwargs):
        return self.hits


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, *args):
        self.calls += 1
        return self.replies.pop(0)


def test_valid_structured_answer_and_source_format():
    validated = AskAnswer(question="Price?", answer="Asked for a price (msg#1).", sources=["msg#1"])
    assert validated.sources == ["msg#1"]
    with pytest.raises(ValidationError):
        AskAnswer(question="Price?", answer="Bad source", sources=["message-1"])

    llm = FakeLLM("Casey asked for the price (msg#1).")
    assert answer("Price?", FakeIndex([HIT]), llm) == {
        "question": "Price?", "answer": "Casey asked for the price (msg#1).", "sources": ["msg#1"]
    }


def test_missing_retrieved_source_retries_then_falls_back():
    llm = FakeLLM("The price is $10 (msg#9).", "Still $10 (msg#9).")
    result = answer("Price?", FakeIndex([]), llm)
    assert result == {"question": "Price?", "answer": "Not in the chat", "sources": []}
    assert llm.calls == 2


def test_uncited_answer_retries_then_falls_back():
    llm = FakeLLM("The price is $10.", "The price is still $10.")
    result = answer("Price?", FakeIndex([HIT]), llm)
    assert result["answer"] == "Not in the chat"
    assert result["sources"] == []
    assert llm.calls == 2


def test_scored_items_drop_invalid_open_loops(caplog):
    valid = {"bucket": "TO-DOS", "who": "Owner", "what": "Follow up", "quote": "", "source_msg": 1}
    invalid = {"bucket": "TO-DOS", "what": "Missing source"}
    assert as_scored_items([valid, invalid]) == [{
        "bucket": "TO-DOS", "text": "Owner Follow up", "what": "Follow up", "quote": ""
    }]
    assert "Dropped 1 invalid open-loop items" in caplog.text
