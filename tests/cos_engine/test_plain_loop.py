"""Offline tests for the hand-written agent loop."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.chat import load_history  # noqa: E402
from cos_engine.plain_loop import TOOLS, ask_plain  # noqa: E402
from cos_engine.retrieval import ChatIndex  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "chat.jsonl"
PEOPLE = {
    "c1": {"name": "Casey", "side": "other"},
    "o1": {"name": "Owner", "side": "owner"},
    "o2": {"name": "Owner team", "side": "owner"},
}


def response(*calls):
    tool_calls = [
        SimpleNamespace(
            id=f"call_{i}",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
        )
        for i, (name, arguments) in enumerate(calls)
    ]
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=None, tool_calls=tool_calls)
    )])


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


class FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


def index():
    messages = load_history(FIX, PEOPLE, "a")
    return ChatIndex(messages, use_vectors=False)


def test_searches_then_submits_with_same_return_shape_as_ask():
    client = FakeClient([
        response(("search_chat", {"query": "tracking samples", "k": 2})),
        response(("submit_answer", {
            "answer": "Tracking 1Z999 (msg#6).", "sources": ["msg#6"],
        })),
    ])

    result = ask_plain("What is the tracking number?", index(), client, "a")

    assert result == {
        "question": "What is the tracking number?",
        "answer": "Tracking 1Z999 (msg#6).",
        "sources": ["msg#6"],
    }
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert calls[0]["tools"] == TOOLS
    tool_message = next(m for m in calls[1]["messages"]
                        if isinstance(m, dict) and m.get("role") == "tool")
    assert "msg#6" in tool_message["content"]
    assert tool_message["tool_call_id"] == "call_0"


def test_never_submits_returns_fallback_at_max_steps():
    client = FakeClient([
        response(("search_chat", {"query": "deposit", "k": 1}))
        for _ in range(4)
    ])

    result = ask_plain("Is there a moon landing?", index(), client, "a", max_steps=4)

    assert result == {
        "question": "Is there a moon landing?",
        "answer": "Not in the chat",
        "sources": ["msg#3"],
    }
    assert len(client.chat.completions.calls) == 4
