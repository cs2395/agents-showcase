"""Offline tests for the CoS MCP tools (made-up fixture chat and fake LLM)."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine import mcp_server                       # noqa: E402
from cos_engine.chat import load_history               # noqa: E402
from cos_engine.retrieval import ChatIndex, tokenize   # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "chat.jsonl"
PEOPLE = {"c1": {"name": "Casey", "side": "other"},
          "o1": {"name": "Owner", "side": "owner"},
          "o2": {"name": "Owner team", "side": "owner"}}


class FakeEmbedder:
    def embed(self, texts):
        out = []
        for text in texts:
            vector = [0.0] * 64
            for word in tokenize(text):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
            out.append(vector)
        return out


class FakeLLM:
    def chat(self, system, user, max_tokens=400):
        return "Casey owes the $5,000 deposit (msg#3)."


def configure_chat(monkeypatch):
    monkeypatch.setenv("COS_TENANT", "fixture-tenant")
    msgs = load_history(FIX, PEOPLE, "fixture-tenant")
    monkeypatch.setattr(mcp_server, "_index", ChatIndex(msgs, embedder=FakeEmbedder()))
    monkeypatch.setattr(mcp_server, "_llm", FakeLLM())


def test_ask_the_chat_uses_answer_and_cites_fixture(monkeypatch):
    configure_chat(monkeypatch)
    result = mcp_server.ask_the_chat("What deposit is owed?", "fixture-tenant")
    assert result["answer"] == "Casey owes the $5,000 deposit (msg#3)."
    assert "msg#3" in result["sources"]


def test_ask_the_chat_rejects_wrong_tenant_before_indexing(monkeypatch):
    monkeypatch.setenv("COS_TENANT", "fixture-tenant")
    monkeypatch.setattr(mcp_server, "_index", None)
    assert "error" in mcp_server.ask_the_chat("Anything?", "another-tenant")
    assert mcp_server._index is None


def test_list_open_loops_reads_cache_without_running_graph(monkeypatch, tmp_path):
    configure_chat(monkeypatch)
    cache = tmp_path / "loops.json"
    cache.write_text(json.dumps({"digest": [{"bucket": "WAITING ON YOU", "who": "Casey",
                                             "what": "Send gift box price", "quote": "send the price",
                                             "source_msg": 2}]}))
    monkeypatch.setenv("COS_OPEN_LOOPS_CACHE", str(cache))
    assert mcp_server.list_open_loops("fixture-tenant") == [{
        "bucket": "WAITING ON YOU", "text": "Casey Send gift box price send the price",
        "what": "Send gift box price", "quote": "send the price"}]


def test_list_open_loops_rejects_wrong_tenant(monkeypatch):
    monkeypatch.setenv("COS_TENANT", "fixture-tenant")
    monkeypatch.delenv("COS_OPEN_LOOPS_CACHE", raising=False)
    assert "error" in mcp_server.list_open_loops("another-tenant")
