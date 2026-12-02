"""Offline tests for cos_engine (made-up fixture chat, fake embedder and fake LLM; no network, no client data)."""
import asyncio, hashlib, json, socket, sys, threading, time
from pathlib import Path

import httpx, uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.a2a_link import ask_cos_agent, build_app            # noqa: E402
from cos_engine.chat import load_history                            # noqa: E402
from cos_engine.open_loops_graph import as_scored_items, run_open_loops  # noqa: E402
from cos_engine.retrieval import ChatIndex, tokenize                # noqa: E402
from cos_engine.scoring import score, summary                       # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "chat.jsonl"
PEOPLE = {"c1": {"name": "Casey", "side": "other"}, "o1": {"name": "Owner", "side": "owner"}, "o2": {"name": "Owner team", "side": "owner"}}


class FakeEmbedder:
    """Hashes words into 64 buckets: same words -> similar vectors. Deterministic, offline."""
    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in tokenize(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
            out.append(v)
        return out


def msgs(tenant="a"):
    return load_history(FIX, PEOPLE, tenant)


def test_load_numbers_names_and_mentions():
    m = msgs()
    assert [x.n for x in m] == [1, 2, 3, 5, 6]           # system line 4 skipped, numbering = file line
    assert m[2].text.startswith("@Casey please send")      # @id -> @Name
    assert m[0].side == "other" and m[1].side == "owner"


def test_tenant_filter_never_crosses_customers():
    both = msgs("a") + msgs("b")
    idx = ChatIndex(both, embedder=FakeEmbedder())
    for q in ["deposit", "tracking number", "gift box price"]:
        hits = idx.search(q, k=10, tenant="a")
        assert hits and all(h.tenant == "a" for h in hits)


def test_after_filter_and_hybrid_finds_tracking():
    idx = ChatIndex(msgs(), embedder=FakeEmbedder())
    assert idx.search("tracking samples", k=1)[0].n in (5, 6)
    assert all(h.n > 3 for h in idx.search("tracking", k=5, after=3))


class FakeLLM:
    """Plays the 3 readers, the closure checker and the editor."""
    def __init__(self):
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
        self.readers = []

    def json(self, system, user, max_tokens=0):
        self.usage["calls"] += 1
        if "Your ONLY job" in system:
            job = system.split("Your ONLY job:")[1][:40]
            self.readers.append(job)
            if "OTHER side asked the owner" in system:
                return {"items": [{"who": "Casey", "what": "Send gift box price", "quote": "send the price for the gift box", "source_msg": 1},
                                  {"who": "Casey", "what": "Send tracking number", "quote": "tracking number for the samples", "source_msg": 5}]}
            if "owner's side asked the OTHER" in system:
                return {"items": [{"who": "Casey", "what": "Send the $5,000 deposit", "quote": "send the $5,000 deposit", "source_msg": 3}]}
            return {"items": []}
        if "still open at the end" in system or "decide if one open-loop item" in user:
            return {"status": "closed", "closed_by": 6} if "tracking" in user.split("Later messages")[0].lower() else {"status": "open", "closed_by": None}
        if "DRAFT LIST" in user:
            return {"decisions": [{"n": i, "keep": True, "why": "open"} for i in range(1, 10)], "add": []}
        return None


def test_parallel_graph_runs_3_readers_closes_and_scores():
    m = msgs(); llm = FakeLLM()
    res = asyncio.run(run_open_loops(m, ChatIndex(m, embedder=FakeEmbedder()), llm, "Owner, Owner team", "Casey", "10/04/26"))
    assert len(llm.readers) == 3                                         # fan-out: one call per specialist reader
    whats = {d["what"] for d in res["digest"]}
    assert whats == {"Send gift box price", "Send the $5,000 deposit"}    # tracking closed by the RAG closure check
    gold = [{"id": "G1", "bucket": "WAITING ON YOU", "who": "Casey", "what": "Send gift box price", "quote": "", "closed": False},
            {"id": "C1", "bucket": "WAITING ON YOU", "who": "", "what": "Tracking number for the samples", "quote": "", "closed": True}]
    s = summary(*score(gold, as_scored_items(res["digest"])))
    assert s["passed"] == 2


def test_a2a_round_trip():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    base = f"http://127.0.0.1:{port}"; seen = []

    async def fake_answer(q):
        seen.append(q)
        return json.dumps({"answer": "Casey still owes the $5,000 deposit (msg#3).", "sources": ["msg#3"]})

    server = uvicorn.Server(uvicorn.Config(build_app(base, fake_answer), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)
    try:
        card = httpx.get(f"{base}/.well-known/agent-card.json").json()
        assert card["skills"][0]["id"] == "ask_the_chat"
        assert "msg#3" in asyncio.run(ask_cos_agent("What does Casey owe us?", base))
        assert seen == ["What does Casey owe us?"]
    finally:
        server.should_exit = True
