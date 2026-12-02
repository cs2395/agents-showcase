"""A2A round trip over real HTTP: CoS side fetches the docs agent's Agent Card, sends a question, gets the answer."""
import asyncio
import socket
import threading
import time

import httpx
import uvicorn

from support_agent.a2a_link import ask_docs_agent, build_app


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_a2a_round_trip():
    port = _free_port(); base = f"http://127.0.0.1:{port}"
    seen = []

    async def fake_answer(q):  # stands in for the LLM docs agent so the test runs offline
        seen.append(q)
        return '{"reply": "Annual plans are refunded in full within 14 days.", "escalate": false}'

    server = uvicorn.Server(uvicorn.Config(build_app(base, fake_answer), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        if server.started: break
        time.sleep(0.1)
    try:
        card = httpx.get(f"{base}/.well-known/agent-card.json").json()
        assert card["name"] == "Lumaroo docs agent" and card["skills"][0]["id"] == "answer_help_question"
        reply = asyncio.run(ask_docs_agent("Can we get a refund on our annual plan?", base))
        assert seen == ["Can we get a refund on our annual plan?"]
        assert "14 days" in reply
    finally:
        server.should_exit = True
