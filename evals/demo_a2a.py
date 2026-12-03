"""Live A2A demo: start the docs agent as an A2A server, then the CoS side asks it a customer question.
Usage: OPENROUTER_API_KEY=... python evals/demo_a2a.py
"""
import asyncio, json, socket, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import httpx, uvicorn  # noqa: E402
from support_agent.a2a_link import ask_docs_agent, build_app  # noqa: E402

s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
base = f"http://127.0.0.1:{port}"
server = uvicorn.Server(uvicorn.Config(build_app(base), host="127.0.0.1", port=port, log_level="warning"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.1)
card = httpx.get(f"{base}/.well-known/agent-card.json").json()
print("Agent Card:", card["name"], "| skill:", card["skills"][0]["id"], "| endpoint:", card["supportedInterfaces"][0]["url"])
q = "A customer in our WhatsApp group asks: we bought the annual Team plan 9 days ago, can we get a refund?"
t0 = time.time()
reply = json.loads(asyncio.run(ask_docs_agent(q, base)))
print(f"CoS -> docs agent ({time.time() - t0:.1f}s):", reply["reply"])
print("citations:", [c["passage_id"] for c in reply["citations"]], "| escalate:", reply["escalate"])
server.should_exit = True
