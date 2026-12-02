"""MCP server: lets any MCP client (Claude Desktop, Cursor, other agents) use the showcase tools.

Tools: search_help_center, search_chats, create_ticket (Zendesk when configured, local outbox otherwise).
Run:  python -m support_agent.mcp_server            (stdio, for desktop clients)
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .retrieval import HelpCenterIndex, load_chat_passages

ROOT = Path(__file__).resolve().parents[2]
DOCS = HelpCenterIndex()
CHATS = {p.name: HelpCenterIndex(load_chat_passages(p)) for p in sorted((ROOT / "data/ceo_chat").glob("*-chat.txt"))}
OUTBOX = ROOT / "outbox"

server = MCPServer(name="agents-showcase", instructions="Search company docs and the CEO's WhatsApp groups; file support tickets.")


@server.tool()
def search_help_center(query: str, k: int = 4) -> list[dict]:
    """Search the company help center. Each hit has passage_id, article and text to cite."""
    return [{"passage_id": p.id, "article": p.article, "text": p.text, "score": round(s, 2)} for p, s in DOCS.search(query, k)]


@server.tool()
def search_chats(query: str, group: str = "", k: int = 4) -> list[dict]:
    """Search the CEO's WhatsApp groups. Leave group empty to search all. Each hit cites its message id."""
    groups = {group: CHATS[group]} if group else CHATS
    hits = [(g, p, s) for g, idx in groups.items() for p, s in idx.search(query, k)]
    hits.sort(key=lambda x: x[2], reverse=True)
    return [{"group": g, "message_id": p.id, "sent": p.article, "text": p.text, "score": round(s, 2)} for g, p, s in hits[:k]]


@server.tool()
def create_ticket(subject: str, body: str, requester_email: str, priority: str = "normal") -> dict:
    """Escalate to a human: create a support ticket. Uses Zendesk if ZENDESK_SUBDOMAIN/EMAIL/API_TOKEN are set."""
    if priority not in {"low", "normal", "high", "urgent"}:
        raise ValueError("priority must be low, normal, high or urgent")
    payload = {"ticket": {"subject": subject, "comment": {"body": body}, "priority": priority,
                          "requester": {"email": requester_email}, "tags": ["ai_escalation"]}}
    sub, email, token = (os.getenv(k) for k in ("ZENDESK_SUBDOMAIN", "ZENDESK_EMAIL", "ZENDESK_API_TOKEN"))
    if sub and email and token:
        auth = base64.b64encode(f"{email}/token:{token}".encode()).decode()
        req = urllib.request.Request(f"https://{sub}.zendesk.com/api/v2/tickets.json", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Basic {auth}"})
        with urllib.request.urlopen(req, timeout=15) as r:
            t = json.load(r)["ticket"]
        return {"system": "zendesk", "ticket_id": t["id"], "status": t["status"]}
    OUTBOX.mkdir(exist_ok=True)
    tid = f"local-{int(time.time() * 1000)}"
    (OUTBOX / f"{tid}.json").write_text(json.dumps(payload, indent=1))
    return {"system": "local-outbox", "ticket_id": tid, "status": "new"}


if __name__ == "__main__":
    server.run()
