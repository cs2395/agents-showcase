import asyncio

from support_agent import mcp_server as m


def test_tools_listed():
    names = {t.name for t in asyncio.run(m.server.list_tools())}
    assert {"search_help_center", "search_chats", "create_ticket"} <= names


def test_search_and_ticket(tmp_path, monkeypatch):
    assert m.search_help_center("annual refund")[0]["passage_id"].startswith("billing-refunds")
    assert m.search_chats("stool price")[0]["message_id"] == "msg#15"
    monkeypatch.setattr(m, "OUTBOX", tmp_path)
    for k in ("ZENDESK_SUBDOMAIN", "ZENDESK_EMAIL", "ZENDESK_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    t = m.create_ticket("Refund exception", "Customer wants a quarter refunded", "a@example.com", "high")
    assert t["system"] == "local-outbox" and (tmp_path / f"{t['ticket_id']}.json").exists()
