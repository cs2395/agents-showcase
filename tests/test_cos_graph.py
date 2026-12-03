"""LangGraph CoS: fan-out runs one extract per chat in parallel, fan-in reducer keeps all items, routing skips merge when empty."""
import asyncio

import support_agent.cos_graph as cg
from support_agent.cos import OpenItem


def _item(chat):
    return OpenItem(bucket="WAITING ON YOU", who="x", what=f"item from {chat}", group=chat, source_msgs=[1])


def test_fan_out_fan_in_and_routing(monkeypatch):
    calls = {"extract": 0, "merge": 0}

    async def fake_extract(task):
        calls["extract"] += 1
        return {"found": [] if "empty" in task["chat"] else [_item(task["chat"])], "usage": [(10, 1)]}

    async def fake_merge(state):
        calls["merge"] += 1
        return {"digest": state["found"], "usage": [(5, 1)]}

    monkeypatch.setattr(cg, "extract", fake_extract)
    monkeypatch.setattr(cg, "merge", fake_merge)
    g = cg.build_graph()
    out = asyncio.run(g.ainvoke({"chats": ["a.txt", "b.txt", "c.txt"]}))
    assert calls == {"extract": 3, "merge": 1}             # 3 parallel branches, merged once
    assert {i.group for i in out["digest"]} == {"a.txt", "b.txt", "c.txt"}   # reducer kept every branch's items

    calls.update(extract=0, merge=0)
    out = asyncio.run(g.ainvoke({"chats": ["empty1.txt", "empty2.txt"]}))
    assert calls["merge"] == 0 and out["digest"] == []      # routed around the merge call
