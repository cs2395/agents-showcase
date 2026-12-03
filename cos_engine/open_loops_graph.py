"""Parallel open-loops for the CoS agent, built as a LangGraph StateGraph.

Graph:
  START --Send x3--> read (3 specialist readers in parallel) --> gather
        --Send xN--> check (one closure check per candidate, in parallel, each with hybrid retrieval) --> finish
        --> edit (one editor/critic agent with the whole chat) --> END

- Specialist readers: one per heading (owner owes / others owe / to-dos + unanswered). A narrow job per agent
  fixes the main single-pass failure on this chat: flipping who owes whom.
- Closure check = RAG step: for each candidate, hybrid search pulls the LATER messages most related to it
  (after=source msg) plus the last messages of the chat; an LLM decides open vs closed and cites the closing msg.
- State: `candidates` and `checked` use the operator.add reducer, so parallel branches append instead of overwrite.
- finish: drops closed items and de-duplicates (word overlap >= 0.6), deterministic and free.
- edit: a critic agent reads the whole chat + the surviving list, drops items that later events made stale
  or superseded, and adds the end-of-chat deal state if missing (generator -> critic pattern).
"""
from __future__ import annotations

import asyncio
import logging
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import ValidationError

from .chat import Message, transcript
from .retrieval import ChatIndex
from .schemas import OpenLoopItem
from .scoring import overlap

logger = logging.getLogger(__name__)

COMMON = """You are a Chief of Staff reading one WhatsApp group for the CEO. Today is {today}.
"You" = the owner's side ONLY: {owner_side}. Everyone else is the other side ({other_side}).
Messages are numbered. Return ONLY JSON: {{"items": [{{"who": "...", "what": "one plain line, keep amounts/dates exactly", "quote": "<=12 words copied from the message", "source_msg": <number>}}]}}
List only items still open at the END of the chat. If an item was answered, delivered or confirmed later, leave it out.
A promise ("will send", "give me till EOD") does not close an item; only delivery or an answer does."""

READERS = {
    "WAITING ON YOU": "Your ONLY job: things the OTHER side asked the owner's side for (a price, a date, a document, an answer) that nobody on the owner's side ever delivered. Count a question asked again later as one item.",
    "WAITING ON OTHERS": "Your ONLY job: things the owner's side asked the OTHER side for (approve, pay, confirm, answer, decide) that the other side never delivered, plus the other side's last unfinished commitment. Whoever is asked owes it.",
    "TO-DOS": "Your ONLY job: (a) the owner's own next action implied by where the deal stands at the end (e.g. a follow-up once something is clear), and (b) questions to the whole group that nobody answered. Put (b) items' who as 'the team' and start what with 'No answer:'.",
}

CHECK = """You decide if one open-loop item is still open at the end of a WhatsApp chat. "You" = {owner_side}.
Item ({bucket}): {who}: {what} (from msg#{source})
Later messages most related to it, and the last messages of the chat:
{ctx}
It is CLOSED only if a later message delivers it, answers it, or confirms it done. Promises and reminders do not close it.
Return ONLY JSON: {{"status": "open" | "closed", "closed_by": <msg number or null>}}"""


EDIT = """You are the editor of a CEO's open-loops list for one WhatsApp group. "You" = {owner_side}. Today is {today}.
Below: the whole chat, then a draft list from other agents (numbered).
1. DROP an item if a later message delivered, answered or confirmed it, OR later events made it stale (superseded by a newer
   version of the same ask, e.g. an older invoice/artwork/sample request replaced by a newer one). Keep only the NEWEST form of a recurring ask.
2. KEEP asks that were repeated and never delivered, however old (e.g. a price that was never given). Never drop a money item
   (payment, deposit, price) unless a later message confirms it was paid or the price was given.
3. ALWAYS ADD these 2 items unless already in the draft: (a) WAITING ON OTHERS: what the other side must do next according to the
   LAST few messages (the live state of the deal), and (b) TO-DOS: the owner's own follow-up action and when.
Most drafts have many stale items; a good final list has 4-8 items.
Buckets: WAITING ON YOU (owner's side owes), WAITING ON OTHERS (other side owes), TO-DOS (owner's own next actions), NOBODY ANSWERED.
Decide EVERY draft number. Return ONLY JSON:
{{"decisions": [{{"n": 1, "keep": false, "why": "closed at msg#130"}}, ...], "add": [{{"bucket": "...", "who": "...", "what": "...", "quote": "<=12 words", "source_msg": <n>}}]}}"""


def _validated_items(items, bucket: str | None = None) -> list[dict]:
    valid: list[dict] = []
    dropped = 0
    for item in items:
        if not isinstance(item, dict):
            dropped += 1
            continue
        data = {**item, "bucket": bucket} if bucket is not None else item
        try:
            valid.append(OpenLoopItem.model_validate(data).model_dump())
        except ValidationError:
            dropped += 1
    if dropped:
        logger.warning("Dropped %d invalid open-loop items", dropped)
    return valid


class OpenLoopsState(TypedDict, total=False):
    candidates: Annotated[list[dict], operator.add]   # fan-in from the 3 readers
    checked: Annotated[list[dict], operator.add]      # fan-in from the closure checks
    draft: list[dict]
    digest: list[dict]


def build_graph(msgs: list[Message], index: ChatIndex, llm, owner_side: str, other_side: str, today: str):
    chat = transcript(msgs)
    by_n = {m.n: m for m in msgs}
    tail = msgs[-6:]

    async def read(task: dict) -> dict:
        system = COMMON.format(today=today, owner_side=owner_side, other_side=other_side) + "\n" + READERS[task["bucket"]]
        out = await asyncio.to_thread(llm.json, system, chat, 3000)
        items = (out or {}).get("items", []) if isinstance(out, dict) else []
        return {"candidates": _validated_items(items, task["bucket"])}

    def fan_out_check(state: OpenLoopsState) -> list[Send]:
        return [Send("check", c) for c in state.get("candidates", [])] or [Send("check", {"skip": True})]

    async def check(item: dict) -> dict:
        if item.get("skip"):
            return {"checked": []}
        src = int(item.get("source_msg") or 0)
        later = index.search(f"{item['what']} {item.get('quote', '')}", k=6, after=src)
        ctx_msgs = sorted({m.n: m for m in later + tail}.values(), key=lambda m: m.n)
        ctx = "\n".join(m.line() for m in ctx_msgs)
        prompt = CHECK.format(owner_side=owner_side, bucket=item["bucket"], who=item.get("who", ""),
                              what=item["what"], source=src, ctx=ctx)
        verdict = await asyncio.to_thread(llm.json, "Reply with JSON only.", prompt, 200)
        status = (verdict or {}).get("status", "open") if isinstance(verdict, dict) else "open"
        return {"checked": [{**item, "status": status, "closed_by": (verdict or {}).get("closed_by") if isinstance(verdict, dict) else None,
                             "grounded": src in by_n}]}

    def finish(state: OpenLoopsState) -> dict:
        kept: list[dict] = []
        for it in sorted(state.get("checked", []), key=lambda i: int(i.get("source_msg") or 0)):
            if it["status"] == "closed":
                continue
            if any(k["bucket"] == it["bucket"] and overlap(k["what"], it["what"]) >= 0.6 for k in kept):
                continue
            kept.append(it)
        return {"draft": kept}

    async def edit(state: OpenLoopsState) -> dict:
        draft = state.get("draft", [])
        listing = "\n".join(f"{i}. [{d['bucket']}] {d.get('who', '')}: {d['what']} (msg#{d.get('source_msg')})"
                             for i, d in enumerate(draft, 1))
        out = await asyncio.to_thread(llm.json, EDIT.format(owner_side=owner_side, today=today),
                                      f"CHAT:\n{chat}\n\nDRAFT LIST:\n{listing}", 3000)
        if not isinstance(out, dict):
            return {"digest": draft}                 # editor failed: fall back to the checked draft
        keep_n = {d.get("n") for d in out.get("decisions", []) if isinstance(d, dict) and d.get("keep") is True}
        keep = [d for i, d in enumerate(draft, 1) if i in keep_n]
        add = _validated_items(out.get("add", []))[:2]
        final: list[dict] = []
        for it in keep + add:                         # de-duplicate again after the editor's additions
            if not any(k["bucket"] == it["bucket"] and overlap(k["what"], it["what"]) >= 0.6 for k in final):
                final.append(it)
        return {"digest": final}

    g = StateGraph(OpenLoopsState)
    g.add_node("read", read)
    g.add_node("gather", lambda s: {})            # barrier: runs once after all readers finish
    g.add_node("check", check)
    g.add_node("finish", finish)
    g.add_node("edit", edit)
    g.add_conditional_edges(START, lambda s: [Send("read", {"bucket": b}) for b in READERS], ["read"])
    g.add_edge("read", "gather")
    g.add_conditional_edges("gather", fan_out_check, ["check"])
    g.add_edge("check", "finish")
    g.add_edge("finish", "edit")
    g.add_edge("edit", END)
    return g.compile()


async def run_open_loops(msgs, index, llm, owner_side, other_side, today) -> dict:
    t0 = time.time()
    graph = build_graph(msgs, index, llm, owner_side, other_side, today)
    out = await graph.ainvoke({})
    return {"digest": out.get("digest", []), "draft": len(out.get("draft", [])), "candidates": len(out.get("candidates", [])),
            "closed_by_check": sum(1 for c in out.get("checked", []) if c["status"] == "closed"),
            "seconds": round(time.time() - t0, 1)}


def as_scored_items(digest: list[dict]) -> list[dict]:
    """Validate and shape the digest for scoring.score()."""
    return [{"bucket": d["bucket"], "text": " ".join(filter(None, [d.get("who"), d["what"], d.get("quote")])),
             "what": d["what"], "quote": d.get("quote", "")} for d in _validated_items(digest)]
