""""Ask the chat": the CEO asks a question in plain words; the CoS answers ONLY from retrieved messages
and cites each fact as msg#N. If the messages don't say, it answers "Not in the chat"."""
from __future__ import annotations

import re

from pydantic import ValidationError

from .chat import Message
from .retrieval import ChatIndex
from .schemas import AskAnswer

ANSWER = """You are a Chief of Staff answering the CEO ({owner}) about one WhatsApp group.
Use ONLY the messages below. Cite every fact with its message number like (msg#123).
"We/us" = the people marked (our side). Whoever is ASKED to deliver something owes it: if the other side asked us for an
invoice, we owe the invoice. Never reverse this.
If the messages do not answer the question, reply exactly: Not in the chat.
Keep amounts, dates and names exactly as written. 1-3 sentences."""


def answer(question: str, index: ChatIndex, llm, owner: str = "the CEO", tenant: str | None = None,
           k: int = 6, reranker=None) -> dict:
    hits: list[Message] = index.search(question, k=k, tenant=tenant, reranker=reranker)
    ctx = "\n".join(f"{h.n}. [{h.ts[:10]}] {h.who} ({'our side' if h.side == 'owner' else 'other side'}): {h.text}"
                    for h in sorted(hits, key=lambda m: m.n))
    prompt = f"Question: {question}\n\nMessages:\n{ctx}"
    retrieved = {h.id for h in hits}
    for _ in range(2):  # initial answer plus one retry for missing/invalid grounding
        text = llm.chat(ANSWER.format(owner=owner), prompt, 400).strip()
        sources = re.findall(r"msg#\d+", text) if text != "Not in the chat" else []
        try:
            candidate = AskAnswer(question=question, answer=text, sources=sources)
        except ValidationError:
            continue
        if candidate.answer == "Not in the chat" or any(s in retrieved for s in candidate.sources):
            return candidate.model_dump()
    return {"question": question, "answer": "Not in the chat", "sources": []}
