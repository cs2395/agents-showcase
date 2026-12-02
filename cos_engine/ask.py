""""Ask the chat": the CEO asks a question in plain words; the CoS answers ONLY from retrieved messages
and cites each fact as msg#N. If the messages don't say, it answers "Not in the chat"."""
from __future__ import annotations

from .chat import Message
from .retrieval import ChatIndex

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
    text = llm.chat(ANSWER.format(owner=owner), f"Question: {question}\n\nMessages:\n{ctx}", 400).strip()
    return {"question": question, "answer": text, "sources": [h.id for h in hits]}
