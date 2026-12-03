"""Hybrid search over chat messages: BM25 keywords + dense embeddings, fused with Reciprocal Rank Fusion,
optionally re-ordered by an LLM reranker.

- BM25 (Okapi BM25): keyword ranking; good at exact names, amounts, tracking numbers.
- Dense vectors (cosine similarity): meaning ranking; finds "money still owed" for "balance deposit".
- RRF: score = sum over rankers of 1 / (60 + rank). Mixes rankings without normalising scores.
- Tenant filter runs on the candidate list BEFORE top-k, so another customer's message can never be returned.
- after=N limits results to messages after msg#N (used to check whether a later message closed an item).
"""
from __future__ import annotations

import json
import re

from rank_bm25 import BM25Okapi

from .chat import Message
from .embeddings import Embedder, cosine

RRF_K = 60
_WORD = re.compile(r"[a-z0-9$%.]+")
_STOP = {"the", "a", "an", "to", "of", "and", "or", "is", "are", "i", "my", "we", "our", "you", "your", "can", "do",
         "does", "how", "what", "in", "on", "for", "it", "be", "with", "if", "at", "this", "that", "did", "has", "was"}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 3 and w[-1] == w[-2] else w


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in (w.strip(".") for w in _WORD.findall(text.lower())) if w and w not in _STOP]


def doc_text(msgs: list[Message], i: int) -> str:
    """A short reply ("Yes", "3 weeks sir") only makes sense with the message before it, so search sees both."""
    prev = msgs[i - 1].text if i > 0 else ""
    return f"{msgs[i].who}: {msgs[i].text}\n(reply to: {prev[:200]})"


class ChatIndex:
    def __init__(self, msgs: list[Message], embedder: Embedder | None = None, use_vectors: bool = True):
        self.msgs = msgs
        self._docs = [doc_text(msgs, i) for i in range(len(msgs))]
        self._bm25 = BM25Okapi([tokenize(d) or ["_"] for d in self._docs])
        self.embedder = embedder if (embedder or not use_vectors) else Embedder()
        self._vecs = self.embedder.embed(self._docs) if self.embedder else None

    def rank_bm25(self, q: str) -> list[int]:
        s = self._bm25.get_scores(tokenize(q))
        return [i for i in sorted(range(len(s)), key=lambda i: s[i], reverse=True) if s[i] > 0]

    def rank_vector(self, q: str) -> list[int]:
        qv = self.embedder.embed([q])[0]
        sims = [cosine(qv, v) for v in self._vecs]
        return sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)

    def ranked(self, q: str, mode: str = "hybrid") -> list[int]:
        if mode == "bm25" or self._vecs is None:
            return self.rank_bm25(q)
        if mode == "vector":
            return self.rank_vector(q)
        fused: dict[int, float] = {}
        for ranking in (self.rank_bm25(q), self.rank_vector(q)):
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def search(self, q: str, k: int = 5, mode: str = "hybrid", tenant: str | None = None,
               after: int | None = None, reranker=None, pool: int = 10) -> list[Message]:
        order = [i for i in self.ranked(q, mode)
                 if (tenant is None or self.msgs[i].tenant == tenant) and (after is None or self.msgs[i].n > after)]
        if reranker is not None:
            top = order[:pool]
            order = [top[j] for j in reranker.rerank(q, [self._docs[i] for i in top])] + order[pool:]
        return [self.msgs[i] for i in order[:k]]


RERANK = """Rank the WhatsApp messages by how directly they answer the question.
Question: {q}

Messages:
{docs}

Return ONLY a JSON list of the message numbers in brackets, best first, e.g. [3, 0, 7]. Include every number once."""


class LLMReranker:
    """Listwise reranker: one cheap LLM call reads the question and the top-N candidates together."""

    def __init__(self, llm):
        self.llm = llm

    def rerank(self, q: str, docs: list[str]) -> list[int]:
        listing = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs))
        order = self.llm.json("You rank search results. Reply with JSON only.", RERANK.format(q=q, docs=listing), 200)
        order = [i for i in (order if isinstance(order, list) else []) if isinstance(i, int) and 0 <= i < len(docs)]
        order = list(dict.fromkeys(order))
        return order + [i for i in range(len(docs)) if i not in order]
