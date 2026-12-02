"""LLM reranker: re-orders the top-N retrieved passages by how well each answers the query.

A cross-encoder model is the usual choice; here a small LLM reads the query and all candidates
together (listwise) and returns their order. One cheap call per query, no extra model hosting.
"""
from __future__ import annotations

import json
import os
import re

from openai import OpenAI

RERANK_MODEL = os.getenv("RERANK_MODEL", "deepseek/deepseek-v4-flash")

PROMPT = """Rank the help-center passages by how directly they answer the customer's question.
Question: {query}

Passages:
{passages}

Return ONLY a JSON list of the passage numbers, best first, e.g. [3, 0, 7]. Include every number once."""


class LLMReranker:
    def __init__(self, model: str = RERANK_MODEL):
        self.model = model
        self.client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                             api_key=os.environ["OPENROUTER_API_KEY"])
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def rerank(self, query: str, docs: list[str]) -> list[int]:
        """Return a permutation of range(len(docs)), best first. Falls back to the input order on bad output."""
        listing = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs))
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=200,
            messages=[{"role": "user", "content": PROMPT.format(query=query, passages=listing)}])
        self.usage["calls"] += 1
        if resp.usage:
            self.usage["input_tokens"] += resp.usage.prompt_tokens
            self.usage["output_tokens"] += resp.usage.completion_tokens
        m = re.search(r"\[[\d,\s]*\]", resp.choices[0].message.content or "")
        order = [i for i in json.loads(m.group(0)) if 0 <= i < len(docs)] if m else []
        order = list(dict.fromkeys(order))
        return order + [i for i in range(len(docs)) if i not in order]
