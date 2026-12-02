"""Tracing: one JSON line per AI call (agent, model, tokens, seconds, cost, tools called).

Usage: Runner.run(agent, text, hooks=Tracer("docs-eval"))  then  python -m support_agent.trace_report traces/*.jsonl
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from agents import RunHooks

# USD per 1M tokens (input, output). OpenRouter list prices as configured; edit when they change.
PRICES = {"deepseek/deepseek-v4-flash": (0.09, 0.18), "deepseek/deepseek-v4-pro": (0.30, 1.20)}
TRACE_DIR = Path(os.getenv("TRACE_DIR", Path(__file__).resolve().parents[2] / "traces"))


class Tracer(RunHooks):
    def __init__(self, label: str, run_id: str = ""):
        self.label, self.run_id = label, run_id
        self._t0: dict[int, float] = {}
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = TRACE_DIR / f"{label}.jsonl"

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self._t0[id(context)] = time.time()

    async def on_llm_end(self, context, agent, response):
        secs = time.time() - self._t0.pop(id(context), time.time())
        model = getattr(agent.model, "model", str(agent.model))
        u = response.usage
        p_in, p_out = PRICES.get(model, (0.0, 0.0))
        tools = [getattr(o, "name", None) for o in response.output if getattr(o, "type", "") == "function_call"]
        row = {"ts": round(time.time(), 3), "label": self.label, "run_id": self.run_id, "agent": agent.name,
               "model": model, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
               "seconds": round(secs, 2), "cost_usd": round((u.input_tokens * p_in + u.output_tokens * p_out) / 1e6, 6),
               "tools_called": [t for t in tools if t]}
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
