"""Chief of Staff (CoS) open items: one extraction agent per WhatsApp group, run in parallel, then a merge agent.

Compare with run_single(): one agent reads every group at once.
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Literal

from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, Runner, StopAtTools, function_tool, set_tracing_disabled

set_tracing_disabled(True)
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .tracing import Tracer

Bucket = Literal["WAITING ON YOU", "WAITING ON OTHERS", "NOBODY ANSWERED"]


class OpenItem(BaseModel):
    bucket: Bucket
    who: str = Field(description="The other person/company involved")
    what: str = Field(description="One line, plain words, keep amounts and dates exactly")
    group: str = Field(description="Group file name the item came from")
    source_msgs: list[int] = Field(description="Message numbers the item is based on")


class Items(BaseModel):
    items: list[OpenItem]


@function_tool
def submit_items(result: Items) -> str:
    """Submit the open items. Call exactly once."""
    return result.model_dump_json()


EXTRACT = """You are a Chief of Staff reading ONE WhatsApp group for the CEO, {owner}. People on the CEO's side: {team}.
Find items that are STILL OPEN at the end of the chat:
- WAITING ON YOU: someone asked the CEO's side for something and it has not been delivered or answered later.
- WAITING ON OTHERS: the CEO's side asked for something, or someone promised it, and it has not arrived later.
- NOBODY ANSWERED: a question to the whole group that nobody answered.
An item is CLOSED if a later message answers it, delivers it, or confirms it. Do not list closed items.
A promise to do something ("will send", "I'll get them") does not close an item; only delivery does.
Cite message numbers. Call submit_items once."""

MERGE = """You merge open items from several WhatsApp groups into one digest for the CEO.
Remove duplicates (same ask in the same group), keep every distinct item, keep wording, amounts and dates exactly.
Order: WAITING ON YOU first, then WAITING ON OTHERS, then NOBODY ANSWERED; inside each, items with a deadline or money first.
Call submit_items once with the merged list."""


def _model():
    client = AsyncOpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                         api_key=os.environ["OPENROUTER_API_KEY"])
    return OpenAIChatCompletionsModel(model=os.getenv("COS_MODEL", "deepseek/deepseek-v4-flash"), openai_client=client)


def _agent(name: str, instructions: str) -> Agent:
    return Agent(name=name, instructions=instructions, tools=[submit_items],
                 tool_use_behavior=StopAtTools(stop_at_tool_names=["submit_items"]),
                 model=_model(), reset_tool_choice=False,
                 model_settings=ModelSettings(temperature=0, include_usage=True, tool_choice="required"))


def numbered(path: Path) -> str:
    lines = Path(path).read_text().splitlines()
    return f"GROUP {Path(path).name}\n" + "\n".join(f"{i}. {l}" for i, l in enumerate(lines, 1))


async def _run(agent: Agent, text: str):
    r = await Runner.run(agent, text, max_turns=4, hooks=Tracer("cos"))
    u = r.context_wrapper.usage
    return Items.model_validate_json(r.final_output), (u.input_tokens, u.output_tokens)


OWNER, TEAM = "Priya (Oakline CEO)", "Priya (Oakline CEO), Ana (Oakline Ops)"


async def run_parallel(chats: list[Path]) -> dict:
    t0 = time.time()
    ex = _agent("CoS extractor", EXTRACT.format(owner=OWNER, team=TEAM))
    per_group = await asyncio.gather(*(_run(ex, numbered(c)) for c in chats))   # all groups at once
    t_extract = time.time() - t0
    found = [i for items, _ in per_group for i in items.items]
    merged, mu = await _run(_agent("CoS merger", MERGE), Items(items=found).model_dump_json())
    toks = [u for _, u in per_group] + [mu]
    return {"items": merged.items, "seconds": round(time.time() - t0, 1), "extract_seconds": round(t_extract, 1),
            "input_tokens": sum(t[0] for t in toks), "output_tokens": sum(t[1] for t in toks), "agent_calls": len(chats) + 1}


async def run_single(chats: list[Path]) -> dict:
    t0 = time.time()
    items, (i, o) = await _run(_agent("CoS single", EXTRACT.format(owner=OWNER, team=TEAM).replace("ONE WhatsApp group", "several WhatsApp groups")),
                               "\n\n".join(numbered(c) for c in chats))
    return {"items": items.items, "seconds": round(time.time() - t0, 1), "input_tokens": i, "output_tokens": o, "agent_calls": 1}
