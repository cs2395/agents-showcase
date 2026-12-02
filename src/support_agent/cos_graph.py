"""The same CoS fan-out / fan-in flow as cos.run_parallel, built as a LangGraph StateGraph.

Graph:  START --(Send per chat)--> extract (x N, parallel) --> collect --route--> merge --> END
                                                                         \\--(no items)--> empty --> END
- State is explicit and typed (CoSState). Each extract node returns {"found": [...]}; the
  `operator.add` reducer concatenates the parallel results instead of overwriting them.
- Routing: a conditional edge skips the merge call when every chat is already settled.
"""
from __future__ import annotations

import operator
import time
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .cos import EXTRACT, MERGE, OWNER, TEAM, Items, OpenItem, _agent, _run, numbered


class CoSState(TypedDict, total=False):
    chats: list[str]                                   # input: chat file paths
    found: Annotated[list[OpenItem], operator.add]     # fan-in: each extractor appends here
    usage: Annotated[list[tuple[int, int]], operator.add]
    digest: list[OpenItem]                             # output: merged items


class ChatTask(TypedDict):
    chat: str


def fan_out(state: CoSState) -> list[Send]:
    return [Send("extract", {"chat": c}) for c in state["chats"]]   # one parallel branch per chat


async def extract(task: ChatTask) -> dict:
    items, u = await _run(_agent("CoS extractor", EXTRACT.format(owner=OWNER, team=TEAM)), numbered(Path(task["chat"])))
    return {"found": items.items, "usage": [u]}


def route(state: CoSState) -> str:
    return "merge" if state.get("found") else "empty"


async def merge(state: CoSState) -> dict:
    merged, u = await _run(_agent("CoS merger", MERGE), Items(items=state["found"]).model_dump_json())
    return {"digest": merged.items, "usage": [u]}


def build_graph():
    g = StateGraph(CoSState)
    g.add_node("extract", extract)
    g.add_node("merge", merge)
    g.add_node("empty", lambda s: {"digest": []})
    g.add_conditional_edges(START, fan_out, ["extract"])
    g.add_node("collect", lambda s: {})   # barrier: runs once, after every parallel extract has finished
    g.add_edge("extract", "collect")
    g.add_conditional_edges("collect", route, {"merge": "merge", "empty": "empty"})
    g.add_edge("merge", END)
    g.add_edge("empty", END)
    return g.compile()


GRAPH = build_graph()


async def run_graph(chats: list[Path]) -> dict:
    t0 = time.time()
    out = await GRAPH.ainvoke({"chats": [str(c) for c in chats]})
    toks = out.get("usage", [])
    return {"items": out["digest"], "seconds": round(time.time() - t0, 1), "input_tokens": sum(t[0] for t in toks),
            "output_tokens": sum(t[1] for t in toks), "agent_calls": len(toks)}
