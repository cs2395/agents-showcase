"""MCP access to the CoS: cited chat answers and cached open loops, isolated by tenant."""
from __future__ import annotations

import json
import os
from pathlib import Path

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

from .ask import answer
from .chat import load_history
from .llm import LLM
from .open_loops_graph import as_scored_items
from .retrieval import ChatIndex

mcp = FastMCP("Velo CoS")
_index: ChatIndex | None = None
_llm: LLM | None = None


def _get_index() -> ChatIndex:
    """Build the chat index on first use, using the same env inputs as the evals."""
    global _index
    if _index is None:
        _index = ChatIndex(load_history())
    return _index


def _get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm


def _tenant_error(tenant: str) -> dict | None:
    if not tenant:
        return {"error": "tenant is required"}
    if tenant != os.getenv("COS_TENANT"):
        return {"error": "tenant does not match the configured CoS tenant"}
    return None


@mcp.tool()
def ask_the_chat(question: str, tenant: str) -> dict:
    """Answer a question from this tenant's chat, with msg#N citations."""
    if error := _tenant_error(tenant):
        return error
    return answer(question, _get_index(), _get_llm(), tenant=tenant)


@mcp.tool()
def list_open_loops(tenant: str) -> dict | list[dict]:
    """Return scored open-loop items from COS_OPEN_LOOPS_CACHE; never runs the graph."""
    if error := _tenant_error(tenant):
        return error
    cache = os.getenv("COS_OPEN_LOOPS_CACHE")
    if not cache:
        return {"error": "COS_OPEN_LOOPS_CACHE is not configured"}
    try:
        cached = json.loads(Path(cache).read_text())
        digest = cached["digest"] if isinstance(cached, dict) else cached
        return as_scored_items(digest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"error": f"could not read cached open loops: {exc}"}


if __name__ == "__main__":
    mcp.run()
