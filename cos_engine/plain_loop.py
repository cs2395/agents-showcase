"""A small, framework-free tool-calling loop for asking the chat."""
from __future__ import annotations

import json
import os

from .llm import MODEL
from .retrieval import ChatIndex

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_chat",
            "description": "Search the WhatsApp chat for messages relevant to a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "default": 6},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final cited answer, or exactly 'Not in the chat'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["answer", "sources"],
            },
        },
    },
]

SYSTEM = """Answer the CEO's question using only messages returned by search_chat.
Search before answering. Cite every fact as msg#N and include those ids in sources.
If the chat does not answer the question, submit exactly 'Not in the chat'.
Keep amounts, dates and names exactly as written. Use 1-3 sentences."""


def _arguments(tool_call) -> dict:
    try:
        value = json.loads(tool_call.function.arguments or "{}")
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def ask_plain(question: str, index: ChatIndex, llm_client, tenant: str | None,
              max_steps: int = 4) -> dict:
    """Run raw OpenAI-compatible tool calls until submit_answer or max_steps."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    found_sources: list[str] = []

    for _ in range(max_steps):
        response = llm_client.chat.completions.create(
            model=MODEL,
            temperature=0,
            max_tokens=8000,
            messages=messages,
            tools=TOOLS,
            extra_body={"provider": {"data_collection": "deny"},
                        "reasoning": {"enabled": os.getenv("COS_REASONING", "0") == "1"}},
        )
        message = response.choices[0].message
        messages.append(message)

        for tool_call in message.tool_calls or []:
            args = _arguments(tool_call)
            if tool_call.function.name == "search_chat":
                hits = index.search(str(args.get("query", "")),
                                    k=int(args.get("k", 6)), tenant=tenant)
                found_sources.extend(h.id for h in hits if h.id not in found_sources)
                content = "\n".join(
                    f"{h.id} [{h.ts[:10]}] {h.who} "
                    f"({'our side' if h.side == 'owner' else 'other side'}): {h.text}"
                    for h in sorted(hits, key=lambda hit: hit.n)
                ) or "No matching messages."
            elif tool_call.function.name == "submit_answer":
                return {
                    "question": question,
                    "answer": str(args.get("answer", "Not in the chat")),
                    # guardrail: keep only ids that search_chat actually returned
                    "sources": [str(s) for s in args.get("sources", []) if str(s) in found_sources],
                }
            else:
                content = f"Unknown tool: {tool_call.function.name}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": content,
            })

    return {"question": question, "answer": "Not in the chat", "sources": found_sources}
