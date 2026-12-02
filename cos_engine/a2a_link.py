"""A2A (Agent2Agent protocol) link: the CoS "Ask the chat" agent is served as an A2A agent, and the
Hermes Meeting Prep agent calls it to brief the CEO before a meeting.

- Server (CoS side): publishes an Agent Card at /.well-known/agent-card.json (name, skills, endpoint) and answers
  JSON-RPC SendMessage calls at /a2a with a cited answer from the chat history.
- Client (Meeting Prep side): meeting_prep_brief() discovers the card, asks the CoS agent a few questions over A2A,
  then writes a one-page brief that cites msg#N for every fact.
Why A2A and not a function call: the two agents run as separate services (separate Hermes installs per agent);
the Agent Card is the contract, so Meeting Prep needs no import of the CoS code or access to the raw chat.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_message_text, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Role, SendMessageRequest
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT
from starlette.applications import Starlette

AnswerFn = Callable[[str], Awaitable[str]]


def agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="Chief of Staff - Ask the chat",
        description="Answers questions about the CEO's WhatsApp work chats, citing the exact messages (msg#N). Says 'Not in the chat' when it is not there.",
        version="1.0.0",
        supported_interfaces=[AgentInterface(url=f"{base_url}/a2a", protocol_binding="JSONRPC", protocol_version=PROTOCOL_VERSION_CURRENT)],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[AgentSkill(id="ask_the_chat", name="Ask the chat",
                           description="Cited answer from the chat history (hybrid search + LLM reranker).",
                           tags=["chief-of-staff", "rag", "citations"], examples=["What is still open with this customer?"])],
    )


class AskTheChatExecutor(AgentExecutor):
    def __init__(self, answer: AnswerFn):
        self.answer = answer

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        reply = await self.answer(get_message_text(context.message))
        await event_queue.enqueue_event(new_text_message(reply, context_id=context.context_id, task_id=context.task_id))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("answers are short; nothing to cancel")


def build_app(base_url: str, answer: AnswerFn) -> Starlette:
    card = agent_card(base_url)
    handler = DefaultRequestHandler(agent_executor=AskTheChatExecutor(answer), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, "/a2a"))


async def ask_cos_agent(question: str, base_url: str) -> str:
    """Meeting Prep side: discover the CoS agent's card, send one question as an A2A message, return the reply text."""
    client = await create_client(base_url, ClientConfig(streaming=False, httpx_client=httpx.AsyncClient(timeout=60)))
    reply = ""
    async for event in client.send_message(SendMessageRequest(message=new_text_message(question, role=Role.ROLE_USER))):
        if event.HasField("message"):
            reply += get_message_text(event.message)
        elif event.HasField("task"):
            reply += "".join(get_message_text(m) for m in event.task.history if m.role == Role.ROLE_AGENT)
    return reply


BRIEF_QUESTIONS = [
    "What is {person} still waiting on from us?",
    "What are we still waiting on from {person}, including any money owed?",
    "What did {person} say most recently about the order and timing?",
]

BRIEF = """You are a Meeting Prep agent for a busy executive. AI is for reasoning, never for facts:
every fact below comes from the Chief of Staff agent's cited answers (msg#N). Keep the msg# citations.
Write a short brief for: {meeting}
Sections: 1) Where things stand (2 lines) 2) They owe us 3) We owe them 4) Talking points (3) 5) Questions to ask (2).
Direction check (most common mistake): whoever is ASKED to deliver something owes it. If {person} asked us for X, X goes under
"We owe them"; if we asked {person} for X, it goes under "They owe us". Never list the same item under both.
Plain text, under 18 lines. If a fact is not in the answers, leave it out."""


async def meeting_prep_brief(person: str, meeting: str, base_url: str, llm) -> dict:
    """Meeting Prep agent: ask the CoS agent over A2A, then write the brief from its cited answers only."""
    qa = []
    for q in BRIEF_QUESTIONS:
        q = q.format(person=person)
        qa.append({"q": q, "a": await ask_cos_agent(q, base_url)})
    notes = "\n\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in qa)
    import asyncio
    brief = await asyncio.to_thread(llm.chat, BRIEF.format(meeting=meeting, person=person), notes, 900)
    return {"qa": qa, "brief": brief.strip()}
