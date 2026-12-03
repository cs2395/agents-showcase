"""A2A (Agent2Agent protocol) link: the docs agent is served as an A2A agent; the CoS agent calls it.

- Server: publishes an Agent Card at /.well-known/agent-card.json (name, skills, endpoint) and
  answers JSON-RPC `SendMessage` calls at /a2a by running the cited-answer docs agent.
- Client: `ask_docs_agent(question, base_url)` discovers the card, then sends the question as an A2A message.
Why A2A and not a function call: the two agents can live in different services or teams; the card is
the contract, so the caller needs no import of the other agent's code.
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
        name="Lumaroo docs agent",
        description="Answers customer questions from the Lumaroo help center, with cited passages; escalates when the docs do not cover it.",
        version="1.0.0",
        supported_interfaces=[AgentInterface(url=f"{base_url}/a2a", protocol_binding="JSONRPC", protocol_version=PROTOCOL_VERSION_CURRENT)],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[AgentSkill(id="answer_help_question", name="Answer a help-center question",
                           description="Cited answer (passage ids + quotes) or an escalation with a reason.",
                           tags=["support", "rag", "citations"], examples=["Can we get a refund on an annual plan?"])],
    )


async def docs_agent_answer(question: str) -> str:
    """Default skill: run the real docs agent and return its JSON answer."""
    from .agent import answer_ticket
    from .schemas import Ticket
    ans, _ = await answer_ticket(Ticket(id="A2A", subject="Question from CoS agent", body=question))
    return ans.model_dump_json()


class DocsAgentExecutor(AgentExecutor):
    def __init__(self, answer: AnswerFn = docs_agent_answer):
        self.answer = answer

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        reply = await self.answer(get_message_text(context.message))
        await event_queue.enqueue_event(new_text_message(reply, context_id=context.context_id, task_id=context.task_id))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("answers are short; nothing to cancel")


def build_app(base_url: str, answer: AnswerFn = docs_agent_answer) -> Starlette:
    card = agent_card(base_url)
    handler = DefaultRequestHandler(agent_executor=DocsAgentExecutor(answer), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, "/a2a"))


async def ask_docs_agent(question: str, base_url: str) -> str:
    """CoS side: discover the docs agent's card, send the question as an A2A message, return the reply text."""
    # LLM answers take several seconds; httpx's default 5s timeout is too short
    client = await create_client(base_url, ClientConfig(streaming=False, httpx_client=httpx.AsyncClient(timeout=60)))
    msg = new_text_message(question, role=Role.ROLE_USER)
    reply = ""
    async for event in client.send_message(SendMessageRequest(message=msg)):
        if event.HasField("message"):
            reply += get_message_text(event.message)
        elif event.HasField("task"):
            for m in event.task.history:
                if m.role == Role.ROLE_AGENT:
                    reply += get_message_text(m)
    return reply
