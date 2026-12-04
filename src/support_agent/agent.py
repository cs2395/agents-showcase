"""The support agent: OpenAI Agents SDK, any OpenAI-compatible model (default: DeepSeek via OpenRouter)."""
from __future__ import annotations

import os
from pathlib import Path

from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, RunContextWrapper, Runner, StopAtTools, function_tool, set_tracing_disabled
from openai import AsyncOpenAI

from .retrieval import HELP_DIR, HelpCenterIndex, load_passages
from .schemas import SupportAnswer, Ticket
from .tracing import Tracer

DEFAULT_MODEL = os.getenv("SUPPORT_AGENT_MODEL", "deepseek/deepseek-v4-flash")
# Which knowledge base the agent answers from. "wellness" = Customer Support Agent - Wellness Products (default);
# "lumaroo" = the earlier scheduling-app help center, kept so earlier eval results stay reproducible.
KNOWLEDGE_BASES = {
    "wellness": {"dir": HELP_DIR.parent / "knowledge_base" / "wellness",
                 "who": "Brightroot Wellness, a maker of functional drinks, hydration powders and supplements that also does custom formulas and private label for other brands",
                 "staff_only": "custom pricing quotes, exclusive or distribution deals, refund exceptions, press or speaking requests, side effects or other health reports"},
    "lumaroo": {"dir": HELP_DIR, "who": "Lumaroo, a scheduling app",
                "staff_only": "refund exceptions, account ownership changes, legal or compliance terms"},
}
KB = os.getenv("SUPPORT_KB", "wellness")
if os.getenv("SUPPORT_KB_DIR"):  # any other knowledge base folder, e.g. a customer's private docs kept outside this repo
    KNOWLEDGE_BASES[KB] = {**KNOWLEDGE_BASES.get(KB, KNOWLEDGE_BASES["wellness"]), "dir": Path(os.environ["SUPPORT_KB_DIR"]),
                           "who": os.getenv("SUPPORT_KB_WHO", KNOWLEDGE_BASES["wellness"]["who"])}
INDEX = HelpCenterIndex(load_passages(KNOWLEDGE_BASES[KB]["dir"]))

INSTRUCTIONS = f"""You are the customer support agent for {KNOWLEDGE_BASES[KB]["who"]}.
Answer ONLY from the help center. Call search_help_center first. Search at most 3 times in total; if 3 searches do not answer it, stop searching and escalate. Finish by calling submit_answer exactly once.
Rules:
- Every fact in your reply must come from a passage you retrieved. Cite it with its exact passage_id and a quote copied character for character from that passage (5 to 15 words).
- If the help center explains how the customer can do it themselves (for example a return inside the policy), answer with the policy and the exact steps; do NOT escalate.
- Escalate only if the help center does not answer the question, or the customer asks for something outside policy or only staff can do ({KNOWLEDGE_BASES[KB]["staff_only"]}): set escalate=true, give a reason, and tell the customer a teammate will follow up. Do not guess.
- If the help center answers the question and explains how to take the next step (a form, a portal, a request), answer and do NOT escalate, even if a teammate handles that next step.
- Never give medical advice.
- If the ticket has several questions, answer each one.
- Plain, friendly language, under 120 words. No promises the help center does not make."""


MAX_SEARCHES = 3


@function_tool
def search_help_center(ctx: RunContextWrapper[dict], query: str) -> str:
    """Search the help center. Returns up to 4 passages with their passage_id."""
    # Hard limit in code, not only in the prompt: models sometimes keep searching for things the docs don't cover.
    ctx.context["searches"] = ctx.context.get("searches", 0) + 1
    if ctx.context["searches"] > MAX_SEARCHES:
        return "Search limit reached. Call submit_answer now: answer from what you found, or escalate."
    hits = INDEX.search(query, k=4)
    if not hits:
        return "No matching passages."
    return "\n\n".join(f"[{p.id}] ({p.article}) {p.text}" for p, _ in hits)


@function_tool
def submit_answer(answer: SupportAnswer) -> str:
    """Submit the final answer to the customer. Call this exactly once, at the end."""
    return answer.model_dump_json()


def check_citations(answer: SupportAnswer) -> list[str]:
    """Problems with the citations: unknown passage ids or quotes that are not in the passage."""
    problems = []
    for c in answer.citations:
        p = INDEX.get(c.passage_id)
        if p is None:
            problems.append(f"unknown passage {c.passage_id}")
        elif c.quote.strip().strip('"').lower() not in p.text.lower():
            problems.append(f"quote not found in {c.passage_id}")
    return problems


def build_agent(model: str = DEFAULT_MODEL, name: str = "Customer Support Agent - Wellness Products", instructions: str = INSTRUCTIONS) -> Agent:
    client = AsyncOpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                         api_key=os.environ["OPENROUTER_API_KEY"])
    set_tracing_disabled(True)  # we keep our own trace log (tracing.py) instead of sending traces to OpenAI
    return Agent(
        name=name,
        instructions=instructions,
        # Final answer goes through a tool call: open models are more reliable at tool arguments
        # than at free-form JSON, and Pydantic still validates every field (bad args go back to the model).
        tools=[search_help_center, submit_answer],
        tool_use_behavior=StopAtTools(stop_at_tool_names=["submit_answer"]),
        model=OpenAIChatCompletionsModel(model=model, openai_client=client),
        model_settings=ModelSettings(temperature=0, include_usage=True,
                                     # some models (e.g. Claude Sonnet 5.5) reject forced tool use; set to "auto" for them
                                     tool_choice=os.getenv("SUPPORT_AGENT_TOOL_CHOICE", "required"),
                                     # caps each reply; OpenRouter reserves credit per request from this value
                                     max_tokens=int(os.getenv("SUPPORT_AGENT_MAX_TOKENS", "0")) or None),
        reset_tool_choice=False,
    )


async def answer_ticket(ticket: Ticket, agent: Agent | None = None, tracer: Tracer | None = None):
    agent = agent or build_agent()
    result = await Runner.run(agent, f"Ticket {ticket.id}\nSubject: {ticket.subject}\n\n{ticket.body}", max_turns=8, hooks=tracer, context={})
    answer = SupportAnswer.model_validate_json(result.final_output)
    return answer, result
