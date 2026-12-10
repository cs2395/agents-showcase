# Agents Showcase (synthetic data)

Chief of Staff (CoS) and Exec Tools agents: RAG, parallel multi-agent orchestration, evals and MCP. **All data here is invented**: a fictional scheduling company "Lumaroo" (help docs = the customer's knowledge base) and a fictional CEO's WhatsApp group with a supplier. No client data, no keys.

| Skill | What is here | Status |
|---|---|---|
| RAG | Search over company docs and over WhatsApp messages; answers must cite the exact passage or message (`src/support_agent/`) | Docs agent live; chat search unit-tested |
| Evals | 20 test questions with a hand answer key (4 must be escalated to a human); `evals/run_docs_eval.py`; CI gate on PRs | 45% → 82% avg over 3 runs |
| Multi-agent / parallel | CoS: one extraction agent per WhatsApp group runs in parallel → merge agent dedupes and ranks (`src/support_agent/cos.py`) | Measured vs one agent (below) |
| Product | Planned: success sheet, results dashboard, handover pack | Next |

## Architecture

```mermaid
flowchart LR
  subgraph CoS["Chief of Staff"]
    G1[WhatsApp group 1] --> E1[Extractor agent]
    G2[WhatsApp group 2] --> E2[Extractor agent]
    G3[WhatsApp group 3] --> E3[Extractor agent]
    E1 & E2 & E3 -->|in parallel| M[Merge agent] --> D[Digest for the CEO]
  end
  subgraph Docs["Support / Exec Tools"]
    T[Ticket or question] --> A[Agent] -->|search_help_center| H[(Help center passages)]
    A -->|submit_answer: Pydantic-checked| R{Cited answer?}
    R -->|yes| C[Reply with citations]
    R -->|no| Z[Escalate: create_ticket]
  end
  CoS -.-> TR[Tracing: tokens, cost, seconds per call]
  Docs -.-> TR
  Docs -.-> MCP[MCP server: same tools for any AI app]
```

Success targets and what the agents may do alone: [docs/success-sheet.md](docs/success-sheet.md).
See also: [docs/when-not-rag.md](docs/when-not-rag.md) for when this repo uses retrieval vs full-context vs a tool lookup.

## Customer Support Agent - Wellness Products (default knowledge base)

The same RAG support agent, pointed at a wellness brand's knowledge base: **Brightroot Wellness** (made up), a maker of functional drinks, hydration powders and supplements that also does custom formulas and private label. It answers the questions a busy CEO gets but may not know offhand: product specs, shipping and delivery times, logo and label artwork, custom formulas, samples, partnerships. Anything only staff can decide (custom pricing, exclusive deals, refund exceptions, press, side-effect reports) is escalated.

- Knowledge base: `knowledge_base/wellness/` (19 articles). Test tickets: `evals/tickets_wellness.json` (20: 15 answerable, 5 must escalate).
- Switch knowledge base with `SUPPORT_KB=wellness` (default) or `SUPPORT_KB=lumaroo` (the scheduling-app help center behind the results below).

| Version | Resolved (Claude Haiku 5.5, 3 runs) | What changed |
|---|---|---|
| v1 | **16, 15, 17 /20 (avg 80%)** | First run on the new knowledge base |
| v2 | not run yet | Fixes for the misses: 4 articles reworded (a key fact sat in its own line and was not retrieved; "retail buyers" was ambiguous), and a rule to answer instead of escalating when the docs say how to take the next step |

## Results: docs agent (DeepSeek V4 Flash via OpenRouter, temperature 0)

"Resolved" = right escalate/answer decision, cites a passage from the right article, every quote really appears in that passage, and the reply contains the key facts.

| Version | Resolved | What changed |
|---|---|---|
| v1 | 9/20 (45%) | Baseline. Fails: looped on search for out-of-scope tickets, paraphrased quotes |
| v2 | 18/20 (90%), one run | Max 3 searches then escalate (prompt only); quotes copied character for character; bold markers stripped from docs |
| v2 re-run | 15/20 (75%) | Same code, second run: single runs mislead, so results are now reported as 3-run ranges |
| v3 | **17, 17, 15 /20 (avg 82%)** | Search limit enforced in code (tool refuses a 4th search), per-call tracing added |

Remaining fails: T18 sometimes runs out of turns; T11 occasionally misquotes. The 2 steady "fails" (T06 lost 2FA as only admin, T09 reissue a past invoice) escalated to a human. The docs say support must act in both cases, so escalation is arguably right and the answer key may be too strict. Kept as fails until reviewed by hand.

## Results: which model runs the support agent best?

**What this shows:** the same docs support agent answered the same 20 customer tickets, 3 runs per model. For each model:
- **Resolve rate**: share of the 20 tickets answered correctly with a valid citation (3-run average, with the lowest and highest run).
- **Estimated cost per 1,000 tickets**: OpenRouter list price x tokens actually used (estimate, 2026-12-03).
- **Time**: average seconds to answer all 20 tickets.

Only the model changes; the code, prompt, help-center docs and answer key stay the same.

| Model | Resolve rate (3-run avg, range) | Est. cost per 1,000 tickets | Avg time for 20 tickets |
|---|---|---|---|
| Claude Haiku 5.5 | **85%** (80 to 90%) | $0.65 | 13 s |
| GPT-5.6 Luna | 80% (80 to 80%) | $0.69 | 22 s |
| Claude Sonnet 5.5 | 73% (70 to 75%) | $11.95 | 18 s |
| GPT-5.6 Terra | 72% (65 to 75%) | $5.54 | 15 s |
| DeepSeek V4 Flash | 60% (1 run here; 82% avg in v3 above) | $0.32 | 38 s |

- **Pick:** Haiku 5.5 resolves the most tickets at about 1/18 of Sonnet's cost. The larger models were not better here: they escalated or paraphrased more often, which the strict quote check fails.
- **Sonnet needs `SUPPORT_AGENT_TOOL_CHOICE=auto`:** it rejects forced tool use. Its first run with forced tools resolved 8/20 and is excluded.
- **`SUPPORT_AGENT_MAX_TOKENS=1500`** was set for Sonnet and Terra: OpenRouter reserves credit per request from the token cap, so an uncapped request can fail on a low daily limit.
- Raw numbers: `evals/results/model-benchmark-2026-12-03.json`.

## Results: retrieval only (is the right article in the top 3?)

Search alone, no answer generation. `evals/run_retrieval_eval.py`, results in `evals/results/retrieval-eval.json`.
- **BM25** = keyword ranking. **Vector** = dense embeddings (`openai/text-embedding-3-small`), cosine similarity.
- **Hybrid** = both rankings fused with Reciprocal Rank Fusion (score = sum of 1/(60 + rank)).
- **Rerank** = an LLM (DeepSeek V4 Flash) reorders the hybrid top 10 in one listwise call.
- **Recall@3** = share of queries with a correct article in the top 3. **MRR** = mean of 1/rank of the first correct passage.

| Query set | BM25 | Vector | Hybrid | Hybrid + rerank |
|---|---|---|---|---|
| 16 answerable tickets: Recall@3 / MRR | 16/16 / 1.00 | 16/16 / 0.97 | 16/16 / 1.00 | 16/16 / 0.97 |
| 12 paraphrases (no help-center wording): Recall@3 / MRR | 10/12 / 0.72 | 12/12 / 0.96 | 12/12 / 0.88 | 12/12 / **1.00** |

Takeaway: keyword search is enough when customers use the docs' words; meaning-based search fixes the paraphrase misses, and the reranker puts the right passage first. Embeddings for the help center are cached in `data/embeddings/`, so tests run offline. Rerank cost: 28 calls, ~14k input tokens (well under 1 cent).

## Results: CoS open items, parallel agents vs one agent

3 made-up WhatsApp groups (supplier, landlord, ad agency). Answer key: 9 open items + 9 settled items that must NOT be shown. 3 runs each, DeepSeek V4 Flash, temperature 0.

| Setup | Open items found | Settled items wrongly shown | Seconds | Tokens (in/out) | AI calls |
|---|---|---|---|---|---|
| Parallel: 3 extractors + 1 merger | **9/9 in all 3 runs** | 1 (AC2) in 3/3 runs | 4.8–6.8 (extract step 1.9) | ~4.7k / 1.4k | 4 |
| Same flow as a LangGraph StateGraph (`cos_graph.py`) | **9/9 in all 3 runs** | 1 (AC2) in 2/3 runs | 4.4–6.8 | ~4.7k / 1.3k | 4 |
| One agent reads all groups | 8/9 (missed A2 twice, L1 once) | 1 (AC2) in 1/3 runs | 2.6–3.8 | ~2.1k / 0.5k | 1 |

LangGraph version: `START --Send per chat--> extract (parallel) --> collect --route--> merge | empty --> END`. Typed state, an `operator.add` reducer collects the parallel results, and a conditional edge skips the merge call when every chat is settled. Same quality and cost as the plain-asyncio version, so the framework adds structure (inspectable graph, routing) without changing results.

```mermaid
graph TD
  S([start]) -. Send per chat .-> E[extract x N, parallel]
  E --> C[collect]
  C -. items found .-> M[merge]
  C -. nothing open .-> X[empty]
  M --> F([end])
  X --> F
```

Takeaways: per-group agents never missed an item (each reads a short, focused chat), at ~2.3x the tokens (still ~0.1¢ per run). On 3 small groups the merge step makes parallel slower end to end; extraction alone is faster, and the gap grows with more groups because extractors run at the same time. AC2 ("when are drafts ready?" → "Drafts by Nov 6") is a judgment call: the question was answered but the drafts are not delivered yet.

## A2A link: CoS agent asks the docs agent

`src/support_agent/a2a_link.py` serves the docs agent over the **A2A protocol** (Agent2Agent, a2a-sdk 1.4):
- **Agent Card** at `/.well-known/agent-card.json`: name, skill `answer_help_question`, JSON-RPC endpoint, protocol version.
- **JSON-RPC `SendMessage`** at `/a2a`: runs the cited-answer docs agent, returns its answer as an A2A message.
- **Client** `ask_docs_agent(question, base_url)`: discovers the card, then sends the question. The CoS side imports nothing from the docs agent, so the two can run as separate services or teams.

Live run (`python evals/demo_a2a.py`): CoS forwards "we bought the annual Team plan 9 days ago, can we get a refund?" → docs agent answers "within the 14-day window … full refund", citing `billing-refunds#2,#3,#4`, no escalation, 6.3 s. Offline test: `tests/test_a2a_link.py` does the full HTTP round trip with a stub answer.

## MCP server

`python -m support_agent.mcp_server` exposes 3 tools to any MCP client (Claude Desktop, Cursor, other agents): `search_help_center`, `search_chats` (cites WhatsApp message ids) and `create_ticket` (Zendesk API when `ZENDESK_SUBDOMAIN` / `ZENDESK_EMAIL` / `ZENDESK_API_TOKEN` are set, a local outbox otherwise).

## Tracing

Every AI call is logged to `traces/<run>.jsonl` (agent, model, tokens, seconds, cost, tools called). `python -m support_agent.trace_report traces/docs-eval.jsonl` prints a table and writes `traces/report.html`.

One 20-ticket run (v3): 73 AI calls, ~99k input / 7k output tokens, **$0.010**, median 1.1 s per call, p95 2.8 s.

## Run it

```bash
pip install -e . pytest
pytest -q                                   # offline unit tests (18)
OPENROUTER_API_KEY=... python evals/run_docs_eval.py   # live docs eval, ~1 cent
OPENROUTER_API_KEY=... python evals/run_cos_eval.py    # parallel vs single, 3 runs each
```

Design notes: final answers go through a `submit_answer` tool whose arguments are a Pydantic model (`SupportAnswer`), because open models are more reliable at tool arguments than at free-form JSON; an answer with no citation is rejected unless it escalates.

## Chief of Staff engine (`cos_engine/`): the same skills on the real CoS agent

The code that now runs the real Chief of Staff agent: hybrid RAG with a reranker, a LangGraph parallel open-loops graph
(3 specialist readers + parallel RAG closure checks + critic), an A2A link to a Meeting Prep agent, and LLM-judge calibration.
On the real 368-message customer chat: **Recall@3 9/20 -> 16/20**, **open-loops checks 8 -> 10 of 14 on all 3 runs**.
Details and reproducible made-up-data runs: [cos_engine/README.md](cos_engine/README.md).
