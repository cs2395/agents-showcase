# Chief of Staff engine (`cos_engine/`): RAG, parallel multi-agent, evals

Same code as the private build that runs on a real customer's WhatsApp group. **This public copy uses made-up data**
(`data/cos_engine/`: a fictional furniture-order chat). Real client data is never in this repo.

| Env var | What it points to |
|---|---|
| `COS_CHAT_HISTORY` | chat history, one JSON message per line (`ts`, `who`, `text`, `type`) |
| `COS_PARTICIPANTS` | `{"<sender id>": {"name": "...", "side": "owner" \| "other"}}` |
| `COS_TENANT` | customer id tagged on every message (tenant filter) |
| `COS_CACHE_DIR` | embeddings cache (outside git) |
| `OPENROUTER_API_KEY` | model calls; every call sends `provider.data_collection = deny` |

## Modules

| File | What it does |
|---|---|
| `chat.py` | Loads the chat; `msg#N` = line number, so every answer cites one checkable message |
| `retrieval.py` | **Hybrid search**: BM25 keywords + dense embeddings (`openai/text-embedding-3-small`), fused with **RRF** (Reciprocal Rank Fusion), optional **LLM listwise reranker**; **tenant filter before top-k**; `after=` filter for "did a later message close this?" |
| `ask.py` | "Ask the chat": cited answer (`msg#N`) or "Not in the chat" |
| `open_loops_graph.py` | **LangGraph StateGraph**: 3 specialist readers in parallel (`Send` fan-out) → gather barrier → 1 closure check per item in parallel (RAG over later messages) → dedupe → editor (critic) agent |
| `a2a_link.py` | **A2A**: CoS "Ask the chat" served with an Agent Card; the Hermes Meeting Prep agent calls it over JSON-RPC to write a cited pre-meeting brief |
| `scoring.py` | Same 14-check answer-key scorer as the earlier CoS evals |
| `schemas.py` | **Guardrails (AIE-1)**: Pydantic `AskAnswer` / `OpenLoopItem`; answers must cite a retrieved `msg#N` (1 retry, else "Not in the chat") |
| `plain_loop.py` | **Hand-written agent loop (AIE-7)**: raw chat-completions + tools, stop on submit or 4 steps, no framework |
| `mcp_server.py` | **MCP server (AIE-9)**: `ask_the_chat` + cached `list_open_loops`; tenant must match `COS_TENANT` |
| `docs/when-not-rag.md` | **When RAG is the wrong tool (AIE-6)** decision note |
| `llm.py` | **Resilience (AIFDE-8)**: retries 429 / 5xx / timeouts with exponential backoff (1s, 2s, 4s), never other errors; each retry logged as an `llm_retry` trace event |
| `docs/handover/` | **FDE handover package (AIFDE-15, 18)**: solution brief (PRD), limitations, runbook, 5-min demo script, rollout + pricing proposal |

## Results

**On the private real customer chat** (368 messages; numbers only, the data stays private; DeepSeek V4 Flash, 3 runs)

| Test | Before | After |
|---|---|---|
| Retrieval Recall@3, 20 real CEO questions | BM25 only: 9/20 (MRR 0.32) | **Hybrid + LLM reranker: 16/20 on all 3 runs (MRR 0.70-0.76)** |
| Open loops, 14-check answer key (6 open items + 8 settled items hidden) | Single agent, deployed skill: 8 / 8 / 8 | **Parallel graph + critic: 10 / 10 / 10** (settled hidden 8/8, extra items 6-9 -> 0-1) |
| A2A: Meeting Prep asks CoS for a cited brief | - | Live round trip, 7.3s, <$0.001 |

**On the made-up chat in this repo** (25 messages, 11-check answer key; reproduce with the commands below)

| Test | Result | File |
|---|---|---|
| Retrieval Recall@3 (5 questions) | BM25 5/5 (MRR 0.67) -> hybrid + reranker 5/5 (MRR 1.0, 3 runs) | `evals/results/cos-engine-retrieval.json` |
| Open loops, single agent | 7 / 7 / 7 | `evals/results/cos-engine-open-loops-single.json` |
| Open loops, parallel graph + critic | 7 / 8 / 7 | `evals/results/cos-engine-open-loops-graph.json` |
| A2A Meeting Prep brief | 6.1s round trip | `evals/results/cos-engine-a2a-brief.json` |

The short made-up chat is too easy to separate the designs; the gain shows on the long real chat.

## Run

```
pip install -e . pytest
pytest -q tests/cos_engine                                   # offline
export COS_CHAT_HISTORY=data/cos_engine/oakline-fenwick-chat.jsonl COS_PARTICIPANTS=data/cos_engine/participants.json \
       COS_TENANT=oakline COS_SKILL=skills/chief-of-staff-cos-open-loops/SKILL.md OPENROUTER_API_KEY=...
python3 evals/cos_engine/run_retrieval_eval.py --questions data/cos_engine/retrieval-questions.json --out out.json
python3 evals/cos_engine/run_open_loops_eval.py --today 10/25/26 --gold data/cos_engine/gold-set.json --runs 3 [--mode single] --out out.json
python3 evals/cos_engine/demo_a2a_meeting_prep.py --person "Tom (Fenwick Mills)" --out brief.json
```

## Built by a parallel agent team (2026-12-03)

AIE-1, AIE-7 and AIE-9 were coded in parallel by 3 Hermes builder bots (Kimi K3.1 Pro, $0.31 total), after a 5-model bake-off picked the model, then integrated and verified by hand.
On the real customer chat (private): open loops with guardrails **12/14 checks** (was 10/14); cited-message hit rate **plain loop 16/20 vs one-shot 11/20** (68 vs 27 calls).
