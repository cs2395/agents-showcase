# When RAG is the wrong tool (and when it is the right one)

Decision rule: **retrieve only when the source cannot be read whole, or when you need passage-level citations from a large or changing corpus.** Otherwise put the whole source in the prompt (full-context).

| Job in this repo | Source size | Choice | Why |
|---|---|---|---|
| **CoS open items** (find every open ask in a CEO's group chats) | 3 demo chats ≈ 950 tokens; a real CEO group runs to hundreds of messages | **Full-context, no RAG** | The task is *exhaustive*: every open item counts. Retrieval returns top-k, so items with no matching query words are silently dropped. Reading the whole chat (per chat, in parallel) is the only way to get recall 9/9. |
| **Ask your chats** ("did Fenwick confirm the deposit?") | same chats | **RAG over messages** | The task is *point lookup*: one answer, one cited message ID. Retrieval keeps the prompt small and the citation exact. |
| **Docs support agent** | 15 articles ≈ 1.6k tokens | **RAG** (hybrid + rerank) | At 15 articles full-context would also fit. RAG is chosen for (1) passage-level citations the validator can check word for word, and (2) scale: a real help center has hundreds to thousands of articles that do not fit or get expensive per ticket. |
| **Structured facts** (prices, seat counts, plan limits) | a table | **Tool / SQL lookup**, not RAG | Exact values from a database beat similarity search; no risk of quoting a stale passage. |

Signals that RAG is the wrong tool:
- The answer needs **all** matching items (audits, digests, "list every…") → full-context or map-reduce over chunks.
- The data is **structured** → query it (SQL, API tool).
- The source is **small and stable** and citations are not needed → put it in the system prompt.
- Questions need **reasoning across many passages** (timelines, totals) → full-context or a multi-step agent, not top-k.

Measured in this repo: retrieval quality is reported separately from answer quality (`evals/run_retrieval_eval.py`: Recall@3 and MRR), so a drop can be traced to search vs generation.
