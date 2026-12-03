# AIE-6 Decision Note: When RAG Is the Wrong Tool

## 1) Decision rule (full context vs. RAG)

Use **full-context prompting** when the entire source comfortably fits in one model prompt and you need fast, low-complexity reasoning across the whole thread.

Use **RAG** when scale, strict isolation, or targeted evidence retrieval matters more than single-shot simplicity.

| Factor | Prefer full context | Prefer RAG |
|---|---|---|
| Context size | Corpus fits in one prompt (here: 368 msgs, ~15–20k tokens in a 1M-context model). | Corpus may exceed practical single-prompt size. |
| Cost per query | One-call pattern can be very cheap (open-loops baseline: ~\$0.001/run). | Retrieval/rerank adds steps, but can avoid sending huge context every query. |
| Latency | Single call is fast (open-loops baseline: ~2s). | Multi-step pipelines can be slower (parallel+editor open-loops: 12–15s). |
| Freshness | Good when each run reads the full latest chat directly. | Good when index/retrieval is kept current; supports filtered recency logic (e.g., `after=` checks). |
| Need for citations | Possible if prompt enforces message IDs; not automatic by itself. | Strong fit: “Ask the chat” returns cited `msg#N` evidence. |
| Multi-tenant isolation | Harder to guarantee at scale without explicit filtering controls. | Strong fit: tenant filter is applied before top-k retrieval. |

---

## 2) Two cases in this repo (with numbers)

### Case A — Open loops (deployed skill): **full chat in one prompt (no RAG)**
- Real chat size: **368 messages**, **~86 KB JSONL**, **~15–20k tokens**.
- Execution pattern: **1 model call**, whole chat included.
- Measured baseline: **~2s**, **~\$0.001/run**, checks passed **8/14** (3 runs: 8·8·8).

### Case B — “Ask the chat”: **hybrid RAG**
- Retrieval quality on 20 real questions:  
  - BM25: Recall@3 **9/20**, MRR **0.32**  
  - Vectors: **11/20**, **0.50**  
  - Hybrid (RRF): **11/20**, **0.46**  
  - Hybrid + LLM reranker: **16/20** (all 3 runs), MRR **0.70/0.76/0.73**
- Reranker cost: **~\$0.0006 per 20 questions** (**estimate:** ~\$0.00003/question).
- Supports citation (`msg#N`) and tenant filtering before retrieval.

---

## 3) When this flips

Switch from full-context to RAG when:
1. The chat no longer fits comfortably in one prompt.
2. Query volume makes repeated full-history reads too costly/slow.
3. Multi-tenant isolation/auditability becomes a hard requirement.
4. You need consistent cited retrieval over much larger history.

**Scale estimate from current chat density:**  
368 messages ≈ 15–20k tokens ⇒ ~41–54 tokens/message.  
At 1M context, capacity is roughly **~18k to ~24.5k messages** (**estimate**). Practical flip usually occurs earlier due to latency/cost goals.

---

## 4) One-line summary

If the corpus is small and single-tenant, read the whole thing; if scale, strict isolation, or high-precision cited lookup dominates, use RAG.