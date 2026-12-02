"""Retrieval-only eval: is the right help article in the top 3 results? (no answer generation)

Metrics per mode (bm25, vector, hybrid, hybrid+rerank):
  Recall@3 = share of queries where a gold article appears in the top 3 passages
  MRR      = mean of 1 / rank of the first gold passage (1.0 = always ranked first)
Query sets: 16 answerable tickets (subject + body) and 12 paraphrases written to avoid the docs' wording.
Usage: OPENROUTER_API_KEY=... python evals/run_retrieval_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from support_agent.retrieval import HybridIndex  # noqa: E402
from support_agent.rerank import LLMReranker  # noqa: E402

TOP_N_RERANK = 10


def queries() -> dict[str, list[dict]]:
    tickets = json.loads((ROOT / "evals/tickets.json").read_text())
    para = json.loads((ROOT / "evals/retrieval_queries.json").read_text())["paraphrases"]
    return {
        "tickets": [{"id": t["id"], "query": f"{t['subject']}. {t['body']}", "gold": t["expect_articles"]}
                    for t in tickets if not t["expect_escalate"]],
        "paraphrases": para,
    }


def first_gold_rank(ids: list[str], gold: list[str]) -> int | None:
    return next((r for r, pid in enumerate(ids, 1) if pid.split("#")[0] in gold), None)


def main():
    idx = HybridIndex()
    rr = LLMReranker()
    out = {"metric_terms": {"Recall@3": "share of queries with a gold article in the top 3 passages",
                            "MRR": "mean of 1/rank of the first gold passage"}, "results": {}, "per_query": {}}
    for set_name, qs in queries().items():
        for mode in ("bm25", "vector", "hybrid", "hybrid+rerank"):
            hits, rr_sum, rows = 0, 0.0, []
            for q in qs:
                order = idx.ranked(q["query"], "hybrid" if mode == "hybrid+rerank" else mode)
                if mode == "hybrid+rerank":
                    top = order[:TOP_N_RERANK]
                    perm = rr.rerank(q["query"], [idx._docs[i] for i in top])
                    order = [top[i] for i in perm] + order[TOP_N_RERANK:]
                ids = [idx.passages[i].id for i in order]
                r = first_gold_rank(ids, q["gold"])
                hits += bool(r and r <= 3)
                rr_sum += 1 / r if r else 0
                rows.append({"id": q["id"], "first_gold_rank": r, "top3": ids[:3]})
            out["results"][f"{set_name}/{mode}"] = {"n": len(qs), "recall@3": round(hits / len(qs), 3), "mrr": round(rr_sum / len(qs), 3)}
            out["per_query"][f"{set_name}/{mode}"] = rows
            print(f"{set_name:12} {mode:14} Recall@3={hits}/{len(qs)}  MRR={rr_sum/len(qs):.2f}")
    out["rerank_usage"] = rr.usage
    idx.embedder.save()
    path = ROOT / "evals/results/retrieval-eval.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path.relative_to(ROOT), "| rerank calls:", rr.usage)


if __name__ == "__main__":
    main()
