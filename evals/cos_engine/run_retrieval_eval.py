"""Retrieval eval (Recall@3 + MRR) for "Ask the chat" on a real chat history.

Recall@3 = share of questions where at least one hand-labelled answer message is in the top 3 results.
MRR (mean reciprocal rank) = average of 1/rank of the first correct message (1.0 = always ranked first).

Usage (real data stays outside git):
  COS_CHAT_HISTORY=... COS_PARTICIPANTS=... python3 evals/cos_engine/run_retrieval_eval.py \
      --questions /path/retrieval-questions.json --out /path/retrieval-eval.json
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.chat import load_history          # noqa: E402
from cos_engine.llm import LLM                    # noqa: E402
from cos_engine.retrieval import ChatIndex, LLMReranker  # noqa: E402


def score(index, qs, mode, reranker=None, k=3):
    hits, rr, rows = 0, 0.0, []
    for q in qs:
        res = [m.n for m in index.search(q["q"], k=10, mode=mode, reranker=reranker)]
        rank = next((r for r, n in enumerate(res, 1) if n in q["gold"]), None)
        hits += bool(rank and rank <= k)
        rr += 1 / rank if rank else 0
        rows.append({"q": q["q"], "gold": q["gold"], "top3": res[:3], "rank": rank})
    return {"recall_at_3": f"{hits}/{len(qs)}", "mrr": round(rr / len(qs), 2), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    qs = json.loads(Path(a.questions).read_text())
    index = ChatIndex(load_history())
    out = {m: score(index, qs, m) for m in ("bm25", "vector", "hybrid")}
    if not a.no_rerank:   # the LLM reranker varies run to run, so report each of --runs runs
        llm = LLM()
        runs = [score(index, qs, "hybrid", LLMReranker(llm)) for _ in range(a.runs)]
        out["hybrid+rerank"] = runs[0] | {"recall_at_3": " / ".join(r["recall_at_3"] for r in runs),
                                          "mrr": " / ".join(str(r["mrr"]) for r in runs), "all_runs": runs}
        out["rerank_usage"] = llm.usage
    Path(a.out).write_text(json.dumps(out, indent=1))
    for m in ("bm25", "vector", "hybrid", "hybrid+rerank"):
        if m in out:
            print(f"{m:14s} Recall@3 {out[m]['recall_at_3']}  MRR {out[m]['mrr']}")


if __name__ == "__main__":
    main()
