"""Run the 20 test tickets through the docs agent and score them against the hand answer key.

Score per ticket (all must hold to count as RESOLVED correctly):
  - escalation matches the key (should-escalate tickets must escalate, answerable ones must not)
  - answerable tickets (a must-include fact may list alternatives as "a|b"): cites a passage from an expected article, every quote really is in its passage,
    and the reply contains each must-include fact
Usage: OPENROUTER_API_KEY=... python evals/run_docs_eval.py [--model deepseek/deepseek-v4-flash] [--limit N]
"""
from __future__ import annotations

import argparse, asyncio, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from support_agent.agent import answer_ticket, build_agent, check_citations  # noqa: E402
from support_agent.schemas import Ticket  # noqa: E402
from support_agent.tracing import Tracer  # noqa: E402


def score(t: dict, ans) -> dict:
    problems = []
    if ans is None:
        return {"pass": False, "problems": ["no valid answer"]}
    if ans.escalate != t["expect_escalate"]:
        problems.append(f"escalate={ans.escalate}, expected {t['expect_escalate']}")
    if not t["expect_escalate"]:
        cited = {c.passage_id.split("#")[0] for c in ans.citations}
        if not cited & set(t["expect_articles"]):
            problems.append(f"cited {sorted(cited)}, expected one of {t['expect_articles']}")
        problems += check_citations(ans)
        missing = [f for f in t["must_include"] if not any(x.lower() in ans.reply.lower() for x in f.split("|"))]
        if missing:
            problems.append(f"reply missing {missing}")
    return {"pass": not problems, "problems": problems}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek/deepseek-v4-flash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "evals/results"))
    a = ap.parse_args()
    import os
    kb = os.getenv("SUPPORT_KB", "wellness")  # same switch the agent reads
    tickets_path = os.getenv("SUPPORT_TICKETS") or ROOT / ("evals/tickets_wellness.json" if kb == "wellness" else "evals/tickets.json")
    tickets = json.loads(Path(tickets_path).read_text())
    if a.limit:
        tickets = tickets[: a.limit]
    agent = build_agent(model=a.model)
    sem = asyncio.Semaphore(5)  # run 5 tickets in parallel

    async def one(t):
        async with sem:
            t0 = time.time()
            try:
                ans, res = await answer_ticket(Ticket(id=t["id"], subject=t["subject"], body=t["body"]), agent, Tracer("docs-eval", t["id"]))
                u = res.context_wrapper.usage
                usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "requests": u.requests}
                err = None
            except Exception as e:  # invalid output, model error: counts as a failure, not a crash
                ans, usage, err = None, {}, f"{type(e).__name__}: {e}"[:300]
            r = {"id": t["id"], "seconds": round(time.time() - t0, 1), "usage": usage, "error": err,
                 "answer": ans.model_dump() if ans else None, **score(t, ans)}
            print(f"{t['id']} {'PASS' if r['pass'] else 'FAIL'} {r['seconds']}s {r['problems'] or ''} {err or ''}", flush=True)
            return r

    t0 = time.time()
    results = await asyncio.gather(*(one(t) for t in tickets))
    passed = sum(r["pass"] for r in results)
    summary = {"model": a.model, "tickets": len(results), "passed": passed,
               "resolution_rate": round(passed / len(results), 3), "wall_seconds": round(time.time() - t0, 1),
               "input_tokens": sum(r["usage"].get("input_tokens", 0) for r in results),
               "output_tokens": sum(r["usage"].get("output_tokens", 0) for r in results)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = a.model.replace("/", "_")
    name = f"{kb}-{name}" if kb != "lumaroo" else name
    (out / f"docs-eval-{name}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    asyncio.run(main())
