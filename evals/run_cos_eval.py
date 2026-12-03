"""Score CoS open items (parallel agents vs one agent) against the hand answer key.

found   = open gold items matched by keyword in the same group
leaked  = settled gold items wrongly shown as open
score   = found + settled kept out, out of (open + settled)
Usage: OPENROUTER_API_KEY=... python evals/run_cos_eval.py [--runs 3]
"""
from __future__ import annotations

import argparse, asyncio, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from support_agent.cos import run_parallel, run_single  # noqa: E402
from support_agent.cos_graph import run_graph  # noqa: E402

DATA = ROOT / "data/ceo_chat"
GOLD = json.loads((DATA / "gold-open-items.json").read_text())
CHATS = sorted(DATA.glob("*-chat.txt"))


def _hit(g, item):
    return item.group == g["chat"] and all(any(k in item.what.lower() for k in kw.split("|")) for kw in g["keywords"])


def score(items) -> dict:
    open_g = [g for g in GOLD if not g["closed"]]
    closed_g = [g for g in GOLD if g["closed"]]
    found = [g["id"] for g in open_g if any(_hit(g, i) for i in items)]
    leaked = [g["id"] for g in closed_g if any(_hit(g, i) for i in items)]
    return {"found": f"{len(found)}/{len(open_g)}", "leaked": leaked, "missed": [g["id"] for g in open_g if g["id"] not in found],
            "score": len(found) + len(closed_g) - len(leaked), "out_of": len(GOLD), "items_shown": len(items)}


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--modes", default="parallel,single", help="any of parallel,single,graph"); a = ap.parse_args()
    fns = {"parallel": run_parallel, "single": run_single, "graph": run_graph}
    rows = []
    for mode in a.modes.split(","):
        fn = fns[mode]
        for n in range(a.runs):
            r = await fn(CHATS)
            row = {"mode": mode, "run": n + 1, **score(r["items"]), **{k: v for k, v in r.items() if k != "items"}}
            print(json.dumps(row), flush=True); rows.append(row)
    out = ROOT / ("evals/results/cos-parallel-vs-single.json" if a.modes == "parallel,single" else f"evals/results/cos-{a.modes.replace(',', '-')}.json"); out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
