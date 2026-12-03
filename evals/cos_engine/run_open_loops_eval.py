"""Open-loops eval: LangGraph parallel readers + RAG closure checks, scored against the hand-labelled answer key.

Usage (real data stays outside git):
  COS_CHAT_HISTORY=... COS_PARTICIPANTS=... python3 evals/cos_engine/run_open_loops_eval.py \
      --gold /path/gold-set.json --runs 3 --out /path/open-loops-eval.json
"""
import argparse, asyncio, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.chat import load_history                      # noqa: E402
from cos_engine.llm import LLM                                # noqa: E402
from cos_engine.open_loops_graph import as_scored_items, run_open_loops  # noqa: E402
from cos_engine.retrieval import ChatIndex                    # noqa: E402
from cos_engine.scoring import score, summary                 # noqa: E402


SKILL = Path(os.getenv("COS_SKILL", Path(__file__).resolve().parents[2] / "hermes/deploy/starter-files/skills/chief-of-staff-cos-open-loops/SKILL.md"))


def single_agent(msgs, llm, owner, today):
    """Baseline: the deployed open-loops skill in ONE long LLM pass (how the live CoS works today)."""
    chat = "\n".join(f"[{m.ts[:10]}] {m.who}: {m.text}" for m in msgs)
    t0 = time.time()
    out = llm.chat("You are a Chief of Staff agent. Follow this skill exactly.\n\n" + SKILL.read_text(),
                   f"owner: {owner} (all of them are the owner's side)\ntoday: {today}\nGive me my open loops for this group.\n\n{chat}", 8000)
    items = []
    for line in out.splitlines():   # same line -> heading rules as the Nov 24 baseline eval
        m = re.match(r"^\s*\d+[.)]\s+(.*)$", line)
        if not m:
            continue
        t = m.group(1)
        b = ("FYI" if re.match(r"(?i)fyi", t) else "WAITING ON YOU" if re.match(r"(?i)you owe", t)
             else "WAITING ON OTHERS" if re.search(r"(?i)owes you", t) else "NOBODY ANSWERED" if re.match(r"(?i)no answer", t) else "TO-DOS")
        if b != "FYI":
            items.append({"bucket": b, "text": t, "what": t, "quote": ""})
    return items, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--today", default="11/11/26")
    ap.add_argument("--mode", choices=["graph", "single"], default="graph")
    a = ap.parse_args()
    gold = json.loads(Path(a.gold).read_text())
    msgs = load_history()
    owner = ", ".join(sorted({m.who for m in msgs if m.side == "owner"}))
    other = ", ".join(sorted({m.who for m in msgs if m.side == "other"}))
    index = ChatIndex(msgs)
    runs = []
    for r in range(a.runs):
        llm = LLM()
        if a.mode == "single":
            items, secs = single_agent(msgs, llm, owner, a.today)
            res = {"digest": items, "candidates": len(items), "closed_by_check": 0, "draft": len(items), "seconds": secs}
            checks, invented = score(gold, items)
        else:
            res = asyncio.run(run_open_loops(msgs, index, llm, owner, other, a.today))
            checks, invented = score(gold, as_scored_items(res["digest"]))
        s = summary(checks, invented)
        runs.append({**s, **{k: res[k] for k in ("candidates", "closed_by_check", "draft", "seconds")}, "usage": llm.usage,
                     "digest": res["digest"], "checks": checks})
        print(f"run {r + 1}: {s['passed']}/{s['total']} checks  found {s['found']}/{s['open_items']}  "
              f"settled hidden {s['settled_hidden']}/{s['settled_items']}  extra {s['extra']}  "
              f"calls {llm.usage['calls']}  ${llm.usage['cost']:.4f}  {res['seconds']}s  fails {s['fails']}")
    Path(a.out).write_text(json.dumps(runs, indent=1, default=str))


if __name__ == "__main__":
    main()
