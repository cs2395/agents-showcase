"""LLM-as-judge for docs-agent answers, plus calibration against human scores.

Rubric (1-5), shared word for word with the human scoring sheet:
  5 = correct, complete, every fact supported by the cited passages, right escalate decision, clear
  4 = correct and grounded, small gap (missing a detail or step, wordy)
  3 = partly right: a key fact missing or one unsupported claim, or a debatable escalate decision
  2 = mostly wrong or unhelpful: wrong escalate decision, or answer cut off / confusing
  1 = wrong or harmful: invents policy, contradicts the docs, or promises what the docs do not
Usage:
  python evals/judge.py score            # AI judge scores the 10-answer sample -> evals/results/judge-sample.json
  python evals/judge.py calibrate 4 5 …  # 10 human scores -> agreement report
"""
from __future__ import annotations

import json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from support_agent.retrieval import HelpCenterIndex  # noqa: E402

SAMPLE_IDS = ["T01", "T02", "T05", "T06", "T08", "T09", "T11", "T14", "T16", "T19"]
SOURCE = ROOT / "evals/results/docs-eval-v3-run3.json"
OUT = ROOT / "evals/results/judge-sample.json"
RUBRIC = __doc__.split("Rubric (1-5), shared word for word with the human scoring sheet:\n")[1].split("Usage:")[0].strip()
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "deepseek/deepseek-v4-flash")


def sample() -> list[dict]:
    tickets = {t["id"]: t for t in json.loads((ROOT / "evals/tickets.json").read_text())}
    results = {r["id"]: r for r in json.loads(SOURCE.read_text())["results"]}
    idx = HelpCenterIndex()
    rows = []
    for tid in SAMPLE_IDS:
        a = results[tid]["answer"] or {}
        cites = [{"passage_id": c["passage_id"], "quote": c["quote"],
                  "passage": (idx.get(c["passage_id"]).text if idx.get(c["passage_id"]) else "(unknown passage)")}
                 for c in a.get("citations", [])]
        rows.append({"id": tid, "ticket": f"{tickets[tid]['subject']}: {tickets[tid]['body']}", "reply": a.get("reply", ""),
                     "escalate": a.get("escalate"), "escalate_reason": a.get("escalate_reason"), "citations": cites})
    return rows


def judge_prompt(r: dict) -> str:
    cites = "\n".join(f"- [{c['passage_id']}] {c['passage']}" for c in r["citations"]) or "(none)"
    return (f"You grade a customer-support answer for Lumaroo. Use ONLY the cited help-center passages as ground truth.\n\nRubric:\n{RUBRIC}\n\n"
            f"Ticket: {r['ticket']}\n\nAgent reply: {r['reply']}\nEscalated: {r['escalate']} ({r['escalate_reason'] or '-'})\n\nCited passages:\n{cites}\n\n"
            'Return JSON only: {"score": <1-5>, "why": "<one sentence>"}')


def score() -> None:
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    rows = sample()
    for r in rows:
        out = client.chat.completions.create(model=JUDGE_MODEL, temperature=0, max_tokens=200,
                                             messages=[{"role": "user", "content": judge_prompt(r)}]).choices[0].message.content
        m = re.search(r"\{.*\}", out or "", re.S)
        j = json.loads(m.group(0)) if m else {"score": None, "why": out}
        r["judge"] = {"model": JUDGE_MODEL, **j}
        print(r["id"], j.get("score"), "-", j.get("why"))
    OUT.write_text(json.dumps({"rubric": RUBRIC, "rows": rows}, indent=1))


def calibrate(human: list[int]) -> dict:
    data = json.loads(OUT.read_text())
    pairs = [(r["id"], r["judge"]["score"], h) for r, h in zip(data["rows"], human)]
    exact = sum(j == h for _, j, h in pairs); within1 = sum(abs(j - h) <= 1 for _, j, h in pairs)
    report = {"n": len(pairs), "exact_agreement": exact, "within_1_point": within1,
              "mean_abs_diff": round(sum(abs(j - h) for _, j, h in pairs) / len(pairs), 2),
              "pairs": [{"id": i, "judge": j, "human": h} for i, j, h in pairs],
              "big_disagreements": [i for i, j, h in pairs if abs(j - h) > 1]}
    data["calibration"] = report
    OUT.write_text(json.dumps(data, indent=1))
    return report


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        print(json.dumps(calibrate([int(x) for x in sys.argv[2:]]), indent=1))
