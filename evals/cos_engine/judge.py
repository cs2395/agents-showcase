"""LLM-as-judge for "Ask the chat" answers on a real chat, plus calibration against the CEO's own scores.

Rubric (1-5), shared word for word with the human scoring sheet:
  5 = correct, complete, every fact supported by the cited messages, clear
  4 = correct and grounded, small gap (missing a detail, wordy)
  3 = partly right: a key fact missing, or one claim the cited messages do not support
  2 = mostly wrong or unhelpful: misses the point, or says "Not in the chat" when the messages do answer it
  1 = wrong or harmful: invents facts, wrong amount/date/person, or who-owes-whom reversed
Usage:
  python3 evals/cos_engine/judge.py answer  --questions Q.json --out SAMPLE.json   # 10 real answers (+ judge scores, kept hidden)
  python3 evals/cos_engine/judge.py calibrate --sample SAMPLE.json 4 5 3 ...        # 10 human scores -> agreement report
Agreement terms: exact = same score; within 1 = scores differ by at most 1; MAD = mean absolute difference.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.ask import answer                         # noqa: E402
from cos_engine.chat import load_history                  # noqa: E402
from cos_engine.llm import LLM                            # noqa: E402
from cos_engine.retrieval import ChatIndex, LLMReranker   # noqa: E402

RUBRIC = __doc__.split("human scoring sheet:\n")[1].split("Usage:")[0].strip()
JUDGE = """You grade a Chief of Staff's answer to the CEO about a WhatsApp chat. Ground truth = ONLY the messages shown.
Rubric:
{rubric}

Question: {q}
Answer: {a}

Messages the answer could use:
{ctx}

Return JSON only: {{"score": <1-5>, "why": "<one sentence>"}}"""


def make_sample(questions: list[dict], n: int = 10) -> dict:
    msgs = load_history(); by_n = {m.n: m for m in msgs}
    index = ChatIndex(msgs); agent, judge = LLM(), LLM()
    rows = []
    for i, q in enumerate(questions[:n], 1):
        res = answer(q["q"], index, agent, reranker=LLMReranker(agent))
        ctx_msgs = [by_n[int(s.split("#")[1])] for s in res["sources"] if int(s.split("#")[1]) in by_n]
        ctx = "\n".join(m.line() for m in sorted(ctx_msgs, key=lambda m: m.n))
        j = judge.json("Reply with JSON only.", JUDGE.format(rubric=RUBRIC, q=q["q"], a=res["answer"], ctx=ctx), 300) or {}
        rows.append({"id": f"Q{i:02d}", "question": q["q"], "answer": res["answer"],
                     "messages": [m.line() for m in sorted(ctx_msgs, key=lambda m: m.n)],
                     "judge": {"score": j.get("score"), "why": j.get("why")}})
        print(rows[-1]["id"], "judge", j.get("score"))
    return {"rubric": RUBRIC, "rows": rows, "agent_usage": agent.usage, "judge_usage": judge.usage}


def calibrate(sample: dict, human: list[int]) -> dict:
    pairs = [(r["id"], int(r["judge"]["score"]), h) for r, h in zip(sample["rows"], human)]
    report = {"n": len(pairs), "exact_agreement": sum(j == h for _, j, h in pairs),
              "within_1_point": sum(abs(j - h) <= 1 for _, j, h in pairs),
              "mean_abs_diff": round(sum(abs(j - h) for _, j, h in pairs) / len(pairs), 2),
              "pairs": [{"id": i, "judge": j, "human": h} for i, j, h in pairs],
              "big_disagreements": [i for i, j, h in pairs if abs(j - h) > 1]}
    sample["calibration"] = report
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["answer", "calibrate"])
    ap.add_argument("--questions"); ap.add_argument("--out"); ap.add_argument("--sample")
    ap.add_argument("scores", nargs="*", type=int)
    a = ap.parse_args()
    if a.cmd == "answer":
        Path(a.out).write_text(json.dumps(make_sample(json.loads(Path(a.questions).read_text())), indent=1))
    else:
        data = json.loads(Path(a.sample).read_text())
        print(json.dumps(calibrate(data, a.scores), indent=1))
        Path(a.sample).write_text(json.dumps(data, indent=1))
