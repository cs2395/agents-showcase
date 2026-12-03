"""Compare cited-message hit rate and model calls for ask.py and plain_loop.py.

Usage (question and chat data stay outside git):
  python3 evals/cos_engine/compare_plain_vs_ask.py --questions /path/questions.json

A hit means at least one hand-labelled msg#N in a question's ``gold`` list appears
in the answer's ``sources``. This is citation recall, not an answer-quality score.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.ask import answer  # noqa: E402
from cos_engine.chat import load_history  # noqa: E402
from cos_engine.llm import LLM  # noqa: E402
from cos_engine.plain_loop import ask_plain  # noqa: E402
from cos_engine.retrieval import ChatIndex  # noqa: E402


class CountingClient:
    def __init__(self, client):
        self.client = client
        self.calls = 0

    @property
    def chat(self):
        outer = self

        class Completions:
            def create(self, **kwargs):
                outer.calls += 1
                return outer.client.chat.completions.create(**kwargs)

        class Chat:
            completions = Completions()

        return Chat()


def compare(questions, index, llm):
    plain_client = CountingClient(llm._api())
    rows = []
    for item in questions:
        gold = {g if str(g).startswith("msg#") else f"msg#{g}" for g in item["gold"]}  # labels may be bare ints
        ask_result = answer(item["q"], index, llm)
        plain_result = ask_plain(item["q"], index, plain_client, None)
        rows.append({
            "q": item["q"],
            "gold": item["gold"],
            "ask_hit": bool(gold & set(ask_result["sources"])),
            "plain_hit": bool(gold & set(plain_result["sources"])),
        })
    return rows, plain_client.calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    args = parser.parse_args()
    questions = json.loads(Path(args.questions).read_text())
    index = ChatIndex(load_history())
    llm = LLM()
    rows, plain_calls = compare(questions, index, llm)
    total = len(rows)
    for name, key, calls in (
        ("ask", "ask_hit", llm.usage["calls"]),
        ("plain", "plain_hit", plain_calls),
    ):
        hits = sum(row[key] for row in rows)
        rate = hits / total if total else 0.0
        print(f"{name:5s} hit rate {hits}/{total} ({rate:.1%})  calls {calls}")


if __name__ == "__main__":
    main()
