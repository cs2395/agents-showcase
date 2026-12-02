import json
from pathlib import Path

import pytest

from support_agent.retrieval import HelpCenterIndex, load_chat_passages

CHAT = Path(__file__).resolve().parents[1] / "data/ceo_chat/oakline-fenwick-chat.txt"
QS = json.loads((CHAT.parent / "ask-your-chats-questions.json").read_text())
IDX = HelpCenterIndex(load_chat_passages(CHAT))


def test_one_passage_per_message():
    assert len(IDX.passages) == 25 and IDX.passages[14].id == "msg#15"


@pytest.mark.parametrize("q", [q for q in QS if q["cite"]], ids=lambda q: q["q"])
def test_right_message_in_top4(q):
    ids = [p.id for p, _ in IDX.search(q["q"], k=4)]
    assert any(f"msg#{n}" in ids for n in q["cite"]), ids
