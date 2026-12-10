"""Customer Support Agent - Wellness Products: knowledge base loads, keyword search finds the right article."""
import json
from pathlib import Path

import pytest

from support_agent.agent import KNOWLEDGE_BASES
from support_agent.retrieval import HelpCenterIndex, load_passages

KB_DIR = KNOWLEDGE_BASES["wellness"]["dir"]
IDX = HelpCenterIndex(load_passages(KB_DIR))
TICKETS = json.loads((Path(__file__).resolve().parents[1] / "evals/tickets_wellness.json").read_text())


def test_kb_loads():
    assert len({p.id.split("#")[0] for p in IDX.passages}) == 19


@pytest.mark.parametrize("q,article", [
    ("how long does ground shipping take", "orders-shipping-times"),
    ("caffeine in Ginger Focus", "products-ingredients-specs"),
    ("minimum order for our own custom formula", "custom-formulas"),
    ("logo artwork file format for private label", "private-label-branding"),
    ("certificate of analysis for a lot", "quality-documents"),
    ("affiliate commission", "partnerships-affiliates"),
])
def test_search_finds_right_article(q, article):
    assert IDX.search(q, k=1)[0][0].id.split("#")[0] == article


def test_answer_key_facts_exist_in_kb():
    text = " ".join(p.text for p in IDX.passages).lower()
    for t in TICKETS:
        for art in t["expect_articles"]:
            assert (KB_DIR / f"{art}.md").exists(), art
        for fact in t["must_include"]:
            assert any(x.lower() in text for x in fact.split("|")), (t["id"], fact)
