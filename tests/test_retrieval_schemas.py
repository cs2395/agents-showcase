import pytest
from pydantic import ValidationError

from support_agent.retrieval import HelpCenterIndex, load_passages
from support_agent.schemas import SupportAnswer

IDX = HelpCenterIndex()


def top_article(q):
    return IDX.search(q, k=1)[0][0].id.split("#")[0]


def test_passages_loaded():
    ps = load_passages()
    assert len({p.id.split("#")[0] for p in ps}) == 15
    assert all(p.text for p in ps)


@pytest.mark.parametrize("q,article", [
    ("Can I get a refund on my annual plan?", "billing-refunds"),
    ("forgot my password, reset link expired", "account-password-reset"),
    ("lost my phone, need to reset two-factor", "account-2fa"),
    ("does SSO work with Okta on the Team plan", "account-sso"),
    ("webhook retries and signature header", "integrations-api-webhooks"),
    ("card declined, workspace is read-only", "billing-failed-payment"),
])
def test_search_finds_right_article(q, article):
    assert top_article(q) == article


def test_uncited_answer_rejected():
    with pytest.raises(ValidationError):
        SupportAnswer(reply="Sure", citations=[], category="billing", escalate=False)


def test_escalation_needs_reason():
    with pytest.raises(ValidationError):
        SupportAnswer(reply="Passing to the team", category="other", escalate=True)
    ok = SupportAnswer(reply="Passing to the team", category="other", escalate=True, escalate_reason="not in help center")
    assert ok.escalate


def test_citation_check(monkeypatch):
    from support_agent import agent
    from support_agent.schemas import Citation
    monkeypatch.setattr(agent, "INDEX", IDX)  # Lumaroo index, whichever knowledge base the agent defaults to
    good = SupportAnswer(reply="x", category="billing", escalate=False,
                         citations=[Citation(passage_id="billing-refunds#2", quote="refunded in full within 14 days")])
    bad = SupportAnswer(reply="x", category="billing", escalate=False,
                        citations=[Citation(passage_id="billing-refunds#2", quote="refunded within 60 days")])
    assert agent.check_citations(good) == []
    assert agent.check_citations(bad) == ["quote not found in billing-refunds#2"]
