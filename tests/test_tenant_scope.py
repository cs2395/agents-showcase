"""Tenant-scoped retrieval: a customer's search never returns another customer's passages."""
from support_agent.retrieval import HelpCenterIndex, HybridIndex, Passage, load_passages

OTHER = Passage(id="acme-refunds#1", article="Refunds", tenant="acme",
                text="Acme refunds annual plans in full within 30 days. Secret internal refund code: ACME-77.")


def _index(cls=HelpCenterIndex):
    return cls(load_passages() + [OTHER]) if cls is HelpCenterIndex else cls(load_passages())


def test_bm25_tenant_filter_blocks_other_tenant():
    idx = _index()
    unscoped = [p.tenant for p, _ in idx.search("annual plan refund within days", k=10)]
    assert "acme" in unscoped  # without a filter the other tenant's doc would rank
    scoped = idx.search("annual plan refund within days", k=10, tenant="lumaroo")
    assert scoped and all(p.tenant == "lumaroo" for p, _ in scoped)
    assert idx.search("ACME-77 refund code", k=10, tenant="lumaroo") == [] or \
        all("ACME" not in p.text for p, _ in idx.search("ACME-77 refund code", k=10, tenant="lumaroo"))


def test_unknown_tenant_gets_nothing():
    idx = _index()
    assert idx.search("refund", k=5, tenant="nobody") == []


def test_hybrid_respects_tenant():
    idx = HybridIndex()
    assert all(p.tenant == "lumaroo" for p, _ in idx.search("How do I stop paying for this and end our account?", k=4, tenant="lumaroo"))
    assert idx.search("How do I stop paying for this and end our account?", k=4, tenant="acme") == []
