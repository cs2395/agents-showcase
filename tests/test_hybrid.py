"""Hybrid retrieval runs offline from the committed embedding cache (no API key needed)."""
from support_agent.retrieval import HybridIndex, RRF_K


def test_rrf_fuses_both_rankings():
    idx = HybridIndex()
    q = "How much does each user cost per month?"  # cached paraphrase query
    fused = idx.ranked(q, "hybrid")
    bm25, vec = idx.rank_bm25(q), idx.rank_vector(q)
    top = fused[0]
    score = lambda i: sum(1 / (RRF_K + r.index(i) + 1) for r in (bm25, vec) if i in r)
    assert all(score(top) >= score(i) for i in fused[:10])


def test_vector_finds_paraphrase_bm25_misses():
    idx = HybridIndex()
    q = "How do I stop paying for this and end our account?"
    top3 = [idx.passages[i].id.split("#")[0] for i in idx.ranked(q, "vector")[:3]]
    assert "account-cancel" in top3
