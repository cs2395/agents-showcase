"""Help-center search. Splits each article into short passages so citations point at one checkable passage.

Modes: "bm25" (keyword), "vector" (dense embeddings, cosine), "hybrid" (both, fused with Reciprocal Rank Fusion).
RRF: score(p) = sum over rankers of 1 / (60 + rank). It needs no score normalisation, so keyword and
meaning rankings can be mixed safely."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

HELP_DIR = Path(__file__).resolve().parents[2] / "help_center"
_WORD = re.compile(r"[a-z0-9$%.]+")
_STOP = {"the", "a", "an", "to", "of", "and", "or", "is", "are", "i", "my", "we", "our", "you", "your",
         "can", "do", "does", "how", "what", "in", "on", "for", "it", "be", "with", "if", "at", "this", "that"}


@dataclass(frozen=True)
class Passage:
    id: str          # e.g. "billing-refunds#2"
    article: str     # article title
    text: str
    context: str = ""  # extra words used only for search (e.g. the message being replied to), never quoted
    tenant: str = "lumaroo"  # which customer owns this passage; search never crosses tenants


def _stem(w: str) -> str:
    # tiny stemmer: "stools"->"stool", "shipping"->"ship", "agreed"->"agre" (same for query and docs)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 3 and w[-1] == w[-2] else w


def tokenize(text: str) -> list[str]:
    words = (w.strip(".") for w in _WORD.findall(text.lower()))
    return [_stem(w) for w in words if w and w not in _STOP]


def load_passages(help_dir: Path = HELP_DIR) -> list[Passage]:
    """One passage per sentence-line (bullet lists stay with their intro), so each citation is short and checkable."""
    out: list[Passage] = []
    for path in sorted(help_dir.glob("*.md")):
        lines = path.read_text().strip().splitlines()
        title = lines[0].lstrip("# ").strip()
        blocks: list[str] = []
        for line in (l.strip() for l in lines[1:]):
            if not line:
                continue
            line = line.replace("**", "")  # drop markdown bold so quotes match plain text
            if line.startswith("- ") and blocks:
                blocks[-1] += " " + line   # keep a bullet list with the sentence that introduces it
            else:
                blocks.append(line)
        for i, b in enumerate(blocks, 1):
            out.append(Passage(id=f"{path.stem}#{i}", article=title, text=b))
    return out


class HelpCenterIndex:
    def __init__(self, passages: list[Passage] | None = None):
        self.passages = passages or load_passages()
        # title words count 3x so "SSO" finds the SSO article before one that only mentions SSO
        self._bm25 = BM25Okapi([tokenize(p.article) * 3 + tokenize(p.text) + tokenize(p.context) for p in self.passages])

    def _allowed(self, ranking: list[int], tenant: str | None) -> list[int]:
        # tenant filter is applied to the candidate list before top-k, so another tenant's passage can never be returned
        return ranking if tenant is None else [i for i in ranking if self.passages[i].tenant == tenant]

    def search(self, query: str, k: int = 4, tenant: str | None = None) -> list[tuple[Passage, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        order = self._allowed(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True), tenant)
        return [(self.passages[i], float(scores[i])) for i in order[:k] if scores[i] > 0]

    def rank_bm25(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return [i for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True) if scores[i] > 0]

    def get(self, passage_id: str) -> Passage | None:
        return next((p for p in self.passages if p.id == passage_id), None)


RRF_K = 60


class HybridIndex(HelpCenterIndex):
    """BM25 + dense-vector search fused with RRF. mode = "bm25" | "vector" | "hybrid"."""

    def __init__(self, passages: list[Passage] | None = None, embedder=None, mode: str = "hybrid"):
        super().__init__(passages)
        from .embeddings import Embedder
        self.mode = mode
        self.embedder = embedder or Embedder()
        self._docs = [f"{p.article}. {p.text}" for p in self.passages]
        self._vecs = self.embedder.embed(self._docs)

    def rank_vector(self, query: str) -> list[int]:
        from .embeddings import cosine
        q = self.embedder.embed([query])[0]
        sims = [cosine(q, v) for v in self._vecs]
        return sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)

    def ranked(self, query: str, mode: str | None = None) -> list[int]:
        mode = mode or self.mode
        if mode == "bm25":
            return self.rank_bm25(query)
        if mode == "vector":
            return self.rank_vector(query)
        fused: dict[int, float] = {}
        for ranking in (self.rank_bm25(query), self.rank_vector(query)):
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def search(self, query: str, k: int = 4, mode: str | None = None, tenant: str | None = None) -> list[tuple[Passage, float]]:
        return [(self.passages[i], 0.0) for i in self._allowed(self.ranked(query, mode), tenant)[:k]]


_CHAT_LINE = re.compile(r"^\[(?P<ts>[^\]]+)\] (?P<who>[^:]+): (?P<text>.*)$")


def load_chat_passages(path: Path) -> list[Passage]:
    """One passage per WhatsApp message, id = msg#<n>, so an answer can cite the exact message."""
    out: list[Passage] = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        m = _CHAT_LINE.match(line)
        if m:
            # a reply like "Yes, 15 business days" only makes sense with the question before it
            prev = out[-1].text if out else ""
            out.append(Passage(id=f"msg#{n}", article=f"{m['ts']} {m['who']}", text=m["text"], context=prev))
    return out
