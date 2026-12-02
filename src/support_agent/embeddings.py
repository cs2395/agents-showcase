"""Dense embeddings via OpenRouter (OpenAI-compatible /embeddings), with an on-disk cache.

The cache (data/embeddings/<model>.json) is committed, so tests and CI search the help center
without network calls; only new text (e.g. a live query) is embedded at run time.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from openai import OpenAI

EMBED_MODEL = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "embeddings"


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Embedder:
    def __init__(self, model: str = EMBED_MODEL, cache_dir: Path = CACHE_DIR):
        self.model = model
        self.path = cache_dir / f"{model.replace('/', '__')}.json"
        self.cache: dict[str, list[float]] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self._client = None

    def _api(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                                  api_key=os.environ["OPENROUTER_API_KEY"])
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if _key(t) not in self.cache]
        for i in range(0, len(missing), 64):  # batch API calls
            batch = missing[i:i + 64]
            resp = self._api().embeddings.create(model=self.model, input=batch)
            for t, d in zip(batch, resp.data):
                self.cache[_key(t)] = [round(x, 5) for x in d.embedding]
        return [self.cache[_key(t)] for t in texts]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)
