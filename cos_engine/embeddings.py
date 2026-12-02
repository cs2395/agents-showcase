"""Dense embeddings via OpenRouter's OpenAI-compatible /embeddings endpoint, cached on disk.

The cache lives OUTSIDE git (COS_CACHE_DIR, default ~/.cache/cos_engine) because the vectors are
computed from client messages. Only text not yet cached is sent to the API.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from openai import OpenAI

EMBED_MODEL = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
CACHE_DIR = Path(os.getenv("COS_CACHE_DIR", Path.home() / ".cache" / "cos_engine"))


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Embedder:
    def __init__(self, model: str = EMBED_MODEL, cache_dir: Path = CACHE_DIR):
        self.model = model
        self.path = Path(cache_dir) / f"{model.replace('/', '__')}.json"
        self.cache: dict[str, list[float]] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self._client = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if _key(t) not in self.cache]
        if missing and self._client is None:
            self._client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                                  api_key=os.environ["OPENROUTER_API_KEY"])
        for i in range(0, len(missing), 64):
            batch = missing[i:i + 64]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            for t, d in zip(batch, resp.data):
                self.cache[_key(t)] = [round(x, 5) for x in d.embedding]
        if missing:
            self.save()
        return [self.cache[_key(t)] for t in texts]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)
