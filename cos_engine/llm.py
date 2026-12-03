"""One OpenRouter chat call with usage tracking. data_collection=deny so providers may not train on client chats."""
from __future__ import annotations

import json
import os
import re
import time

import openai
from openai import OpenAI

MODEL = os.getenv("COS_MODEL", "deepseek/deepseek-v4-flash")
RETRY_DELAYS = (1, 2, 4)  # seconds; exponential backoff for brief API outages


def _retryable(err: Exception) -> bool:
    """Retry only rate limits (429), server errors (5xx), timeouts and dropped connections."""
    if isinstance(err, (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)):
        return True
    return isinstance(err, openai.APIStatusError) and err.status_code >= 500


class LLM:
    def __init__(self, model: str = MODEL):
        self.model = model
        self._client = None
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "retries": 0}
        self.retry_log: list[dict] = []  # one trace event per retry

    def _api(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                                  api_key=os.environ["OPENROUTER_API_KEY"], max_retries=0)
        return self._client

    def chat(self, system: str, user: str, max_tokens: int = 4000) -> str:
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                resp = self._api().chat.completions.create(
                    model=self.model, temperature=0, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    extra_body={"provider": {"data_collection": "deny"}, "usage": {"include": True},
                                "reasoning": {"enabled": os.getenv("COS_REASONING", "0") == "1"}})
                break
            except Exception as err:  # noqa: BLE001 - filtered by _retryable
                if attempt == len(RETRY_DELAYS) or not _retryable(err):
                    raise
                delay = RETRY_DELAYS[attempt]
                self.usage["retries"] += 1
                self.retry_log.append({"event": "llm_retry", "attempt": attempt + 1,
                                       "error": type(err).__name__, "delay_s": delay})
                time.sleep(delay)
        self.usage["calls"] += 1
        u = resp.usage
        if u:
            self.usage["input_tokens"] += u.prompt_tokens
            self.usage["output_tokens"] += u.completion_tokens
            self.usage["cost"] += float(getattr(u, "cost", 0) or (u.model_extra or {}).get("cost", 0) or 0)
        return resp.choices[0].message.content or ""

    def json(self, system: str, user: str, max_tokens: int = 4000):
        """Ask for JSON and parse the first object/list in the reply; None if unparseable."""
        text = self.chat(system, user, max_tokens)
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        try:
            return json.loads(m.group(1)) if m else None
        except json.JSONDecodeError:
            return None
