"""LLM.chat retries 429/5xx/timeouts with 1s/2s/4s backoff and gives up on other errors."""
from types import SimpleNamespace

import httpx
import openai
import pytest

from cos_engine import llm as llm_mod


def _status_err(cls, code):
    req = httpx.Request("POST", "https://x")
    return cls("err", response=httpx.Response(code, request=req), body=None)


class FakeClient:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **_):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


@pytest.fixture
def sleeps(monkeypatch):
    seen = []
    monkeypatch.setattr(llm_mod.time, "sleep", seen.append)
    return seen


def make(errors):
    m = llm_mod.LLM(model="x")
    m._client = FakeClient(errors)
    return m


def test_retries_429_and_500_then_succeeds(sleeps):
    m = make([_status_err(openai.RateLimitError, 429), _status_err(openai.InternalServerError, 503)])
    assert m.chat("s", "u") == "ok"
    assert sleeps == [1, 2]
    assert m.usage["retries"] == 2 and m._client.calls == 3
    assert [e["error"] for e in m.retry_log] == ["RateLimitError", "InternalServerError"]


def test_gives_up_after_three_retries(sleeps):
    m = make([_status_err(openai.InternalServerError, 500)] * 4)
    with pytest.raises(openai.InternalServerError):
        m.chat("s", "u")
    assert sleeps == [1, 2, 4] and m._client.calls == 4


def test_no_retry_on_client_error(sleeps):
    m = make([_status_err(openai.BadRequestError, 400)])
    with pytest.raises(openai.BadRequestError):
        m.chat("s", "u")
    assert sleeps == [] and m.usage["retries"] == 0
