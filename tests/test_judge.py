from types import SimpleNamespace

import pytest

from rag import judge
from rag.agent_rag import evaluate
from rag.metrics import generation

MESSAGES = [{"role": "user", "content": "hi"}]
JUDGE_VARS = ["JUDGE_MODEL", "JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_TIMEOUT"]


@pytest.fixture
def fake_openai(monkeypatch):
    made = {}
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content='{"score": 1.0}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            made.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    monkeypatch.setattr(judge, "OpenAI", FakeOpenAI)
    for name in JUDGE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    judge._client.cache_clear()
    yield made, sent
    judge._client.cache_clear()


def test_defaults_to_groq(fake_openai):
    made, sent = fake_openai

    judge.judge(MESSAGES)

    assert (made["base_url"], made["api_key"], made["timeout"], sent["model"]) == (
        "https://api.groq.com/openai/v1",
        "groq-key",
        180.0,
        "openai/gpt-oss-120b",
    )


def test_env_vars_change_the_judge(fake_openai, monkeypatch):
    made, sent = fake_openai
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "judge-key")
    monkeypatch.setenv("JUDGE_TIMEOUT", "5")

    judge.judge(MESSAGES)

    assert (made["base_url"], made["api_key"], made["timeout"], sent["model"]) == (
        "https://example.com/v1",
        "judge-key",
        5.0,
        "openai/gpt-oss-20b",
    )


def test_returns_the_reply_message(fake_openai):
    assert judge.judge(MESSAGES).content == '{"score": 1.0}'


def test_metrics_use_the_shared_judge_by_default(monkeypatch):
    reply = SimpleNamespace(content='{"score": 0.8, "relevant": true}')
    monkeypatch.setattr(generation, "default_judge", lambda messages: reply)

    assert generation.evaluate_relevance("q", "a")["score"] == 0.8


def test_a_judge_passed_in_wins(monkeypatch):
    def broken(messages):
        raise RuntimeError("default judge should not run")

    monkeypatch.setattr(generation, "default_judge", broken)
    reply = SimpleNamespace(content='{"score": 0.3, "relevant": false}')

    assert generation.evaluate_relevance("q", "a", judge=lambda m: reply)["score"] == 0.3


def test_evaluate_uses_the_shared_judge():
    assert evaluate.groq_judge is judge.judge
