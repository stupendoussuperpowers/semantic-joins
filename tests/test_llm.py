import io
import json

import pytest

from semjoin import llm as llm_mod
from semjoin.llm import OllamaClient, parse_switch


@pytest.fixture
def fake_ollama(monkeypatch):
    """Capture request bodies; reply with the given token counts."""
    sent = []
    reply = {"prompt_eval_count": 10, "eval_count": 5}

    def urlopen(req, timeout):
        sent.append(json.loads(req.data))
        body = {"message": {"content": "{}"}, **reply}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", urlopen)
    for var in ("SEMJOIN_OLLAMA_THINK", "SEMJOIN_OLLAMA_NUM_CTX", "SEMJOIN_OLLAMA_MODEL"):
        monkeypatch.delenv(var, raising=False)
    return sent, reply


def test_think_sent_only_when_set(fake_ollama, monkeypatch):
    sent, _ = fake_ollama
    OllamaClient().complete("p")
    OllamaClient(think=False).complete("p")
    monkeypatch.setenv("SEMJOIN_OLLAMA_THINK", "on")
    OllamaClient().complete("p")
    assert "think" not in sent[0]
    assert sent[1]["think"] is False
    assert sent[2]["think"] is True
    assert sent[0]["options"]["num_ctx"] == 16384


def test_settings_record_resolved_defaults(fake_ollama):
    assert OllamaClient(think=False).settings() == {
        "model": "qwen2.5:7b", "url": "http://localhost:11434", "num_ctx": 16384, "think": False,
    }


def test_warns_when_context_is_full(fake_ollama, capsys):
    _, reply = fake_ollama
    client = OllamaClient(num_ctx=100)
    resp = client.complete("p")
    assert (resp.prompt_tokens, resp.completion_tokens) == (10, 5)
    assert capsys.readouterr().err == ""
    reply.update(prompt_eval_count=90, eval_count=10)
    client.complete("p")
    assert "filled its context" in capsys.readouterr().err


def test_parse_switch():
    assert parse_switch("ON") is True and parse_switch("off") is False
    with pytest.raises(ValueError):
        parse_switch("maybe")
