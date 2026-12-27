"""Model, effort, token limit and timeout of the post-mortem call (no real LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import litellm
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from app import llm
from app.models import AIContext
from app.postmortem import generator

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


class _Catalog:
    def fetch(self) -> dict[str, Any]:
        return {"catalogVersion": "2", "rules": []}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("POSTMORTEM_MODEL", raising=False)
    monkeypatch.delenv("POSTMORTEM_EFFORT", raising=False)


def _generate(complete: Any, **kwargs: Any) -> Any:
    raw = json.loads((FIXTURES_DIR / "clean.json").read_text(encoding="utf-8"))
    context = AIContext.model_validate(raw)
    return generator.generate_postmortem(context, _Catalog(), complete_fn=complete, **kwargs)


def _sent(**kwargs: Any) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []

    def complete(**call: Any) -> tuple[str, dict[str, int]]:
        calls.append(call)
        return '{"summary": "ok"}', {}

    _generate(complete, **kwargs)
    return calls[0]


def test_defaults() -> None:
    sent = _sent()
    got = (sent["model"], sent["reasoning_effort"], sent["max_tokens"], sent["timeout"])
    assert got == ("anthropic/claude-haiku-5-5", "high", 32000, 150.0)
    assert "thinking" not in sent


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTMORTEM_MODEL", "test/other")
    monkeypatch.setenv("POSTMORTEM_EFFORT", "low")
    sent = _sent()
    assert (sent["model"], sent["reasoning_effort"]) == ("test/other", "low")
    assert _sent(model="test/argument")["model"] == "test/argument"


@pytest.mark.parametrize("value", ["", "extreme", "none"])
def test_unusable_effort_falls_back_to_high_with_one_warning(
    value: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("POSTMORTEM_EFFORT", value)
    with caplog.at_level("WARNING", logger="app.postmortem.generator"):
        assert _sent()["reasoning_effort"] == "high"
    assert len(caplog.records) == 1


def _client(handler: Any) -> HTTPHandler:
    return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_request_that_litellm_sends() -> None:
    """The whole call through LiteLLM, up to the HTTP request. Nothing leaves the process."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": '{"summary": "ok"}'}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }
        return httpx.Response(200, json=reply)

    def complete(**kwargs: Any) -> tuple[str, dict[str, int]]:
        return llm.complete_json_with_usage(client=_client(handler), api_key="test-key", **kwargs)

    assert _generate(complete).summary == "ok"
    body = json.loads(requests[0].content)
    assert body["thinking"]["type"] == "adaptive"
    assert body["output_config"]["effort"] == "high"
    assert body["max_tokens"] == 32000
    assert body.get("output_format") or body["output_config"].get("format")
    assert not body.get("stream")
    assert requests[0].extensions["timeout"]["read"] == 150.0


def test_timed_out_call_is_not_repeated() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    def complete(**kwargs: Any) -> tuple[str, dict[str, int]]:
        return llm.complete_json_with_usage(client=_client(handler), api_key="test-key", **kwargs)

    with pytest.raises(litellm.Timeout):
        _generate(complete)
    assert len(calls) == 1
