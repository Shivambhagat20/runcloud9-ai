"""Reading wrapped JSON replies, and the post-mortem reply schema (no real LLM)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from litellm import BadRequestError
from litellm.llms.anthropic.chat.transformation import AnthropicConfig

from app import llm
from app.json_reply import extract_json_object
from app.postmortem import generator as postmortem
from app.postmortem.schema import POSTMORTEM_RESPONSE_FORMAT

_WANT = {"summary": "ok", "claims": [{"text": "p99 {fact:metric:a} } {"}]}
_BARE = '{"summary": "ok", "claims": [{"text": "p99 {fact:metric:a} } {"}]}'


@pytest.mark.parametrize(
    "reply",
    [
        _BARE,
        f"\n  {_BARE}  \n",
        f"```json\n{_BARE}\n```",
        f"```\n{_BARE}\n```",
        f"```json\r\n{_BARE}\r\n```",
        f"Here is the analysis:\n{_BARE}",
        f"{_BARE}\n\nI used slots such as {{fact:metric:a}}.",
        f"Slots look like {{fact:metric:a}}.\n```json\n{_BARE}\n```\nDone.",
    ],
    ids=[
        "bare",
        "whitespace",
        "json fence",
        "plain fence",
        "crlf fence",
        "prose before",
        "prose with braces after",
        "prose with braces before a fence",
    ],
)
def test_extracts_the_object(reply: str) -> None:
    assert extract_json_object(reply, route="test") == _WANT


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I cannot answer that.",
        '[{"summary": "ok"}]',
        '```json\n[{"summary": "ok"}]\n```',
        # Cut off at max_tokens. The inner claim must not become the payload.
        '{"claims": [{"text": "a"}, {"text": "b',
    ],
    ids=["empty", "prose only", "array", "fenced array", "cut off"],
)
def test_rejects_a_reply_without_one_object(reply: str) -> None:
    with pytest.raises(ValueError):
        extract_json_object(reply, route="test")


def test_failure_logs_the_route_and_a_short_preview(caplog: pytest.LogCaptureFixture) -> None:
    reply = "Sorry, " + "x" * 500
    with caplog.at_level("WARNING", logger="app.json_reply"), pytest.raises(ValueError):
        extract_json_object(reply, route="postmortem")
    assert f"postmortem reply is not a JSON object: length={len(reply)}" in caplog.text
    assert "x" * 193 in caplog.text
    assert "x" * 194 not in caplog.text


def _response(content: str) -> Any:
    message = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage={"prompt_tokens": 3, "completion_tokens": 2})


def _bad_request() -> BadRequestError:
    return BadRequestError(message="Schema is too complex", model="m", llm_provider="anthropic")


def test_rejected_schema_is_retried_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    formats: list[str] = []

    def completion(**kwargs: Any) -> Any:
        formats.append(kwargs["response_format"]["type"])
        if len(formats) == 1:
            raise _bad_request()
        return _response('{"summary": "ok"}')

    monkeypatch.setattr(llm, "completion", completion)
    content, _usage = llm.complete_json_with_usage(
        [], response_format=POSTMORTEM_RESPONSE_FORMAT
    )
    assert content == '{"summary": "ok"}'
    assert formats == ["json_schema", "json_object"]


def test_bad_request_without_a_schema_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def completion(**_kwargs: Any) -> Any:
        calls.append(1)
        raise _bad_request()

    monkeypatch.setattr(llm, "completion", completion)
    with pytest.raises(BadRequestError):
        llm.complete_json_with_usage([])
    assert len(calls) == 1


def test_litellm_sends_the_schema_with_high_effort() -> None:
    """Build the Anthropic request offline. Fails if a LiteLLM upgrade drops the schema."""
    model = postmortem.DEFAULT_MODEL.removeprefix("anthropic/")
    config = AnthropicConfig()
    optional = config.map_openai_params(
        non_default_params={
            "response_format": POSTMORTEM_RESPONSE_FORMAT,
            "max_tokens": postmortem.MAX_OUTPUT_TOKENS,
            "reasoning_effort": postmortem.DEFAULT_EFFORT,
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    headers: dict[str, str] = {}
    body = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(optional),
        litellm_params={},
        headers=headers,
    )
    sent = body.get("output_format") or body["output_config"]["format"]
    assert sent["schema"] == POSTMORTEM_RESPONSE_FORMAT["json_schema"]["schema"]
    assert body["output_config"]["effort"] == "high"
    if "output_format" in body:
        # The API rejects the old field without this header.
        assert "structured-outputs-2025-11-13" in headers["anthropic-beta"]


def test_schema_stays_inside_the_api_limits() -> None:
    optional = 0
    pending = [POSTMORTEM_RESPONSE_FORMAT["json_schema"]["schema"]]
    while pending:
        node = pending.pop()
        if node["type"] == "object":
            assert node["additionalProperties"] is False
            optional += len(set(node["properties"]) - set(node["required"]))
            pending.extend(node["properties"].values())
        elif node["type"] == "array":
            pending.append(node["items"])
        assert "anyOf" not in node
    assert optional <= 24
