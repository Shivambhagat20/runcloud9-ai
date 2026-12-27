"""Tolerant claim parsing, the single retry, and model call limits (no real LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app import llm
from app.chat import generator as chat
from app.claims import CLAIM_SHAPE, MECHANISM_RULE, SLOT_RULE, parse_claims
from app.models import AIContext, ChatTurn
from app.postmortem import generator as postmortem
from app.postmortem.prompt import system_prompt
from app.reel import generator as reel

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
USAGE = {"promptTokens": 10, "completionTokens": 4, "totalTokens": 14}
VALID = {"scope": "component", "aspect": "what", "text": "ok", "grounding": "authored"}
WRONG_SHAPE = {"claim": "x", "grounding": "authored"}


class _Catalog:
    def fetch(self) -> dict[str, Any]:
        return {"catalogVersion": "2", "rules": []}


def _context() -> AIContext:
    raw = json.loads((FIXTURES_DIR / "clean.json").read_text(encoding="utf-8"))
    return AIContext.model_validate(raw)


def _fake(*contents: str):
    calls: list[dict[str, Any]] = []
    replies = iter(contents)

    def complete(**kwargs: Any) -> tuple[str, dict[str, int]]:
        calls.append(kwargs)
        return next(replies), USAGE

    return complete, calls


def _chat(complete):
    turns = [ChatTurn(role="user", content="What is p99?")]
    return chat.generate_chat(_context(), turns, _Catalog(), complete_fn=complete)


def test_parse_claims_drops_invalid_keeps_valid() -> None:
    claims, dropped = parse_claims([VALID, WRONG_SHAPE])
    assert [c.text for c in claims] == ["ok"]
    assert dropped == 1


def test_parse_claims_none_and_non_list() -> None:
    assert parse_claims(None) == ([], 0)
    assert parse_claims("nope") == ([], 1)


def test_chat_tolerates_wrong_claim_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    complete, _ = _fake(json.dumps({"reply": "p99 is 24 ms", "claims": [WRONG_SHAPE]}))
    out = _chat(complete)
    assert out.status == "ok"
    assert out.reply == "p99 is 24 ms"
    assert out.claims == []


def test_chat_retries_once_on_empty_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    complete, calls = _fake("", json.dumps({"reply": "hi", "claims": []}))
    out = _chat(complete)
    assert out.reply == "hi"
    assert len(calls) == 2
    assert out.usage.total_tokens == 28


def test_chat_raises_after_second_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    complete, calls = _fake("", "not json", "never")
    with pytest.raises(ValueError):
        _chat(complete)
    assert len(calls) == 2


def test_postmortem_tolerates_wrong_claim_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    complete, _ = _fake(json.dumps({"summary": "s", "claims": [VALID, WRONG_SHAPE]}))
    out = postmortem.generate_postmortem(_context(), _Catalog(), complete_fn=complete)
    assert out.summary == "s"
    assert len(out.claims) == 1


def test_each_route_limits_output_and_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    chat_fn, chat_calls = _fake(json.dumps({"reply": "hi"}))
    pm_fn, pm_calls = _fake(json.dumps({"summary": "s"}))
    reel_fn, reel_calls = _fake(json.dumps({"captions": []}))

    _chat(chat_fn)
    postmortem.generate_postmortem(_context(), _Catalog(), complete_fn=pm_fn)
    reel.generate_reel_captions(_context(), [], complete_fn=reel_fn)

    got = [(c[0]["max_tokens"], c[0]["timeout"]) for c in (chat_calls, pm_calls, reel_calls)]
    assert got == [(2000, 60.0), (32000, 150.0), (1500, 60.0)]


def test_each_route_sets_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    """A route with no thinking setting gets the model default, which can use all of max_tokens."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    chat_fn, chat_calls = _fake(json.dumps({"reply": "hi"}))
    pm_fn, pm_calls = _fake(json.dumps({"summary": "s"}))
    reel_fn, reel_calls = _fake(json.dumps({"captions": []}))

    _chat(chat_fn)
    postmortem.generate_postmortem(_context(), _Catalog(), complete_fn=pm_fn)
    reel.generate_reel_captions(_context(), [], complete_fn=reel_fn)

    assert chat_calls[0]["thinking"] == {"type": "disabled"}
    assert reel_calls[0]["thinking"] == {"type": "disabled"}
    assert pm_calls[0]["reasoning_effort"] == "high"
    assert "thinking" not in pm_calls[0]


def test_complete_json_forwards_thinking_and_logs_tokens(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    seen: dict[str, Any] = {}

    def completion(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return _response('{"reply": "x"}')

    monkeypatch.setattr(llm, "completion", completion)
    with caplog.at_level("INFO", logger="app.llm"):
        llm.complete_json_with_usage([], max_tokens=800, **llm.THINKING_OFF)
    assert seen["thinking"] == {"type": "disabled"}
    assert "max_tokens=800 prompt_tokens=3 completion_tokens=2" in caplog.text


@pytest.mark.parametrize(
    ("setting", "want_thinking", "want_effort"),
    [
        (llm.THINKING_OFF, {"type": "disabled"}, None),
        ({"reasoning_effort": "high"}, {"type": "adaptive"}, "high"),
    ],
)
def test_litellm_sends_thinking_setting_to_anthropic(
    setting: dict[str, Any], want_thinking: dict[str, str], want_effort: str | None
) -> None:
    """Build the Anthropic request body offline. Fails if a LiteLLM upgrade drops the setting."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    model = llm.DEFAULT_MODEL.removeprefix("anthropic/")
    config = AnthropicConfig()
    optional = config.map_openai_params(
        non_default_params={"response_format": {"type": "json_object"}, "max_tokens": 800, **setting},
        optional_params={},
        model=model,
        drop_params=False,
    )
    body = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(optional),
        litellm_params={},
        headers={},
    )
    assert body["thinking"]["type"] == want_thinking["type"]
    assert (body.get("output_config") or {}).get("effort") == want_effort


def _response(content: str | None, tool_calls: list[Any] | None = None) -> Any:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = {"prompt_tokens": 3, "completion_tokens": 2}
    return SimpleNamespace(choices=[choice], usage=usage)


def test_complete_json_empty_content_uses_tool_call_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    call = SimpleNamespace(function=SimpleNamespace(arguments='{"reply": "x"}'))

    def completion(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return _response("", [call])

    monkeypatch.setattr(llm, "completion", completion)
    content, usage = llm.complete_json_with_usage([])
    assert content == '{"reply": "x"}'
    assert usage["totalTokens"] == 5
    assert (seen["timeout"], seen["num_retries"]) == (60.0, 0)


def test_complete_json_blank_content_raises_with_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "completion", lambda **_: _response("  "))
    with pytest.raises(llm.EmptyContentError, match="finish_reason=stop") as err:
        llm.complete_json_with_usage([])
    assert err.value.usage["totalTokens"] == 5


def test_prompts_share_claim_shape() -> None:
    assert CLAIM_SHAPE in chat._SYSTEM_PROMPT
    assert CLAIM_SHAPE in system_prompt(_context())


def test_every_prompt_explains_fact_slots() -> None:
    for prompt in (chat._SYSTEM_PROMPT, system_prompt(_context()), reel._SYSTEM_PROMPT):
        assert SLOT_RULE in prompt
        assert MECHANISM_RULE in prompt


def test_free_text_takes_fact_slots() -> None:
    prompts = {
        chat._SYSTEM_PROMPT: ['"reply"'],
        system_prompt(_context()): ['"summary"', '"insufficient_evidence"'],
        reel._SYSTEM_PROMPT: ['"throughline"'],
    }
    for prompt, keys in prompts.items():
        assert f"The slot rules apply to {' and '.join(keys)} too." in prompt
        assert "Fact slots belong only in claim text" not in prompt
        assert "ever put a slot" not in prompt
    assert (chat.PROMPT_VERSION, reel.PROMPT_VERSION) == ("chat-v5", "reel-captions-v4")
