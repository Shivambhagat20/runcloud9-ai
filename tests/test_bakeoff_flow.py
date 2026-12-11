"""End-to-end tests of the bake-off commands with a fake model (no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import eval.bakeoff as bakeoff
import eval.bakeoff_judge as judge
import eval.bakeoff_variants as variants

_USAGE = {"promptTokens": 1000, "completionTokens": 100, "totalTokens": 1100}
_REPLY = {
    "claims": [
        {
            "scope": "component",
            "components": ["cache"],
            "aspect": "why",
            "text": "A short TTL kept the hit rate low.",
            "fact_refs": ["fact:metric:session.error_rate"],
            "grounding": "abstained",
        }
    ],
    "summary": "Held.",
    "insufficient_evidence": [],
}
_MODEL = "anthropic/claude-haiku-5-5"


class _Catalog:
    def __init__(self, **_: Any) -> None: ...

    def fetch(self) -> dict[str, Any]:
        return {"catalogVersion": "4", "rules": []}


@pytest.fixture
def captures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    context = {
        "schemaVersion": 2,
        "catalogVersion": "4",
        "sessionId": "s-1",
        "runs": [
            {
                "role": "primary",
                "designConfig": {"Template": "shop", "Roles": {}},
                "facts": [{"ref": "fact:metric:session.error_rate", "kind": "metric", "value": 0}],
            }
        ],
    }
    (tmp_path / "S1").mkdir()
    (tmp_path / "S1" / "ai-context.json").write_text(json.dumps(context), encoding="utf-8")
    (tmp_path / "augment").mkdir()
    (tmp_path / "augment" / "S1.json").write_text(
        json.dumps([{"ref": "fact:evidence:c", "kind": "evidence", "value": {"GET": 10}}]), encoding="utf-8"
    )
    (tmp_path / "augment" / "S1.fixes.json").write_text(
        json.dumps({"fact:evidence:c": {"expiredKeys": 1}}), encoding="utf-8"
    )
    rubric = {
        "S1": {
            "reference": "Held.",
            "points": [{"id": "a", "point": "Held.", "partial": "Half."}],
            "errors": [{"id": "ttl", "claim": "Blames the TTL.", "weight": 1}],
        }
    }
    (tmp_path / "rubric.json").write_text(json.dumps(rubric), encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(bakeoff, "RulesCatalogClient", _Catalog)
    return tmp_path


def _args(captures: Path, *extra: str) -> list[str]:
    return ["--captures", str(captures), "--run", "S1", "--model", _MODEL, "--augment", "--repeat", "2", *extra]


def test_a_second_run_does_not_pay_again(captures: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, dict[str, int]]:
        calls.append(messages[1]["content"])
        return json.dumps(_REPLY), _USAGE

    monkeypatch.setattr(variants, "complete_json_with_usage", fake)
    assert bakeoff.main(_args(captures)) == 0
    assert len(calls) == 2
    assert bakeoff.main(_args(captures)) == 0
    assert len(calls) == 2
    assert bakeoff.main(_args(captures, "--fixed-inputs")) == 0
    assert len(calls) == 4
    assert "expiredKeys" in calls[-1] and "expiredKeys" not in calls[0]


def test_two_failures_in_a_row_stop_the_run(
    captures: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []

    def fail(*_: Any, **__: Any) -> None:
        calls.append(1)
        raise RuntimeError("credit balance is too low")

    monkeypatch.setattr(variants, "complete_json_with_usage", fail)
    assert bakeoff.main(_args(captures, "--repeat", "5")) == 1
    assert len(calls) == 2
    assert "credit balance is too low" in capsys.readouterr().out


def test_subscription_needs_no_key_and_keeps_its_own_files(
    captures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    calls = []

    def fake(*_: Any, **kwargs: Any) -> tuple[str, dict[str, int]]:
        calls.append(kwargs["model"])
        return json.dumps(_REPLY), _USAGE

    def no_api(*_: Any, **__: Any) -> None:
        raise AssertionError("the API route was used")

    monkeypatch.setattr(variants, "complete_json_with_usage", no_api)
    monkeypatch.setattr(bakeoff.claude_code, "complete_json_with_usage", fake)
    assert bakeoff.main(_args(captures, "--subscription")) == 0
    assert calls == [_MODEL, _MODEL]
    names = sorted(p.name for p in (captures / "bakeoff").glob("*.json"))
    assert names[0] == "S1__claude-haiku-5-5@sub__augmented__r1.json"


def _judge_reply(verdict: str) -> str:
    quote = "A short TTL kept the hit rate low." if verdict == "stated" else ""
    return json.dumps(
        {
            "points": [{"id": "a", "verdict": "yes", "quote": "Held."}],
            "known_errors": [{"id": "ttl", "verdict": verdict, "quote": quote}],
            "other_errors": [],
        }
    )


def test_judge_scores_reuses_and_gates(
    captures: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(variants, "complete_json_with_usage", lambda *_, **__: (json.dumps(_REPLY), _USAGE))
    assert bakeoff.main(_args(captures)) == 0
    calls = []

    def fake_judge(*_: Any, **__: Any) -> tuple[str, dict[str, int]]:
        calls.append(1)
        return _judge_reply("stated"), _USAGE

    monkeypatch.setattr(judge, "complete_json_with_usage", fake_judge)
    base = ["--captures", str(captures)]
    assert judge.main([*base, "--match", "*__r*.json"]) == 0
    out = capsys.readouterr().out
    assert "haiku-5-5" in out and "0.00   0.0" in out  # 1 point, 1 penalty, no spread
    assert judge.main(base) == 0
    assert len(calls) == 2

    name = "S1__claude-haiku-5-5__augmented__r1.json"
    manual = captures / "manual_scores.json"
    manual.write_text(json.dumps({name: {"points": {"a": 1}, "errors": ["ttl"]}}), encoding="utf-8")
    assert judge.main([*base, "--calibrate"]) == 0
    manual.write_text(json.dumps({name: {"points": {"a": 0}, "errors": ["ttl"]}}), encoding="utf-8")
    assert judge.main([*base, "--calibrate"]) == 3
