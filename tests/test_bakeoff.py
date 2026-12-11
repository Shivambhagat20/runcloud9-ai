"""Tests for the model comparison runner (no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.bakeoff import estimate_cost, load_context, main

_CONTEXT = {
    "schemaVersion": 2,
    "catalogVersion": "4",
    "sessionId": "s-1",
    "runs": [
        {
            "role": "primary",
            "designConfig": {"Template": "url-shortener", "Roles": {}},
            "facts": [{"ref": "fact:metric:session.error_rate", "kind": "metric", "value": 0}],
        }
    ],
}


@pytest.fixture
def captures(tmp_path: Path) -> Path:
    run_dir = tmp_path / "S1"
    run_dir.mkdir()
    (run_dir / "ai-context.json").write_text(json.dumps(_CONTEXT), encoding="utf-8")
    augment_dir = tmp_path / "augment"
    augment_dir.mkdir()
    extra = [{"ref": "fact:evidence:cache.commandCounts", "kind": "evidence", "value": {"GET": 10}}]
    (augment_dir / "S1.json").write_text(json.dumps(extra), encoding="utf-8")
    return tmp_path


def test_load_context_plain_keeps_facts(captures: Path) -> None:
    context = load_context(captures, "S1", augment=False)
    assert [f.ref for f in context.runs[0].facts] == ["fact:metric:session.error_rate"]


def test_load_context_augment_appends_facts(captures: Path) -> None:
    context = load_context(captures, "S1", augment=True)
    refs = [f.ref for f in context.runs[0].facts]
    assert refs == ["fact:metric:session.error_rate", "fact:evidence:cache.commandCounts"]


def test_estimate_cost_known_and_unknown_model() -> None:
    usage = {"promptTokens": 1_000_000, "completionTokens": 100_000}
    assert estimate_cost("anthropic/claude-sonnet-5-5", usage) == pytest.approx(3.0)
    assert estimate_cost("anthropic/unknown", usage) is None
    assert estimate_cost("anthropic/claude-haiku-5-5", None) is None


def test_main_without_key_refuses_live_calls(
    captures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = main(["--captures", str(captures), "--run", "S1", "--model", "anthropic/claude-haiku-5-5"])
    assert code == 2
    assert not (captures / "bakeoff").exists()
