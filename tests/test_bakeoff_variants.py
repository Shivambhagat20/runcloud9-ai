"""Tests for the bake-off input variants and the judge (no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import eval.bakeoff_variants as variants
from app.models import AIContext
from app.postmortem.generator import build_messages
from eval.bakeoff_judge import (
    build_judge_messages,
    clean_judgement,
    judge_one,
    parse_name,
    quote_is_in,
    render_reply,
    score,
)
from eval.bakeoff_judge import main as judge_main
from eval.bakeoff_variants import (
    Variant,
    format_value,
    make_citable,
    make_complete_fn,
    make_context_citable,
    procedure_system_prompt,
    render_design_card,
    render_digest,
    slot_list,
)
from eval.claim_text import format_quantity, is_discarded, render_slots


def _context(cache_strategy: str = "cache-aside") -> AIContext:
    return AIContext.model_validate(
        {
            "schemaVersion": 2,
            "catalogVersion": "4",
            "sessionId": "s-1",
            "runs": [
                {
                    "role": "primary",
                    "designConfig": {
                        "Template": "shop",
                        "Roles": {
                            "cache": [
                                {
                                    "ID": "cache-1",
                                    "Type": "cache",
                                    "Engine": "redis",
                                    "Settings": {"cacheStrategy": cache_strategy},
                                }
                            ],
                            "db": [{"ID": "db-1", "Type": "db", "Engine": "postgresql", "Settings": {}}],
                        },
                    },
                    "facts": [
                        {
                            "ref": "fact:event:cache_hit_low@1",
                            "kind": "event",
                            "value": {"ruleId": "cache_hit_low", "title": "Hit rate low"},
                            "timestamp": "2026-12-09T08:02:46Z",
                        },
                        {
                            "ref": "fact:event:cache_hit_low@2",
                            "kind": "event",
                            "value": {"ruleId": "cache_hit_low", "title": "Hit rate low"},
                            "timestamp": "2026-12-09T08:03:10Z",
                        },
                        {"ref": "fact:metric:cache.cpuUsage.last", "kind": "metric", "value": 0.132, "unit": "cores"},
                        {"ref": "fact:metric:cache.cpuLimit.last", "kind": "metric", "value": 0.125, "unit": "cores"},
                        {"ref": "fact:metric:app-server.p99.last", "kind": "metric", "value": 0.0042, "unit": "s"},
                    ],
                    "events": [
                        {
                            "ruleId": "cache_hit_low",
                            "timestamp": "2026-12-09T08:02:46Z",
                            "narrative": "14 hits and 75 misses.",
                        }
                    ],
                }
            ],
        }
    )


_CATALOG = {"catalogVersion": "4", "rules": []}


def test_variant_tag_and_production() -> None:
    assert Variant().is_production()
    assert Variant(effort="medium", procedure=True, digest=True, design_card=True).tag() == (
        "eff-medium+proc+digest+card"
    )


def test_format_value_rounds_and_converts() -> None:
    assert format_value(0.0042, "s") == "4.2 ms"
    assert format_value(241_591_910, "bytes") == "230 MB"
    assert format_value(0.28, "ratio") == "28%"
    assert format_value(1234.6, None) == "1,235"


def test_digest_collapses_repeats_and_pairs_limits() -> None:
    text = render_digest(_context())
    assert "08:02:46 (+1 more: 08:03:10)" in text
    assert "14 hits and 75 misses." in text
    assert "cache cpuUsage: 0.132 cores of 0.125 cores = 106%" in text
    assert "p99.last=4.2 ms" in text


def test_procedure_prompt_keeps_cache_block_only_for_read_path_cache() -> None:
    assert "Cache read-path model" in procedure_system_prompt(_context("cache-aside"))
    without = procedure_system_prompt(_context("timeline-store"))
    assert "Cache read-path model" not in without
    assert "How to work." in without


def test_complete_fn_rewrites_messages_and_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "shop.yaml").write_text(
        """
description: A shop.
storytelling:
  journeys:
    - method: GET
      path: /catalog
      trafficPercent: 40
      label: Browse
      steps:
        - component: cache
          action: GET catalog
          requires: [cache]
        - component: db
          action: read all products
          onlyWhen: {topology: "!hasCache"}
        - component: cache
          action: write-behind flush
          onlyWhen: {strategy: write-behind}
""",
        encoding="utf-8",
    )
    calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = []
    monkeypatch.setattr(variants, "complete_json_with_usage", lambda m, **kw: calls.append((m, kw)))
    context = _context()
    spec = Variant(effort="high", procedure=True, digest=True, design_card=True)
    complete = make_complete_fn(spec, context, tmp_path, max_tokens=16000)
    complete(build_messages(context, _CATALOG), reasoning_effort="low", max_tokens=8000)

    messages, kwargs = calls[0]
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["max_tokens"] == 16000
    assert "How to work." in messages[0]["content"]
    user = messages[1]["content"]
    assert user.startswith("How this design works (from the template):\nA shop.")
    assert "cache: GET catalog" in user
    assert "read all products" not in user
    assert "write-behind flush" not in user
    assert "Session data (digest" in user
    assert '"sessionId"' not in user
    assert "Rules catalog" in user


def test_fixed_inputs_corrects_text_for_the_design() -> None:
    chain = "working set exceeds effective cache capacity or TTL is too short"
    assert "deleted by a write" in variants.fix_inputs(chain, _context())
    prompt = variants.generator._SYSTEM_PROMPT
    assert "flusher" in prompt
    assert "flusher" not in variants.fix_inputs(prompt, _context())
    assert variants.fix_inputs(prompt, _context("write-behind")) == prompt


def test_design_card_needs_templates_dir() -> None:
    with pytest.raises(ValueError):
        render_design_card(_context(), None)


def test_judge_format_matches_go_renderer() -> None:
    assert format_quantity(0.0042, "s") == "4.2 ms"
    assert format_quantity(0.28, "fraction") == "28%"
    assert format_quantity(241_591_910, "bytes") == "230 MB"
    assert format_quantity(16.04, "rps") == "16/s"
    assert format_quantity(0.132, "cores") == "0.13 cores"


def test_render_slots_fills_fields_and_counts_bad_slots() -> None:
    facts = {
        "fact:trajectory:hit": {"value": {"first": 0.1, "last": 0.95}, "fieldUnits": {"last": "fraction"}},
        "fact:config:cache-1.cacheTtlSeconds": {"value": 60},
    }
    text, bad = render_slots(
        "Hit rate {fact:trajectory:hit#last}, TTL {fact:config:cache-1.cacheTtlSeconds}, {fact:nope}.",
        facts,
    )
    assert text == "Hit rate 95%, TTL 60, [missing value]."
    assert bad == 1


def test_render_reply_drops_claims_that_go_discards() -> None:
    reply = {
        "summary": "Held.",
        "claims": [
            {"aspect": "why", "text": "Cold start."},
            {"aspect": "what", "text": "It had 200 codes."},
            {"aspect": "what", "text": "p99 and db1 were fine, 5xx stayed low."},
            {"aspect": "what", "text": "Bad ref.", "factRefs": ["fact:nope"]},
            {"aspect": "insufficient_evidence", "text": "Maybe 7 seconds."},
        ],
        "insufficientEvidence": ["key count"],
    }
    text, discarded = render_reply(reply, {})
    assert discarded == 2
    assert text == (
        "Summary: Held.\nClaims:\n- [why] Cold start.\n- [what] p99 and db1 were fine, 5xx stayed low.\n"
        "- [insufficient_evidence] Maybe 7 seconds.\nOpen questions (not conclusions):\n- key count"
    )
    assert not is_discarded({"text": "Rate {fact:a}."}, {"fact:a": {"value": 5}})


def test_parse_name() -> None:
    assert parse_name("S6a__claude-haiku-5-5__plain+eff-medium__r2.json") == {
        "run": "S6a",
        "model": "claude-haiku-5-5",
        "variant": "plain+eff-medium",
        "repeat": "r2",
    }


_RUBRIC_RUN = {
    "reference": "Ref text.",
    "points": [{"id": "a", "point": "Held.", "partial": "Half."}, {"id": "b", "point": "Why.", "partial": "Bit."}],
    "errors": [{"id": "ttl", "claim": "Blames the TTL.", "weight": 1}, {"id": "flusher", "claim": "Flusher.", "weight": 2}],
}


def _judgement(ttl: str, ttl_quote: str, flusher: str = "absent", flusher_quote: str = "") -> dict[str, Any]:
    return {
        "points": [
            {"id": "a", "verdict": "yes", "quote": "held"},
            {"id": "(b)", "verdict": "partial", "quote": "why"},
        ],
        "known_errors": [
            {"id": "ttl", "verdict": ttl, "quote": ttl_quote},
            {"id": "flusher", "verdict": flusher, "quote": flusher_quote},
        ],
        "other_errors": [],
    }


def test_score_counts_only_stated_errors_with_a_real_quote() -> None:
    text = "Summary: A short TTL kept the hit rate low. A flusher ran."
    both = score(_judgement("stated", "a short TTL  kept the hit rate low.", "stated", "A flusher ran"), _RUBRIC_RUN, text)
    assert (both.total, both.penalty, both.errors) == (1.5, -3.0, ["ttl", "flusher"])
    hedged = score(_judgement("hedged", "A short TTL"), _RUBRIC_RUN, text)
    assert hedged.penalty == 0
    made_up = score(_judgement("stated", "A short TTL ... (implying the cause)"), _RUBRIC_RUN, text)
    assert (made_up.penalty, made_up.unproven) == (0, 1)
    assert not quote_is_in("", text)


def test_extra_judge_entries_are_ignored() -> None:
    """Sonnet once graded a point e for a run that has points a to d."""
    extra = _judgement("absent", "")
    extra["points"].append({"id": "e", "verdict": "yes", "quote": "held"})
    extra["points"].append({"id": "a", "verdict": "yes", "quote": "held"})
    extra["known_errors"].append({"id": "made_up", "verdict": "stated", "quote": "held"})
    result = score(extra, _RUBRIC_RUN, "held")
    assert (result.points, result.penalty) == ({"a": 1.0, "b": 0.5}, 0)


def test_missing_or_conflicting_entries_are_rejected() -> None:
    short = _judgement("absent", "")
    short["points"].pop()
    conflict = _judgement("absent", "")
    conflict["points"].append({"id": "a", "verdict": "no", "quote": ""})
    for bad in (short, conflict, {}):
        with pytest.raises(ValueError):
            clean_judgement(bad, _RUBRIC_RUN)


def test_judge_asks_again_after_an_unusable_answer() -> None:
    answers = ["not json", json.dumps(_judgement("absent", ""))]
    judgement, usage = judge_one(
        [], "m", _RUBRIC_RUN, lambda *_, **__: (answers.pop(0), {"promptTokens": 10, "completionTokens": 1})
    )
    assert len(judgement["points"]) == 2
    assert usage == {"promptTokens": 20, "completionTokens": 2}
    with pytest.raises(ValueError):
        judge_one([], "m", _RUBRIC_RUN, lambda *_, **__: ("{}", {}))


def test_judge_prompt_holds_key_errors_and_reply() -> None:
    user = build_judge_messages(_RUBRIC_RUN, "Summary: ok")[1]["content"]
    assert "(a) Held.\n    partial: Half." in user
    assert "(flusher) Flusher." in user
    assert "Post-mortem to grade:\nSummary: ok" in user


def test_digest_dates_a_repeated_events_narrative() -> None:
    """The context keeps the narrative of the last event, so it must not look like the first one's."""
    context = _context()
    context.runs[0].events[0]["timestamp"] = "2026-12-09T08:03:10Z"
    text = render_digest(context)
    assert "Hit rate low\" (at 08:03:10): 14 hits" in text
    assert "[fact:event:cache_hit_low@1, fact:event:cache_hit_low@2]" in text


def test_data_notes_fit_the_design() -> None:
    assert "timeline store" not in variants.data_notes(_context())
    assert "timeline store" in variants.data_notes(_context("timeline-store"))
    assert "maxmemory" in variants.data_notes(_context())


_LOAD_FACTS = [
    {"ref": "fact:event:0", "kind": "event", "value": {"kind": "loadgen_start"}, "timestamp": "2026-12-09T08:16:05Z"},
    {"ref": "fact:event:1", "kind": "event", "value": {"ruleId": "low"}, "timestamp": "2026-12-09T08:16:07.2Z"},
    {"ref": "fact:config:cache-1.cacheTtlSeconds", "kind": "config", "value": 60},
    {
        "ref": "fact:config:loadgen.mix.checkout",
        "kind": "config",
        "value": {"method": "POST", "pathTemplate": "/checkout", "weight": 30},
        "fieldUnits": {"weight": "percent"},
    },
    {"ref": "fact:evidence:db", "kind": "evidence", "value": {"full": {"calls": 3803, "meanMs": 3.0}, "note": "x"}},
    {"ref": "fact:metric:db.calls", "kind": "metric", "value": 5},
]


def test_slot_list_gives_every_number_a_unit_and_a_slot() -> None:
    facts = {f["ref"]: f for f in make_citable(_LOAD_FACTS)}
    assert slot_list(facts).splitlines() == [
        "{fact:event:1#secondsAfterLoadStart} = 2 s",
        "{fact:config:cache-1.cacheTtlSeconds} = 60 s",
        "{fact:config:loadgen.mix.checkout#weight} = 30%",
        "{fact:evidence:db#full.calls} = 3803",
        "{fact:evidence:db#full.meanMs} = 3 ms",
    ]
    assert "secondsAfterLoadStart" not in _LOAD_FACTS[1]["value"], "the input facts must not change"


def test_cite_lists_slots_and_cleans_the_refs_of_the_reply() -> None:
    context = _context()
    context.runs[0].facts = [variants.Fact.model_validate(f) for f in _LOAD_FACTS]
    make_context_citable(context)
    sent: list[Any] = []

    def send(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, dict[str, int]]:
        sent.append(messages)
        refs = ["fact:event:1#secondsAfterLoadStart", "fact:event:1", "fact:metric:db.calls"]
        return json.dumps({"claims": [{"text": "a", "fact_refs": refs}, {"text": "b"}]}), {"promptTokens": 1}

    complete = make_complete_fn(Variant(cite=True), context, None, send=send)
    raw, usage = complete(build_messages(context, _CATALOG), model="m")
    claims = json.loads(raw)["claims"]
    assert claims == [{"text": "a", "fact_refs": ["fact:event:1", "fact:metric:db.calls"]}, {"text": "b"}]
    assert usage == {"promptTokens": 1}
    assert "{fact:event:1#secondsAfterLoadStart} = 2 s" in sent[0][1]["content"]


def test_judge_gives_cited_replies_the_same_slots(tmp_path: Path) -> None:
    from eval.bakeoff_judge import load_facts

    (tmp_path / "S1").mkdir()
    (tmp_path / "S1" / "ai-context.json").write_text(json.dumps({"runs": [{"facts": _LOAD_FACTS}]}), "utf-8")
    slot = "{fact:event:1#secondsAfterLoadStart}"
    assert render_slots(slot, load_facts(tmp_path, "S1", "plain+cite")) == ("2 s", 0)
    assert render_slots(slot, load_facts(tmp_path, "S1", "plain"))[1] == 1
