"""The post-mortem prompt, its slot list, design card and ref cleanup (no LLM calls)."""

from __future__ import annotations

from typing import Any

import pytest

from app.claims import parse_claims
from app.fact_text import render_slot
from app.models import AIContext, Fact
from app.postmortem.generator import PROMPT_VERSION, build_messages

_CATALOG = {"catalogVersion": "4", "rules": []}

_FACTS: list[dict[str, Any]] = [
    {
        "ref": "fact:event:1",
        "kind": "event",
        "value": {"ruleId": "cache_hit_low", "secondsAfterLoadStart": 2},
        "fieldUnits": {"secondsAfterLoadStart": "s"},
    },
    {"ref": "fact:config:cache-1.cacheTtlSeconds", "kind": "config", "value": 60, "unit": "s"},
    {
        "ref": "fact:config:loadgen.mix.checkout",
        "kind": "config",
        "value": {"method": "POST", "pathTemplate": "/checkout", "weight": 30},
        "fieldUnits": {"weight": "percent"},
    },
    {
        "ref": "fact:evidence:db",
        "kind": "evidence",
        "value": {"full": {"calls": 3803, "meanMs": 3.0, "odd-key": 1}, "note": "x", "samples": 9},
        "fieldUnits": {"meanMs": "ms"},
    },
    {"ref": "fact:metric:db.calls", "kind": "metric", "value": 5},
    {"ref": "fact:derived:cache.opsPerAppRequest", "kind": "derived", "value": {"opsPerCompletedAppRequest": 2}},
    {"ref": "fact:derived:cache.start", "kind": "derived", "value": {"durationMs": 40}, "fieldUnits": {"durationMs": "ms"}},
]

_JOURNEYS = [
    {
        "id": "checkout",
        "method": "POST",
        "path": "/checkout",
        "label": "Checkout",
        "shareRef": "fact:config:loadgen.mix.checkout",
        "steps": [
            {"component": "db", "action": "lower the stock.", "detail": "One transaction.", "condition": "no queue"},
            {"component": "cache", "action": "DEL the product list"},
        ],
    },
    {"id": "job", "label": "Background job"},
]


def _context(strategy: str = "cache-aside", journeys: list[dict[str, Any]] | None = None) -> AIContext:
    run: dict[str, Any] = {
        "role": "primary",
        "designConfig": {
            "Template": "shop",
            "Roles": {"cache": [{"ID": "cache-1", "Type": "cache", "Settings": {"cacheStrategy": strategy}}]},
        },
        "facts": _FACTS,
    }
    if journeys is not None:
        run["journeys"] = journeys
    return AIContext.model_validate(
        {"schemaVersion": 8, "catalogVersion": "4", "sessionId": "s-1", "runs": [run]}
    )


def _prompt(context: AIContext) -> tuple[str, str]:
    system, user = build_messages(context, _CATALOG)
    return system["content"], user["content"]


def test_prompt_version() -> None:
    assert PROMPT_VERSION == "postmortem-v7"


def test_system_prompt_has_the_working_procedure() -> None:
    system, _ = _prompt(_context())
    assert "How to work. Do these steps in your reasoning" in system
    assert "What explains an alert at the start of the load" in system
    assert "Use a library mechanism (grounding authored, mechanism_id) only when" in system
    assert "Prefer library mechanisms" not in system
    assert "A statement may carry plan" in system


@pytest.mark.parametrize(
    ("strategy", "read_path", "flusher"),
    [
        ("cache-aside", True, False),
        ("write-through", True, False),
        ("write-behind", True, True),
        ("timeline-store", False, False),
    ],
)
def test_prompt_text_follows_the_cache_strategy(strategy: str, read_path: bool, flusher: bool) -> None:
    system, _ = _prompt(_context(strategy))
    assert ("Cache read-path model" in system) is read_path
    assert ("flusher" in system) is flusher
    if read_path and not flusher:
        assert "name only leftovers the facts support: write traffic or allowlist gaps." in system
        assert "(writes, or commands outside the allowlist)" in system


def test_user_message_lists_each_slot_with_its_text() -> None:
    _, user = _prompt(_context())
    listed = user.split("Do not type a window length.")[1].split("\n\n")[0].splitlines()[1:]
    assert listed == [
        "{fact:event:1#secondsAfterLoadStart} = 2 s",
        "{fact:config:cache-1.cacheTtlSeconds} = 60 s",
        "{fact:config:loadgen.mix.checkout#weight} = 30%",
        "{fact:evidence:db#full.calls} = 3803",
        "{fact:evidence:db#full.meanMs} = 3 ms",
        "{fact:derived:cache.opsPerAppRequest#opsPerCompletedAppRequest} = 2",
        "{fact:derived:cache.start#durationMs} = 40 ms",
    ]
    assert user.index("Rules catalog") < user.index("Slots you can copy")
    assert user.endswith("\n\nRespond with JSON only.")


def test_timeline_store_slot_list_leaves_out_the_read_model_facts() -> None:
    _, user = _prompt(_context("timeline-store"))
    assert "{fact:derived:cache.opsPerAppRequest#" not in user
    assert "{fact:derived:cache.start#durationMs} = 40 ms" in user


def test_design_card_comes_first_and_shows_the_share_as_a_slot() -> None:
    _, user = _prompt(_context(journeys=_JOURNEYS))
    assert user.startswith(
        "How this design works (from the template):\n"
        "POST /checkout ({fact:config:loadgen.mix.checkout#weight} = 30% of traffic): Checkout\n"
        "  - db: lower the stock. One transaction. (no queue)\n"
        "  - cache: DEL the product list\n"
        "Background job\n\n"
        "Session AIContext"
    )


@pytest.mark.parametrize("journeys", [None, []])
def test_no_design_card_without_journeys(journeys: list[dict[str, Any]] | None) -> None:
    _, user = _prompt(_context(journeys=journeys))
    assert "How this design works" not in user
    assert user.startswith("Session AIContext")


def test_fact_refs_lose_the_field_and_braces() -> None:
    base = {"scope": "component", "aspect": "what", "text": "a", "grounding": "inferred"}
    refs = ["fact:event:1#secondsAfterLoadStart", "{fact:event:1}", "fact:metric:db.calls"]
    claims, dropped = parse_claims([{**base, "fact_refs": refs}, {**base, "factRefs": refs}])
    assert dropped == 0
    assert [claim.fact_refs for claim in claims] == [["fact:event:1", "fact:metric:db.calls"]] * 2


@pytest.mark.parametrize(
    ("value", "unit", "want"),
    [
        (12, "ms", "12 ms"),
        (0.0042, "s", "4.2 ms"),
        (60, "s", "60 s"),
        (43.96, "percent", "44%"),
        (0.28, "fraction", "28%"),
        (16.04, "rps", "16/s"),
        (250, "ops/s", "250 ops/s"),
        (0.132, "cores", "0.13 cores"),
        (125, "millicores", "0.12 cores"),
        (241_591_910, "bytes", "230 MB"),
        (256, "MiB", "256 MB"),
        (1234.6, "count", "1235"),
        (5, None, "5"),
    ],
)
def test_fact_text_renders_each_unit(value: float, unit: str | None, want: str) -> None:
    fact = Fact(ref="fact:a", kind="config", value=value, unit=unit)
    assert render_slot("{fact:a}", {fact.ref: fact}) == want


def test_fact_text_rejects_what_go_rejects() -> None:
    fact = Fact(ref="fact:a", kind="config", value={"n": 1, "on": True})
    facts = {fact.ref: fact}
    for slot in ("{fact:b}", "{fact:a}", "{fact:a#missing}", "{fact:a#on}", "{fact:a#odd-key}"):
        assert render_slot(slot, facts) is None
