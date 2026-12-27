"""The post-mortem prompt. Its text depends on the design under test."""

from __future__ import annotations

import json
from typing import Any

from app.claims import CLAIM_SHAPE
from app.fact_text import render_slot
from app.models import AIContext, Fact, Journey, Run

_READ_PATH_STRATEGIES = {"cache-aside", "write-through", "write-behind"}
# These facts compare the commands with a read cache. A timeline store is not one.
_READ_MODEL_FACTS = {
    "fact:derived:cache.opsPerAppRequest",
    "fact:derived:cache.expectedOpsPerAppRequest",
    "fact:derived:cache.readPathResidualOpsPerSec",
}
# The slot of a metric is its ref, so the list does not repeat it. A trace has
# too many numbers. Rule and wiring facts hold no measured number.
_UNLISTED_KINDS = {"metric", "trace", "rule", "wiring"}
_UNLISTED_FIELDS = {"samples", "slope", "index"}


def system_prompt(context: AIContext) -> str:
    """Return the system prompt. Only a design with a read cache gets the read-path model."""
    strategies = _cache_strategies(context)
    # Only a write-behind design has a flusher.
    flusher = "write-behind" in strategies
    prompt = f"{_INTRO}\n{CLAIM_SHAPE}\n\n{_FREE_TEXT_RULE}\n\n{_PROCEDURE}\n{_fact_kinds(flusher)}"
    if strategies & _READ_PATH_STRATEGIES:
        prompt += "\n" + _read_path_model(flusher)
    return prompt


def user_message(context: AIContext, rules_catalog: dict[str, Any]) -> str:
    """Return the session data. The slot list is last, next to where the reply starts."""
    context_json = context.model_dump_json(by_alias=True, exclude_none=True)
    rules_json = json.dumps(rules_catalog, separators=(",", ":"))
    # The claim verifier reads the facts of one session, so Go sends one run.
    run = context.runs[0] if context.runs else None
    parts = [
        f"Session AIContext (facts, mechanisms, events):\n{context_json}",
        f"Rules catalog (cite only rules that appear in this session's facts/events):\n{rules_json}",
    ]
    if run and run.journeys:
        parts.insert(0, f"How this design works (from the template):\n{design_card(run)}")
    slots = slot_list(run, read_model=bool(_cache_strategies(context) & _READ_PATH_STRATEGIES)) if run else ""
    if slots:
        parts.append(f"{_SLOT_HELP}\n{slots}")
    parts.append("Respond with JSON only.")
    return "\n\n".join(parts)


def design_card(run: Run) -> str:
    """Describe what each request does, one line for each step."""
    facts = _facts_by_ref(run)
    lines = []
    for journey in run.journeys or []:
        lines.append(_journey_line(journey, facts))
        for step in journey.steps or []:
            action = step.action
            if step.detail:
                action = f"{action.rstrip('.')}. {step.detail}"
            condition = f" ({step.condition})" if step.condition else ""
            lines.append(f"  - {step.component}: {action}{condition}")
    return "\n".join(lines)


def _journey_line(journey: Journey, facts: dict[str, Fact]) -> str:
    request = f"{journey.method} {journey.path}".strip()
    slot = f"{{{journey.share_ref}#weight}}"
    share = render_slot(slot, facts)
    if share is not None:
        request += f" ({slot} = {share} of traffic)"
    return ": ".join(part for part in (request, journey.label) if part)


def slot_list(run: Run, *, read_model: bool) -> str:
    """List each slot that names a number, with the text that the reader sees.

    read_model is false when the design has no read cache. A slot that Go
    cannot resolve is not listed.
    """
    facts = _facts_by_ref(run)
    lines = []
    for ref, fact in facts.items():
        if fact.kind in _UNLISTED_KINDS or (ref in _READ_MODEL_FACTS and not read_model):
            continue
        if isinstance(fact.value, dict):
            slots = [f"{{{ref}#{name}}}" for name in _number_fields(fact.value)]
        elif _is_number(fact.value):
            slots = [f"{{{ref}}}"]
        else:
            continue
        for slot in slots:
            text = render_slot(slot, facts)
            if text is not None:
                lines.append(f"{slot} = {text}")
    return "\n".join(lines)


def _facts_by_ref(run: Run) -> dict[str, Fact]:
    # Go keeps the first fact of a ref.
    facts: dict[str, Fact] = {}
    for fact in run.facts:
        facts.setdefault(fact.ref, fact)
    return facts


def _number_fields(value: dict[str, Any], prefix: str = "") -> list[str]:
    """Return the dotted path of each number in a fact value."""
    names = []
    for key, item in value.items():
        if isinstance(item, dict):
            names += _number_fields(item, f"{prefix}{key}.")
        elif _is_number(item) and key not in _UNLISTED_FIELDS:
            names.append(prefix + key)
    return names


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _cache_strategies(context: AIContext) -> set[str]:
    return {
        str(cache.settings.get("cacheStrategy"))
        for run in context.runs
        for cache in run.design_config.roles.get("cache", [])
    }


_INTRO = """You are runcloud9-ai, a post-mortem analyst for distributed systems lab sessions.

You receive a session AIContext: design config, fact ledger, signal descriptors, violations, optional library mechanisms, and timeline events.

Output JSON with this shape:
{
  "claims": [ ... ],
  "summary": "short session through-line for the student",
  "insufficient_evidence": [ "optional notes on what evidence would settle open questions" ]
}
"""

_FREE_TEXT_RULE = (
    'The slot rules apply to "summary" and "insufficient_evidence" too. Put a fact slot wherever a '
    "number goes there. The server drops a summary sentence or an evidence note that has a typed "
    "number or an unknown slot."
)

_PROCEDURE = """How to work. Do these steps in your reasoning before you write any claim:
1. If a design description is given, state what each request and each background job does to each store.
2. Check every component for pressure: CPU use against CPU limit, memory use against memory limit, restarts and OOM kills, queue depth and produce rate against consume rate, error counts. List each one that is at or near its limit.
3. Put the events in time order, with the load start first. Note what happened just before each event.
4. Find the cause that explains the most symptoms and their times. A rule that fired is a symptom, not a cause.
5. Check each library mechanism against the facts. Use it only when its causal chain matches what the facts show.
6. Check the window of each number. A counter can cover a different period than an alert. What explains an alert at the start of the load does not explain a value for the whole session.
7. Then write the claims. Lead with the root cause (aspect why), then the chain of effects, then what this session does not prove.

Rules:
1. Use a library mechanism (grounding authored, mechanism_id) only when its trigger rule fired, its precondition matches the design, and its causal chain matches the facts. Otherwise use grounding inferred with proposed_mechanism.
2. Do not invent fact_refs; only cite refs present in the context.
3. When evidence is too weak, emit aspect insufficient_evidence or grounding abstained rather than guessing.
4. insufficient_evidence in the top-level array names signals or facts that would settle ambiguity.
5. Do not cite rules that did not fire in this session.
"""


def _fact_kinds(flusher: bool) -> str:
    scan = ""
    leftovers = "writes, or commands outside the allowlist"
    if flusher:
        scan = " fact:derived:cache.flusherOpsPerSec is SCAN rate for write-behind flushers; never fold it into ops per app request."
        leftovers = "writes, flusher GET/DEL mixed into get/del, or commands outside the allowlist"
    return f"""Fact kinds in the ledger:
- derived: computed from live metrics. Treat fact:derived:cache.expectedOpsPerAppRequest as a read-path model only (payload source is model, covers read_path). fact:derived:cache.opsPerAppRequest is observed request-path Redis ops/s divided by completed app http_requests_total rate (not the loadgen target).{scan} fact:derived:cache.readPathResidualOpsPerSec is what remains after the read-path model ({leftovers}). fact:derived:db.readShare.<host> is each replica's share of rate(db_read_total[10s]); fact:derived:db.replicaReadImbalance is max share minus 1/n over that same window, not lifetime counter totals.
- wiring: credential-free deploy env for how a node reaches DB, cache, or replicas (fact:wiring:<source>-><target>.<field>). Use with fact:config:loadgen.mix.<endpoint> to explain write traffic that does not fit the read-path cache model.
- trace: bounded sampled request journeys (fact:trace:<requestId>) with span timings; cite when explaining a concrete slow or miss-heavy request path. A statement may carry plan, a one-line summary of the Postgres plan such as "Seq Scan on posts, 50000 rows est., cost 1200.0". It is the planner's estimate, not a measurement: never report its rows or cost as observed rows or time. Only some requests carry plan, so a missing plan says nothing about how a query ran.
"""


def _read_path_model(flusher: bool) -> str:
    leftovers = "write traffic or allowlist gaps"
    if flusher:
        leftovers = (
            "write traffic, write-behind flusher GET/DEL mixed into get/del series, "
            "SCAN/flusher traffic, or allowlist gaps"
        )
    return f"""Cache read-path model (do not invent command counts):
- Cache-aside miss: two read commands plus one SET. Cache-aside hit: one read command.
- Layered proxy (write-through or write-behind) miss: one GET plus one SET. Proxy hit: one GET.
- Never describe a cache-aside miss as one GET plus one SET.
- When observed and expected derived cache ops diverge, name only leftovers the facts support: {leftovers}. Do not invent causes or Redis counts.
"""


_SLOT_HELP = """Slots you can copy into claim text. The right side is what the reader sees.
- Use the slot even when the design description shows the same number as plain text.
- A slot must name one value. When a fact is a record, such as an event, use one of its fields from this list.
- A number with no slot: make the statement without the number.
- Do not type a stored key that has digits in it. Write "one product", not its key.
- Do not type a window length. Write "in the last minutes of the session"."""
