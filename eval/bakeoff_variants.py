"""Prompt and input variants for the model comparison runner.

Each variant changes what the model receives, not how the reply is parsed.
The runner passes a wrapped complete function to the production generator.
The wrapper rewrites the messages and the effort, then calls the real client.
So parsing, retries and the reply schema stay the production ones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from app.json_reply import extract_json_object
from app.llm import complete_json_with_usage
from app.models import AIContext, Fact
from app.postmortem import generator

from eval.claim_text import render_slots

_CONTEXT_HEAD = "Session AIContext (facts, mechanisms, events):\n"
_CATALOG_HEAD = "\n\nRules catalog"
_RULES_HEAD = "Rules:\n"
_KINDS_HEAD = "Fact kinds in the ledger:"
_CACHE_MODEL_HEAD = "Cache read-path model"
# Production allows 60 s, which is too short for a long reasoning pass.
LONG_TIMEOUT_SECONDS = 300.0
_READ_PATH_STRATEGIES = {"cache-aside", "write-through", "write-behind"}


@dataclass(frozen=True)
class Variant:
    """One combination of input changes. The defaults reproduce production."""

    effort: str | None = None
    procedure: bool = False
    digest: bool = False
    design_card: bool = False
    fixed_inputs: bool = False
    cite: bool = False

    def tag(self) -> str:
        parts = []
        if self.effort:
            parts.append(f"eff-{self.effort}")
        if self.procedure:
            parts.append("proc")
        if self.digest:
            parts.append("digest")
        if self.design_card:
            parts.append("card")
        if self.fixed_inputs:
            parts.append("inputs")
        if self.cite:
            parts.append("cite")
        return "+".join(parts)

    def is_production(self) -> bool:
        return not self.tag()


def make_complete_fn(
    variant: Variant,
    context: AIContext,
    templates_dir: Path | None,
    max_tokens: int | None = None,
    send: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Return a complete function that applies the variant, then calls the model.

    max_tokens replaces the production output cap. Reasoning tokens count against
    the cap, so a higher effort can use all of it before the reply is complete.
    send replaces the API call. The returned function takes capture, which gets the
    final messages and settings in place of any model.
    """
    system_text = procedure_system_prompt(context) if variant.procedure else None
    data_text = render_digest(context, trend_path=variant.fixed_inputs) if variant.digest else None
    card_text = None
    if variant.design_card:
        card_text = render_design_card(context, templates_dir, name_slots=variant.cite)
    slots_text = None
    if variant.cite:
        # The derived cache facts describe a read cache. A timeline store is not one.
        fits = _uses_read_path_cache(context)
        facts = {f.ref: f.model_dump(mode="json", by_alias=True) for run in context.runs for f in run.facts}
        slots_text = slot_list({r: f for r, f in facts.items() if fits or not r.startswith("fact:derived:cache.")})

    def complete(
        messages: list[dict[str, str]], capture: Callable[..., Any] | None = None, **kwargs: Any
    ) -> Any:
        rewritten = []
        for message in messages:
            content = message["content"]
            if message["role"] == "system" and system_text is not None:
                content = system_text
            elif message["role"] == "user":
                content = _rewrite_user(content, data_text, card_text)
            if variant.fixed_inputs:
                content = fix_inputs(content, context)
                if message["role"] == "user":
                    content = data_notes(context) + "\n\n" + content
            if slots_text is not None and message["role"] == "user":
                content = content.replace(_LAST_LINE, f"{_SLOT_HELP}\n{slots_text}\n\n{_LAST_LINE}")
            rewritten.append({**message, "content": content})
        if variant.effort:
            kwargs["reasoning_effort"] = variant.effort
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
            kwargs["timeout"] = LONG_TIMEOUT_SECONDS
        if capture or not variant.cite:
            return (capture or send or complete_json_with_usage)(rewritten, **kwargs)
        raw, usage = (send or complete_json_with_usage)(rewritten, **kwargs)
        return bare_refs(raw), usage

    return complete


# --- Citable numbers ----------------------------------------------------------

_LAST_LINE = "Respond with JSON only."
_SLOT_HELP = """Slots you can copy into claim text. The right side is what the reader sees.
- Use the slot even when the design description shows the same number as plain text.
- A slot must name one value. When a fact is a record, such as an event, use one of its fields from this list.
- A number with no slot: make the statement without the number.
- Do not type a stored key that has digits in it. Write "one product", not its key.
- Do not type a window length. Write "in the last minutes of the session"."""

_UNIT_BY_SUFFIX = {"Bytes": "bytes", "Cores": "cores", "Seconds": "s", "Ms": "ms"}
_LEFT_OUT_KINDS = {"metric", "trace", "rule", "wiring"}
_LEFT_OUT_FIELDS = {"samples", "slope", "index"}


def make_citable(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the facts with units from field names, and event times as a number.

    An event fact gets secondsAfterLoadStart, so a claim can say how long after
    the load an alert fired.
    """
    started = next(
        (_time(f) for f in facts if isinstance(f.get("value"), dict) and f["value"].get("kind") == "loadgen_start"),
        None,
    )
    result = []
    for fact in facts:
        fact = dict(fact)
        kind, value = fact["ref"].split(":")[1], fact.get("value")
        if kind == "event" and isinstance(value, dict) and started and _time(fact):
            seconds = round((_time(fact) - started).total_seconds())
            if seconds > 0:
                fact["value"] = {**value, "secondsAfterLoadStart": seconds}
                fact["fieldUnits"] = {**(fact.get("fieldUnits") or {}), "secondsAfterLoadStart": "s"}
        elif kind in {"config", "evidence"}:
            if isinstance(value, dict):
                units = {name: _unit_of(name) for name in _number_fields(value)}
                found = {name: unit for name, unit in units.items() if unit}
                fact["fieldUnits"] = {**found, **(fact.get("fieldUnits") or {})}
            elif not fact.get("unit") and _unit_of(fact["ref"]):
                fact["unit"] = _unit_of(fact["ref"])
        result.append(fact)
    return result


def make_context_citable(context: AIContext) -> None:
    for run in context.runs:
        facts = [f.model_dump(mode="json", by_alias=True, exclude_none=True) for f in run.facts]
        run.facts = [Fact.model_validate(f) for f in make_citable(facts)]


def _time(fact: dict[str, Any]) -> datetime | None:
    stamp = fact.get("timestamp")
    return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")) if stamp else None


def _unit_of(name: str) -> str | None:
    return next((unit for suffix, unit in _UNIT_BY_SUFFIX.items() if name.endswith(suffix)), None)


def _number_fields(value: dict[str, Any], prefix: str = "") -> list[str]:
    """Return the dotted path of every number in a fact value."""
    names = []
    for key, item in value.items():
        if isinstance(item, dict):
            names += _number_fields(item, f"{prefix}{key}.")
        elif isinstance(item, (int, float)) and not isinstance(item, bool) and key not in _LEFT_OUT_FIELDS:
            names.append(prefix + key)
    return names


def slot_list(facts: dict[str, dict[str, Any]]) -> str:
    """List every slot that names a number, with the text it becomes.

    Metrics are left out: their slot is the ref itself.
    """
    lines = []
    for ref, fact in facts.items():
        kind, value = ref.split(":")[1], fact.get("value")
        if kind in _LEFT_OUT_KINDS:
            continue
        if isinstance(value, dict):
            slots = [f"{{{ref}#{name}}}" for name in _number_fields(value)]
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            slots = [f"{{{ref}}}"]
        else:
            continue
        lines += [f"{slot} = {render_slots(slot, facts)[0]}" for slot in slots]
    return "\n".join(lines)


def bare_refs(raw: Any) -> Any:
    """Cut the #field from each entry of a claim's fact_refs.

    The slot list makes a model copy "ref#field" there too. The field belongs only
    in the text. Go looks the entry up as a ref, does not find it, and drops the claim.
    """
    data = extract_json_object(raw, route="postmortem")
    claims = data.get("claims")
    for claim in claims if isinstance(claims, list) else []:
        refs = claim.get("fact_refs") if isinstance(claim, dict) else None
        if isinstance(refs, list):
            claim["fact_refs"] = list(dict.fromkeys(str(ref).split("#")[0].strip("{}") for ref in refs))
    return json.dumps(data)


# Wording in our own inputs that points a reader at the wrong cause. The new text
# lists every way a key can be absent and does not say which one applies.
_MISLEADING_TEXT = (
    (
        "working set exceeds effective cache capacity or TTL is too short",
        "reads miss because the key is absent: not loaded yet, expired, evicted, or deleted by a write",
    ),
    (
        "hit rate falls as keys are evicted or expire",
        "each reason leaves its own trace: a recent cache start, expirations, evictions, or a delete rate",
    ),
    (
        "Add cache memory or capacity, tune TTL/eviction, or scale the cache tier.",
        "Find what removes the keys first, then change that: capacity, TTL, or the write path.",
    ),
)
# Only a write-behind design has a flusher. Other designs get the text without it.
_FLUSHER_TEXT = (
    (
        "write traffic, write-behind flusher GET/DEL mixed into get/del series, "
        "SCAN/flusher traffic, or allowlist gaps",
        "write traffic or allowlist gaps",
    ),
    (
        "(writes, flusher GET/DEL mixed into get/del, or commands outside the allowlist)",
        "(writes, or commands outside the allowlist)",
    ),
    ("writes and flusher GET/DEL can appear here", "writes can appear here"),
    (
        " fact:derived:cache.flusherOpsPerSec is SCAN rate for write-behind flushers; never fold it into ops per app request.",
        "",
    ),
)


_WINDOW_STEP = "6. Check the window of each number. A counter can cover a different period than an alert.\n"
_WINDOW_STEP_FIXED = (
    "6. Check the window of each number. A counter can cover a different period than an alert. "
    "What explains an alert at the start of the load does not explain a value for the whole session.\n"
)


def data_notes(context: AIContext) -> str:
    """Explain fields whose names say something different from what they hold."""
    notes = [
        "fact:metric:session.error_rate and fact:metric:session.peak_p99_ms hold the final sample, "
        "not the whole run. Signals with 9m in the name cover the last 9 minutes.",
        "The first sample of each trajectory is from before the load started.",
    ]
    caches = [inst for run in context.runs for inst in run.design_config.roles.get("cache", [])]
    if any(inst.engine == "redis" for inst in caches):
        notes.append(
            "fact:metric:cache.memoryLimit is the Redis maxmemory setting. The pod memory limit is higher."
        )
    if caches and not _uses_read_path_cache(context):
        notes.append(
            "This Redis is the timeline store, not a read cache. The read-path model does not apply to it."
        )
    return "Notes on the data:\n" + "\n".join(f"- {note}" for note in notes)


def fix_inputs(content: str, context: AIContext) -> str:
    """Correct misleading library text. Name the flusher only for write-behind designs."""
    for old, new in (*_MISLEADING_TEXT, (_WINDOW_STEP, _WINDOW_STEP_FIXED)):
        content = content.replace(old, new)
    if not _uses_strategy(context, {"write-behind"}):
        for old, new in _FLUSHER_TEXT:
            content = content.replace(old, new)
    return content


def _rewrite_user(content: str, data_text: str | None, card_text: str | None) -> str:
    if data_text is not None:
        start = content.index(_CONTEXT_HEAD) + len(_CONTEXT_HEAD)
        end = content.index(_CATALOG_HEAD)
        content = (
            content[: start - len(_CONTEXT_HEAD)]
            + "Session data (digest of the AIContext; every value names its fact ref):\n"
            + data_text
            + content[end:]
        )
    if card_text is not None:
        content = "How this design works (from the template):\n" + card_text + "\n\n" + content
    return content


# --- E3: procedure prompt -------------------------------------------------

_PROCEDURE = """How to work. Do these steps in your reasoning before you write any claim:
1. If a design description is given, state what each request and each background job does to each store.
2. Check every component for pressure: CPU use against CPU limit, memory use against memory limit, restarts and OOM kills, queue depth and produce rate against consume rate, error counts. List each one that is at or near its limit.
3. Put the events in time order, with the load start first. Note what happened just before each event.
4. Find the cause that explains the most symptoms and their times. A rule that fired is a symptom, not a cause.
5. Check each library mechanism against the facts. Use it only when its causal chain matches what the facts show.
6. Check the window of each number. A counter can cover a different period than an alert.
7. Then write the claims. Lead with the root cause (aspect why), then the chain of effects, then what this session does not prove.

Rules:
1. Use a library mechanism (grounding authored, mechanism_id) only when its trigger rule fired, its precondition matches the design, and its causal chain matches the facts. Otherwise use grounding inferred with proposed_mechanism.
2. Do not invent fact_refs; only cite refs present in the context.
3. When evidence is too weak, emit aspect insufficient_evidence or grounding abstained rather than guessing.
4. insufficient_evidence in the top-level array names signals or facts that would settle ambiguity.
5. Do not cite rules that did not fire in this session.

"""


def procedure_system_prompt(context: AIContext) -> str:
    """Production prompt with a working procedure in place of the rules.

    The cache read-path block stays only for designs that use a read-path cache.
    """
    base = generator._SYSTEM_PROMPT
    start = base.index(_RULES_HEAD)
    end = base.index(_KINDS_HEAD)
    prompt = base[:start] + _PROCEDURE + base[end:]
    if not _uses_read_path_cache(context):
        prompt = prompt[: prompt.index(_CACHE_MODEL_HEAD)].rstrip() + "\n"
    return prompt


def _uses_read_path_cache(context: AIContext) -> bool:
    return _uses_strategy(context, _READ_PATH_STRATEGIES)


def _uses_strategy(context: AIContext, strategies: set[str]) -> bool:
    for run in context.runs:
        for instance in run.design_config.roles.get("cache", []):
            if instance.settings.get("cacheStrategy") in strategies:
                return True
    return False


# --- E2: digest ------------------------------------------------------------


def _num(value: float) -> str:
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def format_value(value: Any, unit: str | None) -> str:
    """Round a number and put it in a unit a reader expects."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return json.dumps(value, separators=(",", ":")) if not isinstance(value, str) else value
    if unit == "s":
        return f"{_num(value * 1000)} ms"
    if unit == "bytes":
        return f"{_num(value / 1024**2)} MB"  # binary, as Go renders it
    if unit == "ratio":
        return f"{_num(value * 100)}%"
    if unit == "percent":
        return f"{_num(value)}%"
    return f"{_num(value)} {unit}".rstrip() if unit else _num(value)


def _short_time(stamp: Any) -> str:
    if not stamp:
        return "?"
    text = str(stamp)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%H:%M:%S")
    except ValueError:
        return text


def render_digest(context: AIContext, trend_path: bool = False) -> str:
    """Render the context as a compact text digest. Every value keeps its ref.

    trend_path shows a trajectory as start, turn and end without a direction. The
    first sample is from before the load, so "up" can hide a rate that fell.
    """
    lines: list[str] = []
    for run in context.runs:
        lines += _design_lines(run)
        facts = run.facts
        by_kind: dict[str, list[Fact]] = {}
        for fact in facts:
            by_kind.setdefault(fact.ref.split(":")[1], []).append(fact)
        lines += _event_lines(by_kind.get("event", []), run.events)
        lines += _rule_lines(by_kind.get("rule", []))
        lines += _pressure_lines(by_kind.get("metric", []))
        lines += _metric_lines(by_kind.get("metric", []))
        lines += _trajectory_lines(by_kind.get("trajectory", []), trend_path)
        lines += _simple_lines("VIOLATIONS", by_kind.get("violation", []))
        derived = by_kind.get("derived", [])
        if trend_path and not _uses_read_path_cache(context):
            derived = [f for f in derived if not f.ref.startswith("fact:derived:cache.")]
        lines += _simple_lines("DERIVED", derived)
        lines += _simple_lines("CONFIG", by_kind.get("config", []))
        lines += _simple_lines("WIRING", by_kind.get("wiring", []))
        lines += _trace_lines(by_kind.get("trace", []))
        lines += _mechanism_lines(run.mechanisms or [])
        known = {"event", "rule", "metric", "trajectory", "violation", "derived", "config", "wiring", "trace"}
        other = [f for kind, group in by_kind.items() if kind not in known for f in group]
        lines += _simple_lines("OTHER FACTS", other)
    return "\n".join(lines)


def _design_lines(run: Any) -> list[str]:
    lines = [f"DESIGN: template {run.design_config.template}"]
    for role, instances in run.design_config.roles.items():
        for inst in instances:
            engine = f" {inst.engine}" if inst.engine else ""
            settings = ", ".join(f"{k}={v}" for k, v in inst.settings.items())
            lines.append(f"  {role} {inst.id}{engine}: {settings}")
    return lines


def _event_lines(events: list[Fact], narratives: list[dict[str, Any]]) -> list[str]:
    """List events in time order. Repeats of one rule collapse into one line."""
    if not events:
        return []
    # The context keeps one narrative per rule, from its latest event.
    by_rule = {
        str(e.get("ruleId", "")): (str(e.get("narrative") or ""), e.get("timestamp")) for e in narratives
    }
    groups: dict[str, list[Fact]] = {}
    order: list[str] = []
    for fact in sorted(events, key=lambda f: str(f.timestamp or "")):
        value = fact.value if isinstance(fact.value, dict) else {}
        name = str(value.get("ruleId") or value.get("kind") or "")
        if name not in groups:
            order.append(name)
        groups.setdefault(name, []).append(fact)
    lines = ["EVENTS in time order (repeats of one rule on one line):"]
    for name in order:
        group = groups[name]
        first = group[0]
        value = first.value if isinstance(first.value, dict) else {}
        narrative, told_at = by_rule.get(name, ("", None))
        if len(narrative) > 400:
            narrative = narrative[:397] + "..."
        when = _short_time(first.timestamp)
        if len(group) > 1:
            times = ", ".join(_short_time(f.timestamp) for f in group[1:])
            when += f" (+{len(group) - 1} more: {times})"
        refs = ", ".join(f.ref for f in group)
        told = f" (at {_short_time(told_at)})" if len(group) > 1 else ""
        tail = f"{told}: {narrative}" if narrative else ""
        lines.append(f"  {when} [{refs}] {name} \"{value.get('title', '')}\"{tail}")
    return lines


def _rule_lines(rules: list[Fact]) -> list[str]:
    fired = [f.ref for f in rules if isinstance(f.value, dict) and f.value.get("fired")]
    return [f"RULES FIRED: {', '.join(fired)}"] if fired else []


def _metric_name(fact: Fact) -> str:
    return fact.ref.removeprefix("fact:metric:")


def _pressure_lines(metrics: list[Fact]) -> list[str]:
    by_name = {_metric_name(f): f for f in metrics}
    lines = []
    for name, fact in by_name.items():
        for use, limit in (("cpuUsage", "cpuLimit"), ("memoryUsage", "memoryLimit")):
            if f".{use}." not in name:
                continue
            limit_fact = by_name.get(name.replace(use, limit))
            if limit_fact is None or not isinstance(limit_fact.value, (int, float)) or not limit_fact.value:
                continue
            if not isinstance(fact.value, (int, float)):
                continue
            share = 100 * fact.value / limit_fact.value
            unit = getattr(fact, "unit", None)
            lines.append(
                f"  {name.split('.')[0]} {use}: {format_value(fact.value, unit)} of "
                f"{format_value(limit_fact.value, unit)} = {share:.0f}% "
                f"[fact:metric:{name}, fact:metric:{_metric_name(limit_fact)}]"
            )
    return ["RESOURCE USE AGAINST LIMITS:"] + sorted(lines) if lines else []


def _metric_lines(metrics: list[Fact]) -> list[str]:
    groups: dict[str, list[str]] = {}
    for fact in metrics:
        name = _metric_name(fact)
        component, _, signal = name.partition(".")
        groups.setdefault(component, []).append(
            f"{signal}={format_value(fact.value, getattr(fact, 'unit', None))}"
        )
    lines = ["METRICS (ref = fact:metric:<component>.<signal>):"]
    for component, items in groups.items():
        lines.append(f"  {component}: " + "; ".join(items))
    return lines


def _trajectory_lines(trajectories: list[Fact], trend_path: bool = False) -> list[str]:
    lines = []
    for fact in trajectories:
        value = fact.value if isinstance(fact.value, dict) else {}
        units = getattr(fact, "fieldUnits", None) or {}
        unit = units.get("last") if isinstance(units, dict) else None
        text = (
            f"  [{fact.ref}] {value.get('direction', '?')}: first {format_value(value.get('first'), unit)}, "
            f"last {format_value(value.get('last'), unit)}"
        )
        inflection = value.get("inflection")
        if trend_path:
            turn = ""
            if isinstance(inflection, dict):
                turn = (
                    f" -> {format_value(inflection.get('value'), unit)} "
                    f"at {_short_time(inflection.get('timestamp'))}"
                )
            lines.append(
                f"  [{fact.ref}] {format_value(value.get('first'), unit)} at the first sample{turn}"
                f" -> {format_value(value.get('last'), unit)} at the end"
            )
            continue
        if isinstance(inflection, dict):
            text += (
                f", turn at {_short_time(inflection.get('timestamp'))} "
                f"({format_value(inflection.get('value'), unit)})"
            )
        lines.append(text)
    return ["TRAJECTORIES:"] + lines if lines else []


def _simple_lines(title: str, facts: list[Fact]) -> list[str]:
    if not facts:
        return []
    lines = [f"{title}:"]
    for fact in facts:
        value = fact.value
        if isinstance(value, dict):
            value = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in value.items()}
        lines.append(f"  [{fact.ref}] {format_value(value, getattr(fact, 'unit', None))}")
    return lines


def _trace_lines(traces: list[Fact]) -> list[str]:
    if not traces:
        return []
    lines = ["SAMPLED TRACES:"]
    for fact in traces:
        value = fact.value if isinstance(fact.value, dict) else {}
        spans = ", ".join(
            f"{s.get('component')}.{s.get('op')} {s.get('durationMs')} ms"
            + (f" ({','.join(f'{k}={v}' for k, v in s['attrs'].items())})" if s.get("attrs") else "")
            for s in value.get("spans", [])
        )
        lines.append(f"  [{fact.ref}] {value.get('op')} {value.get('durationMs')} ms: {spans}")
    return lines


def _mechanism_lines(mechanisms: list[Any]) -> list[str]:
    if not mechanisms:
        return []
    lines = ["LIBRARY MECHANISMS (candidates, check each against the facts):"]
    for mech in mechanisms:
        pre = mech.precondition
        condition = f"{pre.role}.{pre.key} in {pre.any_of}" if pre.key else "none"
        lines.append(
            f"  {mech.id}: triggers {', '.join(mech.trigger_rules)}; precondition {condition}; "
            f"chain: {' -> '.join(mech.causal_chain)}"
        )
    return lines


# --- E4: design card --------------------------------------------------------


def render_design_card(context: AIContext, templates_dir: Path | None, name_slots: bool = False) -> str:
    """Describe each request path from the template's storytelling journeys.

    name_slots shows the fact slot of each traffic share, so a claim can cite it.
    """
    if templates_dir is None:
        raise ValueError("--templates-dir is required for the design card")
    run = context.runs[0]
    template = run.design_config.template
    data = yaml.safe_load((templates_dir / f"{template}.yaml").read_text(encoding="utf-8"))
    roles = set(run.design_config.roles)
    settings: dict[str, Any] = {}
    for instances in run.design_config.roles.values():
        for inst in instances:
            settings.update(inst.settings)
    shares = {}
    for fact in run.facts if name_slots else []:
        if fact.ref.startswith("fact:config:loadgen.mix.") and isinstance(fact.value, dict):
            shares[fact.value.get("method"), fact.value.get("pathTemplate")] = f"{{{fact.ref}#weight}}"
    lines = [str(data.get("description", "")).strip()]
    for journey in (data.get("storytelling") or {}).get("journeys", []):
        share = f"{journey.get('trafficPercent', '?')}%"
        slot = shares.get((journey.get("method"), journey.get("path")))
        share = f"{slot} = {share}" if slot else share
        lines.append(
            f"{journey.get('method', '')} {journey.get('path', '')} "
            f"({share} of traffic): {journey.get('label', '')}"
        )
        for step in journey.get("steps", []):
            if not _step_applies(step, roles, settings):
                continue
            condition = f" ({step['condition']})" if step.get("condition") else ""
            lines.append(f"  - {step.get('component')}: {step.get('action')}{condition}")
    return "\n".join(line for line in lines if line)


def _step_applies(step: dict[str, Any], roles: set[str], settings: dict[str, Any]) -> bool:
    if any(req not in roles for req in step.get("requires", [])):
        return False
    only = step.get("onlyWhen")
    if only and not _condition_holds(only, roles, settings):
        return False
    exclude = step.get("excludeWhen")
    return not (exclude and _condition_holds(exclude, roles, settings))


def _condition_holds(condition: dict[str, Any], roles: set[str], settings: dict[str, Any]) -> bool:
    flags = {
        "hasCache": "cache" in roles,
        "hasMQ": "mq" in roles,
        "hasWorker": "worker" in roles,
        "hasLB": "lb" in roles,
    }
    for key, expected in condition.items():
        if key == "topology":
            for term in str(expected).split("+"):
                negate = term.startswith("!")
                flag = flags.get(term.lstrip("!"))
                if flag is None or flag == negate:
                    return False
        elif key == "strategy":
            if settings.get("cacheStrategy") != expected:
                return False
        elif settings.get(key) != expected:
            return False
    return True
