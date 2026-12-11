"""Claim text as Go handles it: which claims it drops, and how it fills a fact slot."""

from __future__ import annotations

import math
import re
from typing import Any

SLOT_RE = re.compile(r"\{(fact:[^{}#]+)(?:#([A-Za-z0-9_.]+))?\}")

# ---- slot rendering (mirrors ganymede pkg/rules/verify/slots.go) ----


def format_number(n: float) -> str:
    """Keep about three digits. Values under 1 keep two significant digits."""
    a = abs(n)
    if a == 0 or a >= 100:
        decimals = 0
    elif a >= 10:
        decimals = 1
    elif a >= 1:
        decimals = 2
    else:
        decimals = 1 - math.floor(math.log10(a))
    text = f"{n:.{decimals}f}"
    if decimals > 0:
        text = text.rstrip("0").rstrip(".")
    return text


def format_bytes(n: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while abs(n) >= 1024 and i < len(units) - 1:
        n /= 1024
        i += 1
    return f"{format_number(n)} {units[i]}"


def format_quantity(n: float, unit: str | None) -> str:
    if unit == "ms":
        return f"{format_number(n)} ms"
    if unit == "s":
        return f"{format_number(n * 1000)} ms" if n and abs(n) < 1 else f"{format_number(n)} s"
    if unit == "percent":
        return f"{format_number(n)}%"
    if unit == "fraction":
        return f"{format_number(n * 100)}%"
    if unit == "rps":
        return f"{format_number(n)}/s"
    if unit == "ops/s":
        return f"{format_number(n)} ops/s"
    if unit == "cores":
        return f"{format_number(n)} cores"
    if unit == "bytes":
        return format_bytes(n)
    return format_number(n)


def _field_unit(fact: dict[str, Any], field: str) -> str | None:
    if not field:
        return fact.get("unit")
    units = fact.get("fieldUnits") or {}
    return units.get(field) or units.get(field.rsplit(".", 1)[-1])


def _lookup(value: Any, field: str) -> Any:
    node = value
    for part in field.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise KeyError(field)
    return node


def render_slots(text: str, facts: dict[str, dict[str, Any]]) -> tuple[str, int]:
    """Fill each slot with its fact value. Return the text and the bad-slot count.

    A slot that does not resolve becomes [missing value]. Go drops an authored
    claim with a bad slot, so the count matters for production quality.
    """
    bad = 0

    def fill(match: re.Match[str]) -> str:
        nonlocal bad
        fact = facts.get(match.group(1))
        field = match.group(2) or ""
        try:
            if fact is None:
                raise KeyError(match.group(1))
            value = _lookup(fact.get("value"), field) if field else fact.get("value")
        except KeyError:
            bad += 1
            return "[missing value]"
        if isinstance(value, str):
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            bad += 1
            return "[missing value]"
        return format_quantity(float(value), _field_unit(fact, field))

    return SLOT_RE.sub(fill, text), bad


# ---- claims that Go discards (mirrors LiteralNumbers and the ref checks in verifier.go) ----

_NOT_NUMBERS = (
    SLOT_RE,
    re.compile(r"\b[1-5]xx\b"),
    re.compile(r"\bHTTP [1-5]\d\d\b"),
    re.compile(r"\b[A-Za-wyzA-WYZ_][A-Za-z_]*(?:-[A-Za-z_]+)*-?\d+\b"),
)


def is_discarded(claim: dict[str, Any], facts: dict[str, dict[str, Any]]) -> bool:
    """Report whether Go drops this claim for a typed number or an unknown fact.

    Go also checks mechanisms and preconditions. This function does not.
    """
    if claim.get("grounding") == "abstained" or claim.get("aspect") == "insufficient_evidence":
        return False
    text = claim.get("text", "")
    if render_slots(text, facts)[1] or any(ref not in facts for ref in claim.get("factRefs") or []):
        return True
    for pattern in _NOT_NUMBERS:
        text = pattern.sub(" ", text)
    return re.search(r"\d", text) is not None
