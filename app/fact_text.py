"""Fact slots in model text, rendered as the Go server renders them.

Mirrors ganymede pkg/rules/verify/slots.go and Fact.FieldUnit in
pkg/metrics/fact_units.go. The prompt shows these texts next to each slot, so a
difference here tells the model a number that the student does not see.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from app.models import Fact

SLOT_RE = re.compile(r"\{(fact:[^{}#]+)(?:#([A-Za-z0-9_.]+))?\}")


def render_slot(slot: str, facts: Mapping[str, Fact]) -> str | None:
    """Return the text that Go puts in place of the slot, or None when Go rejects it."""
    match = SLOT_RE.fullmatch(slot)
    fact = facts.get(match[1]) if match else None
    if match is None or fact is None:
        return None
    field = match[2] or ""
    value = fact.value
    if field:
        try:
            value = _lookup(value, field)
        except KeyError:
            return None
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return format_quantity(float(value), _field_unit(fact, field))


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


def _field_unit(fact: Fact, field: str) -> str | None:
    if not field:
        return fact.unit
    units = fact.field_units or {}
    if field in units:
        return units[field]
    return units.get(field.rsplit(".", 1)[-1])


def format_quantity(n: float, unit: str | None) -> str:
    match unit:
        case "ms":
            return f"{format_number(n)} ms"
        case "s":
            if n != 0 and abs(n) < 1:
                return f"{format_number(n * 1000)} ms"
            return f"{format_number(n)} s"
        case "percent":
            return f"{format_number(n)}%"
        case "fraction":
            return f"{format_number(n * 100)}%"
        case "rps":
            return f"{format_number(n)}/s"
        case "ops/s":
            return f"{format_number(n)} ops/s"
        case "cores":
            return f"{format_number(n)} cores"
        case "bytes":
            return format_bytes(n)
        case "millicores":
            return f"{format_number(n / 1000)} cores"
        case "MiB":
            return format_bytes(n * (1 << 20))
        case _:
            return format_number(n)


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
