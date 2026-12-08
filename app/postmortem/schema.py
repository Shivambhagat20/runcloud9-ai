"""JSON schema that constrains the post-mortem reply.

Written by hand, not built from the Pydantic models. Structured outputs need
additionalProperties false on every object, and allow at most 24 optional
fields and 16 union types. Keep it in step with app.claims.CLAIM_SHAPE.
"""

from __future__ import annotations

from typing import Any, Final


def _object(properties: dict[str, Any], optional: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": [name for name in properties if name not in optional],
        "additionalProperties": False,
    }


def _strings() -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}}


def _enum(*values: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


_STRING: Final[dict[str, Any]] = {"type": "string"}

_PROPOSED_MECHANISM = _object(
    {
        "trigger": _STRING,
        "precondition": _object({"role": _STRING, "key": _STRING, "anyOf": _strings()}),
        "causal_chain": _strings(),
    }
)

_CLAIM = _object(
    {
        "scope": _enum("component", "pair", "topology"),
        "components": _strings(),
        "aspect": _enum("what", "why", "how", "insufficient_evidence"),
        "text": _STRING,
        "fact_refs": _strings(),
        "grounding": _enum("authored", "inferred", "abstained"),
        "mechanism_id": _STRING,
        "proposed_mechanism": _PROPOSED_MECHANISM,
        "confidence": _enum("high", "medium", "low"),
        "observed_gap_seconds": {"type": "number"},
    },
    optional=("mechanism_id", "proposed_mechanism", "confidence", "observed_gap_seconds"),
)

POSTMORTEM_RESPONSE_FORMAT: Final[dict[str, Any]] = {
    "type": "json_schema",
    "json_schema": {
        "name": "postmortem",
        "schema": _object(
            {
                "claims": {"type": "array", "items": _CLAIM},
                "summary": _STRING,
                "insufficient_evidence": _strings(),
            }
        ),
    },
}
