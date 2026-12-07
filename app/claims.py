"""Shared claim prompt fragment and tolerant claim parsing."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from app.models import Claim

logger = logging.getLogger(__name__)

SLOT_RULE = """Numbers in claim text:
- Never type a number. Put a fact slot where the number goes. The server fills in the value and its unit.
- Slot form: {<fact ref>}, for example "p99 reached {fact:metric:session.peak_p99_ms}."
- When the fact value is an object, name the field after #: {fact:trajectory:app_p99_ms#first}.
- Do not write a unit after a slot.
- The only digits you may type are in percentile names (p50, p95, p99), component names (db1), status classes (5xx), and "HTTP 503".
- A claim that breaks these rules is discarded."""

MECHANISM_RULE = """Mechanisms:
- grounding "authored": mechanism_id names a library mechanism whose trigger rule fired in this session.
- grounding "inferred": proposed_mechanism is required, with all of:
  - trigger: the id of a rule that fired (a fact:rule:<id> fact exists)
  - precondition: {"role": <designConfig role>, "key": <setting name>, "anyOf": [<values as strings>]} that is true for this design
  - causal_chain: array of short steps
  The claim's fact refs must include the fact:config:<instance>.<setting> fact that the precondition names.
- If you cannot fill all of these, use grounding "abstained"."""

CLAIM_SHAPE = """Each claim object:
- scope: "component" | "pair" | "topology"
- components: string array of component roles
- aspect: "what" | "why" | "how" | "insufficient_evidence"
- text: grounded prose; numbers appear only as fact slots
- fact_refs: array of fact ref strings from the ledger (required unless aspect is insufficient_evidence)
- grounding: "authored" | "inferred" | "abstained"
- mechanism_id: set when grounding is authored and a library mechanism fits
- proposed_mechanism: required when grounding is inferred (see Mechanisms)
- confidence: "high" | "medium" | "low" (optional)
- observed_gap_seconds: optional float when asserting timing between events
Never use a field named claim. Put the sentence in text.

""" + MECHANISM_RULE + "\n\n" + SLOT_RULE
"""Prompt fragment that lists every claim field. Both prompts include it verbatim."""


def parse_claims(raw: object) -> tuple[list[Claim], int]:
    """Validate each claim on its own. Return the valid claims and the count dropped.

    A non-list input returns ([], 0) when it is None, else ([], 1).
    """
    if raw is None:
        return [], 0
    if not isinstance(raw, list):
        logger.warning("dropped claims: expected a list, got %s", type(raw).__name__)
        return [], 1
    claims: list[Claim] = []
    dropped = 0
    for item in raw:
        try:
            claims.append(Claim.model_validate(item))
        except ValidationError:
            dropped += 1
    if dropped:
        # Count only. Claim text can quote session data.
        logger.warning("dropped %d malformed claims", dropped)
    return claims, dropped
