"""Shared claim prompt fragment and tolerant claim parsing."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from app.models import Claim

logger = logging.getLogger(__name__)

CLAIM_SHAPE = """Each claim object:
- scope: "component" | "pair" | "topology"
- components: string array of component roles
- aspect: "what" | "why" | "how" | "insufficient_evidence"
- text: grounded prose; every number must match a cited fact
- fact_refs: array of fact ref strings from the ledger (required unless aspect is insufficient_evidence)
- grounding: "authored" | "inferred" | "abstained"
- mechanism_id: set when grounding is authored and a library mechanism fits
- proposed_mechanism: required when grounding is inferred (trigger, config_precondition, causal_chain)
- confidence: "high" | "medium" | "low" (optional)
- observed_gap_seconds: optional float when asserting timing between events
Never use a field named claim. Put the sentence in text."""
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
