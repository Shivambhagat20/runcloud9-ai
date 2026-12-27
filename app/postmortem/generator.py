"""Build prompts and parse structured post-mortem output."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable

from app.catalog import RulesCatalogClient
from app.claims import CLAIM_SHAPE, parse_claims
from app.json_reply import extract_json_object
from app.llm import complete_json_with_usage
from app.models import AIContext, PostmortemLLMOutput, PostmortemResponse, TokenUsage
from app.postmortem.schema import POSTMORTEM_RESPONSE_FORMAT
from app.retry import complete_and_parse

PROMPT_VERSION = "postmortem-v6"
DEFAULT_MODEL = "anthropic/claude-haiku-5-5"
DEFAULT_EFFORT = "high"
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Thinking tokens count against this limit. At high effort one reply can use
# more than 20,000 tokens, so the limit must leave room for both parts.
MAX_OUTPUT_TOKENS = 32000
# The Go client gives a post-mortem 180 s. This limit is lower, so this service
# reports the timeout itself.
REQUEST_TIMEOUT_SECONDS = 150.0

logger = logging.getLogger(__name__)


def generate_postmortem(
    context: AIContext,
    catalog_client: RulesCatalogClient,
    *,
    complete_fn: Callable[..., Any] | None = None,
    model: str | None = None,
) -> PostmortemResponse:
    """Run post-mortem generation; skips the LLM when no API key is configured."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return PostmortemResponse(
            status="skipped",
            claims=[],
            summary="Post-mortem generation requires ANTHROPIC_API_KEY.",
            schema_version=context.schema_version,
            catalog_version=context.catalog_version,
            prompt_version=PROMPT_VERSION,
            model="none",
        )

    catalog = catalog_client.fetch()
    catalog_version = str(catalog.get("catalogVersion") or context.catalog_version)
    messages = build_messages(context, catalog)
    model_id = model or os.getenv("POSTMORTEM_MODEL") or DEFAULT_MODEL
    complete = complete_fn or complete_json_with_usage
    parsed, usage = complete_and_parse(
        complete,
        parse_llm_payload,
        messages=messages,
        model=model_id,
        max_tokens=MAX_OUTPUT_TOKENS,
        timeout=REQUEST_TIMEOUT_SECONDS,
        response_format=POSTMORTEM_RESPONSE_FORMAT,
        reasoning_effort=_effort(),
    )
    return PostmortemResponse(
        status="ok",
        claims=parsed.claims,
        summary=parsed.summary,
        insufficient_evidence=parsed.insufficient_evidence,
        schema_version=context.schema_version,
        catalog_version=catalog_version,
        prompt_version=PROMPT_VERSION,
        model=model_id,
        usage=TokenUsage.model_validate(usage),
    )


def _effort() -> str:
    """Return POSTMORTEM_EFFORT, or the default when the value is empty or unknown."""
    effort = os.getenv("POSTMORTEM_EFFORT", DEFAULT_EFFORT)
    if effort in _EFFORTS:
        return effort
    logger.warning(
        "POSTMORTEM_EFFORT=%r is not one of %s, using %s", effort, ", ".join(_EFFORTS), DEFAULT_EFFORT
    )
    return DEFAULT_EFFORT


def build_messages(context: AIContext, rules_catalog: dict[str, Any]) -> list[dict[str, str]]:
    context_json = context.model_dump_json(by_alias=True, exclude_none=True)
    rules_json = json.dumps(rules_catalog, separators=(",", ":"))
    system = _SYSTEM_PROMPT
    user = (
        "Session AIContext (facts, mechanisms, events):\n"
        f"{context_json}\n\n"
        "Rules catalog (cite only rules that appear in this session's facts/events):\n"
        f"{rules_json}\n\n"
        "Respond with JSON only."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_llm_payload(raw: Any) -> PostmortemLLMOutput:
    if isinstance(raw, str):
        data = extract_json_object(raw, route="postmortem")
    elif isinstance(raw, dict):
        data = raw
    else:
        raise TypeError(f"unexpected LLM payload type: {type(raw)!r}")
    claims, _dropped = parse_claims(data.get("claims"))
    return PostmortemLLMOutput.model_validate({**data, "claims": claims})


_SYSTEM_PROMPT = """You are runcloud9-ai, a post-mortem analyst for distributed systems lab sessions.

You receive a session AIContext: design config, fact ledger, signal descriptors, violations, optional library mechanisms, and timeline events.

Output JSON with this shape:
{
  "claims": [ ... ],
  "summary": "short session through-line for the student",
  "insufficient_evidence": [ "optional notes on what evidence would settle open questions" ]
}

""" + CLAIM_SHAPE + """

Fact slots belong only in claim text. Never put a slot in "summary" or "insufficient_evidence".

Rules:
1. Prefer library mechanisms from AIContext.mechanisms when their trigger rules fired and preconditions match the design. Set grounding to authored and mechanism_id to that library id.
2. When no library mechanism fits but the facts support a causal story, use grounding inferred with proposed_mechanism. Do not invent fact_refs; only cite refs present in the context.
3. When evidence is too weak, emit aspect insufficient_evidence or grounding abstained rather than guessing.
4. insufficient_evidence in the top-level array names signals or facts that would settle ambiguity.
5. Do not cite rules that did not fire in this session.

Fact kinds in the ledger:
- derived: computed from live metrics. Treat fact:derived:cache.expectedOpsPerAppRequest as a read-path model only (payload source is model, covers read_path). fact:derived:cache.opsPerAppRequest is observed request-path Redis ops/s divided by completed app http_requests_total rate (not the loadgen target). fact:derived:cache.flusherOpsPerSec is SCAN rate for write-behind flushers; never fold it into ops per app request. fact:derived:cache.readPathResidualOpsPerSec is what remains after the read-path model (writes, flusher GET/DEL mixed into get/del, or commands outside the allowlist). fact:derived:db.readShare.<host> is each replica's share of rate(db_read_total[10s]); fact:derived:db.replicaReadImbalance is max share minus 1/n over that same window, not lifetime counter totals.
- wiring: credential-free deploy env for how a node reaches DB, cache, or replicas (fact:wiring:<source>-><target>.<field>). Use with fact:config:loadgen.mix.<endpoint> to explain write traffic that does not fit the read-path cache model.
- trace: bounded sampled request journeys (fact:trace:<requestId>) with span timings; cite when explaining a concrete slow or miss-heavy request path. A statement may carry plan, a one-line summary of the Postgres plan such as "Seq Scan on posts, 50000 rows est., cost 1200.0". It is the planner's estimate, not a measurement: never report its rows or cost as observed rows or time. Only some requests carry plan, so a missing plan says nothing about how a query ran.

Cache read-path model (do not invent command counts):
- Cache-aside miss: two read commands plus one SET. Cache-aside hit: one read command.
- Layered proxy (write-through or write-behind) miss: one GET plus one SET. Proxy hit: one GET.
- Never describe a cache-aside miss as one GET plus one SET.
- When observed and expected derived cache ops diverge, name only leftovers the facts support: write traffic, write-behind flusher GET/DEL mixed into get/del series, SCAN/flusher traffic, or allowlist gaps. Do not invent causes or Redis counts.
"""
