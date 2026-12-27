"""Build prompts and parse structured post-mortem output."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

from app.catalog import RulesCatalogClient
from app.claims import parse_claims
from app.json_reply import extract_json_object
from app.llm import complete_json_with_usage
from app.models import AIContext, PostmortemLLMOutput, PostmortemResponse, TokenUsage
from app.postmortem.prompt import system_prompt, user_message
from app.postmortem.schema import POSTMORTEM_RESPONSE_FORMAT
from app.retry import complete_and_parse

PROMPT_VERSION = "postmortem-v7"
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
    return [
        {"role": "system", "content": system_prompt(context)},
        {"role": "user", "content": user_message(context, rules_catalog)},
    ]


def parse_llm_payload(raw: Any) -> PostmortemLLMOutput:
    if isinstance(raw, str):
        data = extract_json_object(raw, route="postmortem")
    elif isinstance(raw, dict):
        data = raw
    else:
        raise TypeError(f"unexpected LLM payload type: {type(raw)!r}")
    claims, _dropped = parse_claims(data.get("claims"))
    return PostmortemLLMOutput.model_validate({**data, "claims": claims})
