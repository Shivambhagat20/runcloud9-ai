"""LiteLLM wrapper for runcloud9-ai."""

from __future__ import annotations

import logging
import os
from typing import Any, Final

from litellm import BadRequestError, completion

DEFAULT_MODEL = os.getenv("BRAIN_MODEL", "anthropic/claude-haiku-5-5")
REQUEST_TIMEOUT_SECONDS = 60.0

# Claude Haiku 5.5 thinks by default, and thinking tokens count against
# max_tokens. A route that sends no thinking setting can spend its whole
# max_tokens on thinking and return no JSON. So chat and reel captions send
# THINKING_OFF, and the post-mortem sends its own reasoning_effort.
THINKING_OFF: Final[dict[str, Any]] = {"thinking": {"type": "disabled"}}

# LiteLLM sends nothing to Anthropic for json_object, so on its own it does not
# make Claude return bare JSON. It stays for BRAIN_MODEL values from providers
# that honor it. A route that needs a guarantee passes a json_schema instead,
# and every parser reads the reply with app.json_reply.
_JSON_OBJECT: Final[dict[str, Any]] = {"type": "json_object"}

logger = logging.getLogger(__name__)


class EmptyContentError(ValueError):
    """The model returned no JSON. The call still used tokens."""

    def __init__(self, finish_reason: object, usage: dict[str, int]) -> None:
        super().__init__(f"LLM returned empty content (finish_reason={finish_reason})")
        self.usage = usage


def _usage_count(usage: Any, name: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(name) or 0)
    return int(getattr(usage, name, 0) or 0)


def complete(messages: list[dict[str, str]], **kwargs: Any) -> Any:
    """Call the configured LLM via LiteLLM. Not used in CI contract tests."""
    model = kwargs.pop("model", DEFAULT_MODEL)
    return completion(model=model, messages=messages, **kwargs)


def complete_json(messages: list[dict[str, str]], **kwargs: Any) -> str:
    """Return the assistant message content as a JSON string."""
    content, _usage = complete_json_with_usage(messages, **kwargs)
    return content


def complete_json_with_usage(
    messages: list[dict[str, str]], **kwargs: Any
) -> tuple[str, dict[str, int]]:
    """Return assistant JSON plus token counts for the Go session budget."""
    model = kwargs.pop("model", DEFAULT_MODEL)
    kwargs.setdefault("timeout", REQUEST_TIMEOUT_SECONDS)
    # Retries stay in the generators, so there is exactly one retry policy.
    kwargs.setdefault("num_retries", 0)
    response_format = kwargs.pop("response_format", _JSON_OBJECT)
    try:
        response = completion(
            model=model, messages=messages, response_format=response_format, **kwargs
        )
    except BadRequestError:
        if response_format["type"] != "json_schema":
            raise
        # A rejected schema must not block the route. The parser can still read
        # a reply that was not constrained.
        logger.warning("model rejected the reply schema, calling without it", exc_info=True)
        response = completion(
            model=model, messages=messages, response_format=_JSON_OBJECT, **kwargs
        )
    choice = response.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length":
        logger.warning("model output hit max_tokens=%s", kwargs.get("max_tokens"))
    content = _message_json(choice.message)
    usage = getattr(response, "usage", None)
    prompt = _usage_count(usage, "prompt_tokens")
    completion_tokens = _usage_count(usage, "completion_tokens")
    total = _usage_count(usage, "total_tokens")
    if total <= 0:
        total = prompt + completion_tokens
    counts = {
        "promptTokens": prompt,
        "completionTokens": completion_tokens,
        "totalTokens": total,
    }
    logger.info(
        "model call: model=%s finish_reason=%s max_tokens=%s prompt_tokens=%d completion_tokens=%d",
        model,
        finish_reason,
        kwargs.get("max_tokens"),
        prompt,
        completion_tokens,
    )
    if content is None:
        raise EmptyContentError(finish_reason, counts)
    return content, counts


def _message_json(message: Any) -> str | None:
    content = message.content
    if content and content.strip():
        return content
    # Some LiteLLM JSON modes return the object as a tool call.
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls and len(tool_calls) == 1:
        arguments = tool_calls[0].function.arguments
        if arguments and arguments.strip():
            return arguments
    return None
