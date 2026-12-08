"""Read the JSON object from a model reply that may have text around it."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_PREVIEW_CHARS = 200
# Greedy, so the match ends at the last fence. A JSON string cannot hold a raw
# newline, so this cannot match inside a string value.
_FENCE = re.compile(r"```[A-Za-z]*[ \t]*\r?\n(.*)```", re.DOTALL)


def extract_json_object(text: str, *, route: str) -> dict[str, Any]:
    """Return the first JSON object in a reply. Raise ValueError if there is none.

    The reply can be bare JSON, a code fence, or JSON with prose before or after
    it. A reply that is cut off raises, so the caller can retry. It does not
    return an inner object of the cut-off reply.
    """
    try:
        return _decode(text)
    except ValueError:
        logger.warning(
            "%s reply is not a JSON object: length=%d start=%r",
            route,
            len(text),
            text[:_PREVIEW_CHARS],
        )
        raise


def _decode(text: str) -> dict[str, Any]:
    body = text.strip()
    if not body.startswith(("{", "[")):
        fenced = _FENCE.search(body)
        if fenced:
            body = fenced.group(1).strip()
    if body.startswith("["):
        raise ValueError("model reply is a JSON array, not an object")
    start = body.find("{")
    if start < 0:
        raise ValueError("model reply has no JSON object")
    # raw_decode stops at the end of the first object, so text after it is
    # ignored, including text that has braces.
    value, _end = json.JSONDecoder().raw_decode(body, start)
    return value
