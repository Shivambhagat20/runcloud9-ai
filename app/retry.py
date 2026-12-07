"""One retry for model replies that are empty or not JSON."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

T = TypeVar("T")

_ATTEMPTS = 2
_USAGE_KEYS = ("promptTokens", "completionTokens", "totalTokens")


def complete_and_parse(
    complete: Callable[..., Any],
    parse: Callable[[Any], T],
    **kwargs: Any,
) -> tuple[T, dict[str, int]]:
    """Call the model and parse its reply, at most twice.

    Return the parsed reply and the token counts of all attempts.
    json.JSONDecodeError is a ValueError, so one except clause covers both.
    """
    total = dict.fromkeys(_USAGE_KEYS, 0)
    attempt = 0
    while True:
        attempt += 1
        try:
            raw, usage = complete(**kwargs)
            _add(total, usage)
            return parse(raw), total
        except ValueError as exc:
            # EmptyContentError carries the usage of a call that returned nothing.
            _add(total, getattr(exc, "usage", None))
            if attempt >= _ATTEMPTS:
                raise


def _add(total: dict[str, int], usage: dict[str, int] | None) -> None:
    for key in _USAGE_KEYS:
        total[key] += int((usage or {}).get(key) or 0)
