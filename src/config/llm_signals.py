"""Observe upstream 429s *including the ones the OpenAI SDK silently retries*.

The SDK retries 429s internally, so the application only sees the ones that
exhausted the retries (a late, weak signal). An httpx response hook sees every
HTTP response, so the adaptive concurrency gate can react to the first 429.

Quota-exhausted 429s are NOT announced as rate limits: slowing down does not
help when the account has no balance.
"""

from __future__ import annotations
from typing import Callable

import httpx

from .llm_errors import _QUOTA_CODES, _QUOTA_MESSAGE_HINTS

_listeners: list[Callable[[], None]] = []


def subscribe_rate_limit(callback: Callable[[], None]) -> None:
    if callback not in _listeners:
        _listeners.append(callback)


def unsubscribe_rate_limit(callback: Callable[[], None]) -> None:
    if callback in _listeners:
        _listeners.remove(callback)


def emit_rate_limit() -> None:
    for cb in list(_listeners):
        try:
            cb()
        except Exception:  # a broken listener must never break LLM calls
            pass


def _body_means_quota(text: str) -> bool:
    low = text.lower()
    return any(c in low for c in _QUOTA_CODES) or any(h in low for h in _QUOTA_MESSAGE_HINTS)


def _on_response(response: httpx.Response) -> None:
    if response.status_code != 429:
        return
    try:
        response.read()  # error bodies are tiny; needed to tell rate limit from quota
        quota = _body_means_quota(response.text)
    except Exception:
        quota = False
    if not quota:
        emit_rate_limit()


def build_http_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """httpx client whose response hook reports genuine 429 rate limits."""
    return httpx.Client(event_hooks={"response": [_on_response]}, transport=transport)
