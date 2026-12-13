"""LLM failure classification.

Why: the old agents caught ``Exception`` and treated every failure the same, so a
billing/auth error (402/401/403) looked like "patient info missing" and was retried
by the graph's back-edge. Here we split failures into tiers so callers can decide
between retry, fail-fast, or degrade.

Tiers
-----
fatal      Retrying cannot help: bad key (401), no permission (403), billing (402),
           QUOTA EXHAUSTED (some vendors use 429 for this!), unknown model (404),
           malformed request (400/422).
transient  Might work later: real rate limit (429 "slow down"), timeout,
           connection error, 5xx. (The OpenAI SDK has already retried
           ``llm_max_retries`` times by then.)
unknown    Anything else; callers should treat it like transient but never loop.

The 429 trap: HTTP 429 means "Too Many Requests" but vendors also use it for
"you ran out of money/quota". Waiting helps the first, never the second, so we
look at the error code / message, not just the status.
"""

from __future__ import annotations
import math
from typing import Literal, Optional

import openai

FailureTier = Literal["fatal", "transient", "unknown"]

_FATAL_STATUS = {400, 401, 402, 403, 404, 422}

# Vendor error codes that mean "no money / no quota", whatever the HTTP status.
_QUOTA_CODES = {
    "insufficient_quota",
    "insufficient_balance",
    "billing_not_active",
    "billing_hard_limit_reached",
    "account_overdue",
    "quota_exceeded",
}
_QUOTA_MESSAGE_HINTS = (
    "exceeded your current quota",
    "insufficient_quota",
    "insufficient balance",
    "account overdue",
    "account_overdue",
)

MIN_RETRY_AFTER = 1
MAX_RETRY_AFTER = 120


def _error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if not code:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            inner = body.get("error") if isinstance(body.get("error"), dict) else body
            code = inner.get("code") or inner.get("type")
    return str(code).lower() if code else ""


def is_quota_exhausted(exc: BaseException) -> bool:
    """True when the vendor says the account has no balance/quota left."""
    if not isinstance(exc, openai.APIStatusError):
        return False
    if exc.status_code == 402:
        return True
    if _error_code(exc) in _QUOTA_CODES:
        return True
    text = str(getattr(exc, "message", "") or "").lower()
    return any(h in text for h in _QUOTA_MESSAGE_HINTS)


def classify_llm_error(exc: BaseException) -> FailureTier:
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return "transient"
    if isinstance(exc, openai.APIStatusError):
        if is_quota_exhausted(exc):
            return "fatal"  # even when the status is 429
        code = exc.status_code
        if code in _FATAL_STATUS:
            return "fatal"
        if code == 429 or code >= 500:
            return "transient"
    return "unknown"


def failure_reason(exc: BaseException) -> str:
    """Short machine-readable reason, for logs/metrics/API responses."""
    if isinstance(exc, openai.APITimeoutError):
        return "timeout"
    if isinstance(exc, openai.APIConnectionError):
        return "connection_error"
    if isinstance(exc, openai.APIStatusError):
        if is_quota_exhausted(exc):
            return "quota_exhausted"
        code = exc.status_code
        if code == 429:
            return "rate_limited"
        if code in (401, 403):
            return "auth_or_permission"
        if code == 404:
            return "model_not_found"
        if code in (400, 422):
            return "bad_request"
        if code >= 500:
            return "server_error"
    return "unknown"


def retry_after_seconds(exc: BaseException) -> Optional[int]:
    """Seconds the server asked us to wait (``retry-after[-ms]`` header), clamped; None if absent."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw_ms = headers.get("retry-after-ms")
        if raw_ms is not None:
            seconds = float(raw_ms) / 1000.0
        else:
            raw = headers.get("retry-after")
            if raw is None:
                return None
            seconds = float(raw)  # HTTP-date form is not supported -> falls to None
    except (TypeError, ValueError):
        return None
    return max(MIN_RETRY_AFTER, min(MAX_RETRY_AFTER, math.ceil(seconds)))


def short_error(exc: BaseException, limit: int = 200) -> str:
    """One-line, length-capped description that never embeds request payloads."""
    if isinstance(exc, openai.APIStatusError):
        return f"{type(exc).__name__}(status={exc.status_code}, reason={failure_reason(exc)})"
    return f"{type(exc).__name__}: {str(exc)[:limit]}"
