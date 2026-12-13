"""API-key authentication -> opaque principal id used to namespace server-side state.

The principal is a hash prefix, never the key itself, so it is safe to put in
thread ids and logs. With no keys configured the service runs open (local dev)
and says so in /health/ready.
"""

from __future__ import annotations

import hashlib
import hmac

from fastapi import Header, HTTPException

from ..config.settings import get_settings

ANONYMOUS = "anonymous"


def configured_keys() -> list[str]:
    return [k.strip() for k in get_settings().api_keys.split(",") if k.strip()]


def auth_enabled() -> bool:
    return bool(configured_keys())


def principal_for(key: str) -> str:
    return "k-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def require_principal(x_api_key: str | None = Header(default=None)) -> str:
    keys = configured_keys()
    if not keys:
        return ANONYMOUS
    matched = None
    candidate = (x_api_key or "").encode("utf-8")
    for key in keys:  # no early exit: constant work regardless of which key matches
        if hmac.compare_digest(key.encode("utf-8"), candidate):
            matched = key
    if matched is None:
        raise HTTPException(
            status_code=401,
            detail={"kind": "unauthorized", "message": "missing or invalid X-API-Key"},
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return principal_for(matched)
