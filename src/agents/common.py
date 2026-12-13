"""Small helpers shared by LLM agents."""

from __future__ import annotations
import json

from .intake_agent import extract_json_text


class JsonParseError(ValueError):
    """JSON parse failed; ``raw`` is the model text so callers can run a repair round."""

    def __init__(self, message: str, raw: str = ""):
        super().__init__(message)
        self.raw = raw


def call_json(llm, messages) -> tuple[dict, str]:
    """invoke -> (parsed JSON object, raw text). Raises JsonParseError / ValueError / transport errors."""
    response = llm.invoke(messages)
    raw = response.content if isinstance(response.content, str) else str(response.content)
    try:
        data = json.loads(extract_json_text(raw))
    except json.JSONDecodeError as e:
        raise JsonParseError(f"invalid JSON ({e.msg})", raw=raw) from e
    if not isinstance(data, dict):
        raise JsonParseError("LLM JSON root is not an object", raw=raw)
    return data, raw
