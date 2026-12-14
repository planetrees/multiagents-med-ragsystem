"""Centralized LLM client factory with provider-agnostic OpenAI-compatible support."""

from __future__ import annotations
from functools import lru_cache
from langchain_openai import ChatOpenAI

from ..observability.trace import TracedLLM
from .llm_signals import build_http_client
from .settings import get_settings


@lru_cache(maxsize=8)
def get_chat_model(temperature: float = 0.1) -> TracedLLM:
    """
    Return a cached, trace-counting ChatOpenAI instance configured from environment settings.
    Supports OpenAI as well as OpenAI-compatible endpoints (e.g., DeepSeek, DashScope)
    via OPENAI_BASE_URL. The returned proxy records call count / latency / tokens into the
    active request trace (see observability.trace) and delegates everything else.
    """
    settings = get_settings()
    kwargs: dict = {
        "model": settings.openai_model,
        "api_key": settings.openai_api_key,
        "temperature": temperature,
        "timeout": settings.llm_timeout,
        "max_retries": settings.llm_max_retries,
        # sees every HTTP response (incl. 429s the SDK retries) for adaptive concurrency
        "http_client": build_http_client(),
    }
    if settings.llm_stream_usage:
        kwargs["stream_usage"] = True  # opt-in: some OpenAI-compatible gateways reject stream_options
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return TracedLLM(ChatOpenAI(**kwargs))
