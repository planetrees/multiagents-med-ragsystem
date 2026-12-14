"""Token streaming for direct RAG answers over Server-Sent Events.

The model is asked for ``{"answer": "...[E1]..."}`` so every answer can be schema- and
citation-checked. Streaming must not weaken that contract, so the stream has two layers:

* ``delta`` events carry the answer text as it is generated. They are *provisional*:
  the citation check needs the whole answer.
* one terminal ``done`` event carries the validated result. If validation fails after text
  was already shown, ``done`` has ``retract: true`` and the client must discard the deltas.

Blocking model I/O runs in a worker thread and hands chunks to the event loop through a
bounded queue, so a slow client back-pressures the model thread instead of buffering without
limit. The event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import threading
import time
from typing import AsyncIterator, Callable

import structlog
from anyio import to_thread

from ..observability import metrics

logger = structlog.get_logger(__name__)

metrics.describe("rag_stream_total", "SSE answer streams by outcome")
metrics.describe("rag_stream_first_token_seconds", "Seconds from stream start to the first answer text")
metrics.describe("rag_stream_seconds", "Seconds a stream held its concurrency permit")

_ACTIVE = 0
_ACTIVE_LOCK = threading.Lock()
metrics.describe("rag_streams_active", "SSE streams currently open")
metrics.gauge("rag_streams_active", lambda: _ACTIVE)

_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", '"': '"', "\\": "\\", "/": "/"}


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class AnswerExtractor:
    """Pull the decoded text of the JSON ``"answer"`` string out of a stream of raw model chunks.

    Chunks can split anywhere: inside the key, inside an escape such as ``\\n`` or ``\\u4e2d``.
    Text after the closing quote (other fields, a code fence) is ignored.
    """

    _KEY = '"answer"'

    def __init__(self) -> None:
        self._head = ""      # unmatched tail while looking for the key
        self._state = "seek"  # seek -> colon -> value -> done
        self._escape = ""    # partial escape sequence carried across chunks
        self._high = 0       # pending high surrogate of a \uD83D\uDE00 style pair

    @property
    def done(self) -> bool:
        return self._state == "done"

    def feed(self, chunk: str) -> str:
        out: list[str] = []
        text = chunk
        if self._state == "seek":
            self._head += text
            at = self._head.find(self._KEY)
            if at < 0:
                self._head = self._head[-len(self._KEY):]
                return ""
            text, self._head, self._state = self._head[at + len(self._KEY):], "", "colon"
        if self._state == "colon":
            text = text.lstrip()
            if not text:
                return ""
            if text[0] != ":":  # the key text appeared as a value, not as a key: keep looking
                self._state = "seek"
                return self.feed(text)
            text = text[1:]
            self._state = "quote"
        if self._state == "quote":
            text = text.lstrip()
            if not text:
                return ""
            if text[0] != '"':
                self._state = "done"
                return ""
            text, self._state = text[1:], "value"
        for ch in text:
            if self._state != "value":
                break
            if self._escape:
                self._escape += ch
                if self._escape[1] == "u":
                    if len(self._escape) < 6:
                        continue
                    self._unit(self._escape[2:], out)
                else:
                    self._flush_high(out)
                    out.append(_ESCAPES.get(ch, ch))
                self._escape = ""
            elif ch == "\\":
                self._escape = "\\"
            elif ch == '"':
                self._flush_high(out)
                self._state = "done"
            else:
                self._flush_high(out)
                out.append(ch)
        return "".join(out)

    def _unit(self, hex4: str, out: list[str]) -> None:
        """Decode one \\uXXXX code unit; astral characters arrive as a surrogate pair across two escapes."""
        try:
            unit = int(hex4, 16)
        except ValueError:
            self._flush_high(out)
            return
        if 0xD800 <= unit < 0xDC00:
            self._flush_high(out)
            self._high = unit
        elif 0xDC00 <= unit < 0xE000 and self._high:
            out.append(chr(0x10000 + ((self._high - 0xD800) << 10) + (unit - 0xDC00)))
            self._high = 0
        else:
            self._flush_high(out)
            out.append("\ufffd" if 0xDC00 <= unit < 0xE000 else chr(unit))

    def _flush_high(self, out: list[str]) -> None:
        if self._high:  # a high surrogate that never got its partner: emit U+FFFD, never a lone surrogate
            out.append("\ufffd")
            self._high = 0


def _text(chunk) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # provider content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


async def stream_answer(
    llm,
    messages,
    *,
    finalize: Callable[[str], dict],
    describe_error: Callable[[BaseException], dict],
    meta: dict,
    max_seconds: float,
    heartbeat: float,
    queue_chunks: int,
) -> AsyncIterator[str]:
    """Yield SSE frames: ``meta``, then ``delta``*, then exactly one of ``done`` / ``error``."""
    global _ACTIVE
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, queue_chunks))
    stop = threading.Event()
    ctx = contextvars.copy_context()  # carries the request trace into the model thread

    def put(item) -> bool:
        try:
            fut = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
        except RuntimeError:  # loop already closed
            return False
        while not stop.is_set():
            try:
                fut.result(timeout=0.1)
                return True
            except concurrent.futures.TimeoutError:
                continue  # queue full: the client is slower than the model, so wait (back-pressure)
            except Exception:  # noqa: BLE001 - cancelled/closed loop
                return False
        fut.cancel()
        return False

    def pump() -> None:
        stream = None
        try:
            stream = iter(llm.stream(messages))
            for chunk in stream:
                if stop.is_set():
                    return
                text = _text(chunk)
                if text and not put(("chunk", text)):
                    return
            put(("end", None))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            put(("error", exc))
        finally:
            close = getattr(stream, "close", None)
            if close is not None:  # closing the generator closes the upstream HTTP response
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

    started = time.monotonic()
    deadline = started + max_seconds
    extractor, raw, first_delta, outcome = AnswerExtractor(), [], None, "cancelled"
    with _ACTIVE_LOCK:
        _ACTIVE += 1
    try:
        yield sse("meta", meta)
        threading.Thread(target=ctx.run, args=(pump,), name="rag-stream", daemon=True).start()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                outcome = "timeout"
                yield sse("error", {"reason": "stream_timeout", "retryable": True})
                return
            try:
                kind, value = await asyncio.wait_for(queue.get(), min(heartbeat, remaining))
            except asyncio.TimeoutError:
                yield ": ping\n\n"  # SSE comment: keeps idle proxies from closing the connection
                continue
            if kind == "end":
                break
            if kind == "error":
                outcome = "error"
                logger.warning("qa.stream_failed", error_type=type(value).__name__)
                yield sse("error", describe_error(value))
                return
            raw.append(value)
            piece = extractor.feed(value)
            if piece:
                if first_delta is None:
                    first_delta = time.monotonic() - started
                    metrics.observe("rag_stream_first_token_seconds", first_delta)
                yield sse("delta", {"text": piece})
        try:
            result = await to_thread.run_sync(finalize, "".join(raw))
        except BaseException as exc:  # noqa: BLE001
            outcome = "error"
            yield sse("error", describe_error(exc))
            return
        outcome = "answered" if result["answerable"] else "refused"
        # Text was shown but the validated answer is a refusal / different: tell the client to discard it.
        yield sse("done", {**result, "retract": first_delta is not None and not result["answerable"]})
    finally:
        stop.set()
        with _ACTIVE_LOCK:
            _ACTIVE -= 1
        metrics.inc("rag_stream_total", outcome=outcome)
        metrics.observe("rag_stream_seconds", time.monotonic() - started)
