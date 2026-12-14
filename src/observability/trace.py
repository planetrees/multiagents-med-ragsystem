"""Per-request trace: node spans + LLM call accounting. Never stores patient text.

What is recorded (and only this): node name, timings, status, error *kind*, LLM call
count / latency / token usage. Prompts, completions and patient fields are never
copied here, so a trace can be returned to the client and written to logs safely.

Wiring:
  * ``traced_node(name, fn)``  wraps a LangGraph node and records one span.
  * ``TracedLLM(model)``       wraps the chat model and counts every ``invoke``.
  * ``current_trace``          a ContextVar so both find the active request trace
                               without being passed around.
"""

from __future__ import annotations

import contextvars
import functools
import re
import threading
import time
import uuid

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

current_trace: contextvars.ContextVar["RequestTrace | None"] = contextvars.ContextVar(
    "current_trace", default=None
)
_current_node: contextvars.ContextVar[str] = contextvars.ContextVar("current_node", default="-")


def new_request_id(candidate: str | None = None) -> str:
    """Accept a client-supplied id only if it is a safe token (log-injection guard)."""
    if candidate and _REQUEST_ID_RE.match(candidate):
        return candidate
    return uuid.uuid4().hex


def _usage(response) -> tuple[int, int]:
    meta = getattr(response, "usage_metadata", None) or {}
    try:
        return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
    except (TypeError, ValueError, AttributeError):
        return 0, 0


class RequestTrace:
    def __init__(self, request_id: str):
        self.request_id = request_id
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.spans: list[dict] = []
        self._llm: dict[str, dict] = {}  # node -> {calls, errors, ms, in, out}
        self.notes: dict[str, object] = {}  # counts and flags only, e.g. the context-budget manifest

    # ---- recording ----
    def note(self, key: str, value) -> None:
        with self._lock:
            self.notes[key] = value

    def now_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def add_span(self, span: dict) -> None:
        with self._lock:
            self.spans.append(span)

    def record_llm(self, node: str, ms: float, ok: bool, tokens_in: int = 0, tokens_out: int = 0) -> None:
        with self._lock:
            agg = self._llm.setdefault(node, {"calls": 0, "errors": 0, "ms": 0.0, "in": 0, "out": 0})
            agg["calls"] += 1
            agg["errors"] += 0 if ok else 1
            agg["ms"] += ms
            agg["in"] += tokens_in
            agg["out"] += tokens_out

    # ---- reading ----
    def llm_totals(self) -> dict:
        with self._lock:
            calls = sum(a["calls"] for a in self._llm.values())
            return {
                "calls": calls,
                "errors": sum(a["errors"] for a in self._llm.values()),
                "ms": round(sum(a["ms"] for a in self._llm.values()), 2),
                "input_tokens": sum(a["in"] for a in self._llm.values()),
                "output_tokens": sum(a["out"] for a in self._llm.values()),
            }

    def summary(self) -> dict:
        with self._lock:
            spans = []
            for s in self.spans:
                agg = self._llm.get(s["node"], {})
                spans.append({
                    **s,
                    "llm_calls": agg.get("calls", 0),
                    "llm_ms": round(agg.get("ms", 0.0), 2),
                })
        with self._lock:
            notes = dict(self.notes)
        return {
            "request_id": self.request_id,
            "total_ms": round(self.now_ms(), 2),
            "llm": self.llm_totals(),
            "spans": spans,
            **({"notes": notes} if notes else {}),
        }


def traced_node(name: str, fn):
    """Wrap a graph node so one span is recorded per execution (incl. interrupts/errors)."""

    @functools.wraps(fn)
    def wrapper(state, *args, **kwargs):
        trace = current_trace.get()
        if trace is None:
            return fn(state, *args, **kwargs)
        token = _current_node.set(name)
        start = trace.now_ms()
        status, extra = "ok", {}
        try:
            out = fn(state, *args, **kwargs)
            if isinstance(out, dict) and out.get("fatal_error"):
                fe = out["fatal_error"]
                status, extra = "fatal", {"fatal_kind": fe.get("kind"), "reason": fe.get("reason")}
            return out
        except BaseException as exc:  # noqa: BLE001 - re-raised; GraphInterrupt is control flow
            if type(exc).__name__ == "GraphInterrupt":
                status = "interrupted"
            else:
                status, extra = "error", {"error_type": type(exc).__name__}
            raise
        finally:
            trace.add_span({
                "node": name,
                "start_ms": round(start, 2),
                "duration_ms": round(trace.now_ms() - start, 2),
                "status": status,
                **extra,
            })
            _current_node.reset(token)

    return wrapper


class TracedLLM:
    """Thin proxy: counts calls / latency / tokens per node, delegates everything else."""

    def __init__(self, inner):
        self._inner = inner

    def invoke(self, messages, *args, **kwargs):
        trace = current_trace.get()
        node = _current_node.get()
        t0 = time.perf_counter()
        try:
            response = self._inner.invoke(messages, *args, **kwargs)
        except BaseException:
            if trace is not None:
                trace.record_llm(node, (time.perf_counter() - t0) * 1000, ok=False)
            raise
        if trace is not None:
            tin, tout = _usage(response)
            trace.record_llm(node, (time.perf_counter() - t0) * 1000, ok=True, tokens_in=tin, tokens_out=tout)
        return response

    def stream(self, messages, *args, **kwargs):
        """Yield chunks unchanged; record one call (latency, last reported usage) when the stream ends.

        A consumer that closes the generator early (client disconnect) is a cancellation, not a failure.
        """
        trace = current_trace.get()
        node = _current_node.get()
        t0 = time.perf_counter()
        usage_chunk, failed = None, False
        try:
            for chunk in self._inner.stream(messages, *args, **kwargs):
                if getattr(chunk, "usage_metadata", None):
                    usage_chunk = chunk
                yield chunk
        except Exception:
            failed = True
            raise
        finally:
            if trace is not None:
                tin, tout = _usage(usage_chunk)
                trace.record_llm(node, (time.perf_counter() - t0) * 1000, ok=not failed, tokens_in=tin, tokens_out=tout)

    def bind_tools(self, tools, **kwargs):
        # LangChain returns a new Runnable; keep tool-selection calls in the same trace.
        return TracedLLM(self._inner.bind_tools(tools, **kwargs))

    def __getattr__(self, item):  # with_structured_output / model attributes
        return getattr(self._inner, item)
