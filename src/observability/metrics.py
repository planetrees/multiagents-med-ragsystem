"""Dependency-free metrics in Prometheus text exposition format.

Counters, histograms and callback gauges only; labels must be low-cardinality
(route, outcome, status), never request ids or patient data.
"""

from __future__ import annotations

import threading
from typing import Callable

DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


def _key(labels: dict) -> tuple:
    return tuple(sorted(labels.items()))


def _fmt(name: str, labels: tuple, value) -> str:
    if labels:
        body = ",".join(f'{k}="{str(v)}"' for k, v in labels)
        return f"{name}{{{body}}} {value}"
    return f"{name} {value}"


class Registry:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple, float]] = {}
        self._hist: dict[str, dict[tuple, dict]] = {}
        self._gauges: dict[str, Callable[[], float]] = {}
        self._help: dict[str, str] = {}

    def describe(self, name: str, text: str) -> None:
        self._help[name] = text

    def inc(self, name: str, value: float = 1, **labels) -> None:
        with self._lock:
            series = self._counters.setdefault(name, {})
            series[_key(labels)] = series.get(_key(labels), 0) + value

    def observe(self, name: str, value: float, buckets=DEFAULT_BUCKETS, **labels) -> None:
        with self._lock:
            series = self._hist.setdefault(name, {})
            h = series.setdefault(_key(labels), {"buckets": buckets, "counts": [0] * len(buckets), "sum": 0.0, "n": 0})
            for i, edge in enumerate(h["buckets"]):
                if value <= edge:
                    h["counts"][i] += 1
            h["sum"] += value
            h["n"] += 1

    def gauge(self, name: str, fn: Callable[[], float]) -> None:
        self._gauges[name] = fn

    def counter_value(self, name: str, **labels) -> float:
        with self._lock:
            return self._counters.get(name, {}).get(_key(labels), 0)

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._hist.clear()

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name, series in sorted(self._counters.items()):
                lines.append(f"# HELP {name} {self._help.get(name, name)}")
                lines.append(f"# TYPE {name} counter")
                for labels, v in sorted(series.items()):
                    lines.append(_fmt(name, labels, v))
            for name, series in sorted(self._hist.items()):
                lines.append(f"# HELP {name} {self._help.get(name, name)}")
                lines.append(f"# TYPE {name} histogram")
                for labels, h in sorted(series.items()):
                    for edge, c in zip(h["buckets"], h["counts"]):
                        lines.append(_fmt(f"{name}_bucket", labels + (("le", edge),), c))
                    lines.append(_fmt(f"{name}_bucket", labels + (("le", "+Inf"),), h["n"]))
                    lines.append(_fmt(f"{name}_sum", labels, round(h["sum"], 6)))
                    lines.append(_fmt(f"{name}_count", labels, h["n"]))
        for name, fn in sorted(self._gauges.items()):
            try:
                value = fn()
            except Exception:  # a broken gauge must not break scraping
                continue
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value}")
        return "\n".join(lines) + "\n"


metrics = Registry()
metrics.describe("clinical_requests_total", "Clinical analyze/review requests by outcome")
metrics.describe("clinical_request_seconds", "End-to-end latency of clinical requests")
metrics.describe("llm_calls_total", "LLM invocations made by clinical requests")
metrics.describe("llm_tokens_total", "LLM tokens reported by the provider")
metrics.describe("qa_requests_total", "Retrieval requests by route and answerability")
metrics.describe("qa_request_seconds", "Retrieval latency")
metrics.describe("http_rejected_total", "Requests rejected before reaching a handler")
