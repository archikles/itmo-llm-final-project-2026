"""In-process metrics for requests, LLM calls, tools and latency."""

from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any


@dataclass
class RequestMetrics:
    """Metrics collected for a single user or evaluation request."""

    retrieval_latency_s: float = 0.0
    llm_latency_s: float = 0.0
    end_to_end_latency_s: float = 0.0
    ingestion_latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    llm_errors: int = 0
    tool_calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tool_errors: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tool_latency_s: dict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )

    def add_tokens(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens = self.input_tokens + self.output_tokens

    def as_dict(self) -> dict[str, Any]:
        return {
            "retrieval_latency_s": round(self.retrieval_latency_s, 4),
            "llm_latency_s": round(self.llm_latency_s, 4),
            "end_to_end_latency_s": round(self.end_to_end_latency_s, 4),
            "ingestion_latency_s": round(self.ingestion_latency_s, 4),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "llm_errors": self.llm_errors,
            "tool_calls": dict(self.tool_calls),
            "tool_errors": dict(self.tool_errors),
            "tool_latency_s": {
                name: round(value, 4)
                for name, value in self.tool_latency_s.items()
            },
        }


class MetricsRegistry:
    """Process-wide counters exposed through GET /metrics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.request_ok = 0
        self.request_error = 0
        self.llm_ok = 0
        self.llm_error = 0
        self.tool_ok: dict[str, int] = defaultdict(int)
        self.tool_error: dict[str, int] = defaultdict(int)
        self.latencies: dict[str, list[float]] = defaultdict(list)

    def record_request(self, success: bool, latency_s: float) -> None:
        with self._lock:
            if success:
                self.request_ok += 1
            else:
                self.request_error += 1
            self.latencies["end_to_end"].append(latency_s)

    def record_llm(self, success: bool, latency_s: float) -> None:
        with self._lock:
            if success:
                self.llm_ok += 1
            else:
                self.llm_error += 1
            self.latencies["llm"].append(latency_s)

    def record_tool(self, name: str, success: bool, latency_s: float) -> None:
        with self._lock:
            if success:
                self.tool_ok[name] += 1
            else:
                self.tool_error[name] += 1
            self.latencies[f"tool:{name}"].append(latency_s)

    def record_operation(self, name: str, latency_s: float) -> None:
        with self._lock:
            self.latencies[name].append(latency_s)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            averages = {
                name: round(sum(values) / len(values), 4)
                for name, values in self.latencies.items()
                if values
            }
            return {
                "request_ok": self.request_ok,
                "request_error": self.request_error,
                "llm_ok": self.llm_ok,
                "llm_error": self.llm_error,
                "tool_ok": dict(self.tool_ok),
                "tool_error": dict(self.tool_error),
                "avg_latency_s": averages,
            }


REGISTRY = MetricsRegistry()


class Timer:
    """Context manager that measures elapsed seconds with perf_counter."""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        self.elapsed = perf_counter() - self._start
