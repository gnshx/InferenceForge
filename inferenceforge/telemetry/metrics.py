from __future__ import annotations

import threading
from dataclasses import dataclass, field

try:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

    _HAS_PROM = True
except ImportError:
    _HAS_PROM = False


class _FallbackMetric:
    def __init__(self, name: str, doc: str, kind: str, buckets: tuple[float, ...] = ()):
        self.name = name
        self.doc = doc
        self.kind = kind
        self.buckets = buckets
        self._lock = threading.Lock()
        self.value = 0.0
        self.count = 0
        self.total = 0.0
        self.bucket_counts = [0 for _ in buckets]

    def set(self, v: float) -> None:
        with self._lock:
            self.value = float(v)

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self.value += amount

    def observe(self, v: float) -> None:
        with self._lock:
            self.count += 1
            self.total += float(v)
            for i, b in enumerate(self.buckets):
                if v <= b:
                    self.bucket_counts[i] += 1

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.doc}", f"# TYPE {self.name} {self.kind}"]
        if self.kind in ("gauge", "counter"):
            lines.append(f"{self.name} {self.value}")
        elif self.kind == "histogram":
            for b, c in zip(self.buckets, self.bucket_counts):
                lines.append(f'{self.name}_bucket{{le="{b}"}} {float(c)}')
            lines.append(f'{self.name}_bucket{{le="+Inf"}} {float(self.count)}')
            lines.append(f"{self.name}_sum {self.total}")
            lines.append(f"{self.name}_count {float(self.count)}")
        return lines


class MetricsRecorder:
    """Per-engine Prometheus metrics using an isolated CollectorRegistry.

    Uses prometheus_client when installed; falls back to an equivalent thread-safe
    Prometheus text-format exposition recorder in minimal benchmark environments.
    """

    def __init__(self) -> None:
        latency_buckets = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)
        tpot_buckets = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

        if _HAS_PROM:
            self.registry = CollectorRegistry()
            self.pending_requests = Gauge(
                "inferenceforge_pending_requests",
                "Number of requests currently waiting in the scheduler queue.",
                registry=self.registry,
            )
            self.running_requests = Gauge(
                "inferenceforge_running_requests",
                "Number of requests currently active in execution.",
                registry=self.registry,
            )
            self.active_backend_requests = Gauge(
                "inferenceforge_active_backend_requests",
                "Number of requests still executing inside backend threads (owning KV).",
                registry=self.registry,
            )
            self.active_kv_bytes = Gauge(
                "inferenceforge_active_kv_bytes",
                "Currently reserved KV-cache bytes.",
                registry=self.registry,
            )
            self.kv_budget_bytes = Gauge(
                "inferenceforge_kv_budget_bytes",
                "Configured KV-cache budget in bytes.",
                registry=self.registry,
            )
            self.requests_completed = Counter(
                "inferenceforge_requests_completed_total",
                "Total requests reaching COMPLETED terminal state.",
                registry=self.registry,
            )
            self.requests_rejected = Counter(
                "inferenceforge_requests_rejected_total",
                "Total requests rejected by admission control.",
                registry=self.registry,
            )
            self.requests_cancelled = Counter(
                "inferenceforge_requests_cancelled_total",
                "Total requests reaching CANCELLED terminal state.",
                registry=self.registry,
            )
            self.requests_timed_out = Counter(
                "inferenceforge_requests_timed_out_total",
                "Total requests reaching TIMEOUT terminal state.",
                registry=self.registry,
            )
            self.requests_failed = Counter(
                "inferenceforge_requests_failed_total",
                "Total requests reaching FAILED terminal state.",
                registry=self.registry,
            )
            self.queue_time_seconds = Histogram(
                "inferenceforge_queue_time_seconds",
                "Time spent waiting in the scheduler queue.",
                buckets=latency_buckets,
                registry=self.registry,
            )
            self.ttft_seconds = Histogram(
                "inferenceforge_ttft_seconds",
                "Time to first emitted token for streaming / continuous batching requests.",
                buckets=latency_buckets,
                registry=self.registry,
            )
            self.tpot_seconds = Histogram(
                "inferenceforge_tpot_seconds",
                "Mean time per output token after the first token.",
                buckets=tpot_buckets,
                registry=self.registry,
            )
            self.e2e_latency_seconds = Histogram(
                "inferenceforge_e2e_latency_seconds",
                "End-to-end request latency from submission to completion.",
                buckets=latency_buckets,
                registry=self.registry,
            )
            self._fallback_metrics: list[_FallbackMetric] = []
        else:
            self.registry = None
            self.pending_requests = _FallbackMetric("inferenceforge_pending_requests", "Pending requests.", "gauge")
            self.running_requests = _FallbackMetric("inferenceforge_running_requests", "Running requests.", "gauge")
            self.active_backend_requests = _FallbackMetric(
                "inferenceforge_active_backend_requests", "Active backend requests.", "gauge"
            )
            self.active_kv_bytes = _FallbackMetric("inferenceforge_active_kv_bytes", "Reserved KV bytes.", "gauge")
            self.kv_budget_bytes = _FallbackMetric("inferenceforge_kv_budget_bytes", "KV budget bytes.", "gauge")
            self.requests_completed = _FallbackMetric(
                "inferenceforge_requests_completed_total", "Completed requests.", "counter"
            )
            self.requests_rejected = _FallbackMetric(
                "inferenceforge_requests_rejected_total", "Rejected requests.", "counter"
            )
            self.requests_cancelled = _FallbackMetric(
                "inferenceforge_requests_cancelled_total", "Cancelled requests.", "counter"
            )
            self.requests_timed_out = _FallbackMetric(
                "inferenceforge_requests_timed_out_total", "Timed out requests.", "counter"
            )
            self.requests_failed = _FallbackMetric(
                "inferenceforge_requests_failed_total", "Failed requests.", "counter"
            )
            self.queue_time_seconds = _FallbackMetric(
                "inferenceforge_queue_time_seconds", "Queue wait seconds.", "histogram", latency_buckets
            )
            self.ttft_seconds = _FallbackMetric(
                "inferenceforge_ttft_seconds", "Time to first token seconds.", "histogram", latency_buckets
            )
            self.tpot_seconds = _FallbackMetric(
                "inferenceforge_tpot_seconds", "Time per output token seconds.", "histogram", tpot_buckets
            )
            self.e2e_latency_seconds = _FallbackMetric(
                "inferenceforge_e2e_latency_seconds", "E2E latency seconds.", "histogram", latency_buckets
            )
            self._fallback_metrics = [
                self.pending_requests,
                self.running_requests,
                self.active_backend_requests,
                self.active_kv_bytes,
                self.kv_budget_bytes,
                self.requests_completed,
                self.requests_rejected,
                self.requests_cancelled,
                self.requests_timed_out,
                self.requests_failed,
                self.queue_time_seconds,
                self.ttft_seconds,
                self.tpot_seconds,
                self.e2e_latency_seconds,
            ]

    def render(self) -> bytes:
        if _HAS_PROM and self.registry is not None:
            return generate_latest(self.registry)
        lines: list[str] = []
        for m in self._fallback_metrics:
            lines.extend(m.render())
        lines.append("")
        return "\n".join(lines).encode("utf-8")
