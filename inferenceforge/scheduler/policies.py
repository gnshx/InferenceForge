from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from inferenceforge.backends.base import GenerationResult

TerminalState = Literal["PENDING", "RUNNING", "COMPLETED", "CANCELLED", "TIMEOUT", "FAILED"]


@dataclass
class ScheduledRequest:
    request_id: str
    prompt: str
    input_tokens: int
    max_tokens: int
    temperature: float
    priority: int
    kv_bytes: int
    enqueued_at: float = field(default_factory=time.monotonic)
    deadline_at: float = 0.0
    slo_ms: float = 5000.0
    stream: bool = False
    state: TerminalState = "PENDING"
    future: asyncio.Future[GenerationResult] | None = None
    stream_queue: asyncio.Queue[tuple[str, Any]] | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float | None = None
    first_token_at: float | None = None
    finished_at: float | None = None
    kv_released: bool = False

    @property
    def estimated_total_tokens(self) -> int:
        return self.input_tokens + self.max_tokens


def select_batch(
    queue: list[ScheduledRequest],
    policy: str,
    max_batch_size: int,
    aging_rate_per_sec: float = 0.5,
    now: float | None = None,
) -> list[ScheduledRequest]:
    """Select up to max_batch_size compatible pending requests according to policy.

    Policies:
      - fifo: oldest request first
      - length_aware: pick anchor (oldest), group with closest estimated_total_tokens
      - priority: highest (priority + wait_time * aging_rate_per_sec) first (starvation-safe)
      - slo_aware: earliest effective SLO slack (slo_sec - wait_sec - est_cost) boosted by priority + aging
    """
    if not queue:
        return []
    now = now if now is not None else time.monotonic()

    def _collect(ordered: list[ScheduledRequest]) -> list[ScheduledRequest]:
        anchor = ordered[0]
        batch = [anchor]
        if anchor.stream:
            # In static-batching mode, streaming requests run solo inside the scheduler worker
            # so token chunks emit without blocking other requests' demux semantics.
            return batch
        for r in ordered[1:]:
            if len(batch) >= max_batch_size:
                break
            if not r.stream and abs(r.temperature - anchor.temperature) < 1e-6:
                batch.append(r)
        return batch

    if policy == "fifo":
        return _collect(queue)

    if policy == "length_aware":
        anchor = queue[0]
        if anchor.stream:
            return [anchor]
        compat = [r for r in queue[1:] if not r.stream and abs(r.temperature - anchor.temperature) < 1e-6]
        compat.sort(key=lambda r: abs(r.estimated_total_tokens - anchor.estimated_total_tokens))
        return [anchor] + compat[: max_batch_size - 1]

    if policy == "priority":
        def eff_priority(r: ScheduledRequest) -> tuple[float, float]:
            wait = max(0.0, now - r.enqueued_at)
            return (-(r.priority + wait * aging_rate_per_sec), r.enqueued_at)

        return _collect(sorted(queue, key=eff_priority))

    if policy == "slo_aware":
        def slo_key(r: ScheduledRequest) -> tuple[float, float]:
            wait_sec = max(0.0, now - r.enqueued_at)
            remaining_sec = (r.slo_ms / 1000.0) - wait_sec
            # Penalize very long expected outputs slightly while boosting priority and wait aging.
            est_decode_sec = r.max_tokens * 0.02
            score = remaining_sec - est_decode_sec - (r.priority * 0.5) - (wait_sec * aging_rate_per_sec)
            return (score, r.enqueued_at)

        return _collect(sorted(queue, key=slo_key))

    raise ValueError(f"Unknown scheduler policy: {policy}")
