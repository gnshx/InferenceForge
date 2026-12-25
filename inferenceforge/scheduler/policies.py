from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Literal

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
    state: TerminalState = "PENDING"
    future: asyncio.Future[GenerationResult] = field(default_factory=lambda: asyncio.get_event_loop().create_future())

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
    """
    if not queue:
        return []
    now = now if now is not None else time.monotonic()

    if policy == "fifo":
        anchor = queue[0]
        batch = [anchor]
        remaining = [r for r in queue[1:] if abs(r.temperature - anchor.temperature) < 1e-6]
        for r in remaining:
            if len(batch) >= max_batch_size:
                break
            batch.append(r)
        return batch

    if policy == "length_aware":
        anchor = queue[0]
        compat = [r for r in queue[1:] if abs(r.temperature - anchor.temperature) < 1e-6]
        compat.sort(key=lambda r: abs(r.estimated_total_tokens - anchor.estimated_total_tokens))
        return [anchor] + compat[: max_batch_size - 1]

    if policy == "priority":
        def eff_priority(r: ScheduledRequest) -> tuple[float, float]:
            wait = max(0.0, now - r.enqueued_at)
            return (-(r.priority + wait * aging_rate_per_sec), r.enqueued_at)

        ordered = sorted(queue, key=eff_priority)
        anchor = ordered[0]
        batch = [anchor]
        for r in ordered[1:]:
            if len(batch) >= max_batch_size:
                break
            if abs(r.temperature - anchor.temperature) < 1e-6:
                batch.append(r)
        return batch

    raise ValueError(f"Unknown scheduler policy: {policy}")
