from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from inferenceforge.memory.kv_manager import KVOwnershipManager

PolicyName = Literal["fifo", "length_aware", "priority", "slo_aware"]


@dataclass
class SimRequest:
    request_id: str
    arrival_step: int
    prompt_tokens: int
    output_tokens: int
    priority: int = 0
    slo_e2e_steps: int = 40
    # Runtime state
    phase: Literal["WAITING", "PREFILL", "DECODE", "COMPLETED", "CANCELLED"] = "WAITING"
    decoded_tokens: int = 0
    first_token_step: int | None = None
    start_step: int | None = None
    finish_step: int | None = None
    step_events: list[int] = field(default_factory=list)


class ContinuousBatchingSimulator:
    """Deterministic step-level continuous batching engine with explicit prefill/decode phases.

    NOTE: This simulator validates scheduling semantics, KV ownership, cancellation, and
    starvation prevention. Simulator metrics MUST be reported separately from real GPU runs.
    """

    def __init__(
        self,
        policy: PolicyName = "slo_aware",
        max_active_sequences: int = 4,
        token_budget_per_step: int = 256,
        kv_budget_tokens: int = 2048,
        bytes_per_token: int = 16384,
        aging_rate_per_step: float = 0.25,
    ):
        self.policy = policy
        self.max_active_sequences = max_active_sequences
        self.token_budget_per_step = token_budget_per_step
        self.aging_rate_per_step = aging_rate_per_step
        self.kv = KVOwnershipManager(
            budget_bytes=kv_budget_tokens * bytes_per_token,
            bytes_per_token=bytes_per_token,
        )
        self.waiting: list[SimRequest] = []
        self.active: list[SimRequest] = []
        self.completed: list[SimRequest] = []
        self.cancelled: list[SimRequest] = []
        self.step_count = 0
        self.peak_active = 0
        self.admissions_between_decodes = 0

        self._seen_ids: set[str] = set()

    def enqueue(self, req: SimRequest) -> None:
        if req.request_id in self._seen_ids:
            raise ValueError(f"Duplicate request_id: {req.request_id}")
        if req.prompt_tokens <= 0 or req.output_tokens <= 0:
            raise ValueError(f"Invalid token counts for {req.request_id}: prompt={req.prompt_tokens}, output={req.output_tokens}")
        if self.kv.estimate_bytes(req.prompt_tokens) > self.kv.budget_bytes:
            raise ValueError(f"Request {req.request_id} prompt_tokens={req.prompt_tokens} exceeds entire KV budget")
        self._seen_ids.add(req.request_id)
        self.waiting.append(req)

    def cancel(self, request_id: str) -> bool:
        for lst in (self.waiting, self.active):
            for i, r in enumerate(lst):
                if r.request_id == request_id:
                    lst.pop(i)
                    r.phase = "CANCELLED"
                    self.kv.release(r.request_id)
                    self.cancelled.append(r)
                    return True
        return False

    def _sort_waiting(self, step: int) -> None:
        if self.policy == "fifo":
            self.waiting.sort(key=lambda r: (r.arrival_step, r.request_id))
        elif self.policy == "length_aware":
            self.waiting.sort(key=lambda r: (r.prompt_tokens + r.output_tokens, r.arrival_step))
        elif self.policy == "priority":
            self.waiting.sort(
                key=lambda r: (
                    -(r.priority + (step - r.arrival_step) * self.aging_rate_per_step),
                    r.arrival_step,
                )
            )
        elif self.policy == "slo_aware":
            # Favor requests with tighter remaining SLO slack, boosted by priority & aging.
            def slo_key(r: SimRequest) -> tuple[float, int]:
                waited = max(0, step - r.arrival_step)
                remaining_slack = r.slo_e2e_steps - waited - r.output_tokens
                aging_boost = waited * self.aging_rate_per_step
                score = remaining_slack - (r.priority * 1.5) - aging_boost
                return (score, r.arrival_step)

            self.waiting.sort(key=slo_key)

    def step(self) -> int:
        """Advance simulation by one scheduling step. Returns tokens processed in this step."""
        step = self.step_count
        tokens_used = 0
        had_decode = any(r.phase == "DECODE" for r in self.active)

        # 1. Decode phase: advance already-active decode sequences only when KV growth succeeds.
        still_active: list[SimRequest] = []
        for r in self.active:
            if r.phase == "DECODE":
                if tokens_used + 1 <= self.token_budget_per_step and self.kv.grow(r.request_id, 1):
                    r.decoded_tokens += 1
                    r.step_events.append(step)
                    if r.first_token_step is None:
                        r.first_token_step = step
                    tokens_used += 1
                if r.decoded_tokens >= r.output_tokens:
                    r.phase = "COMPLETED"
                    r.finish_step = step
                    self.kv.release(r.request_id)
                    self.completed.append(r)
                else:
                    still_active.append(r)
            else:
                still_active.append(r)
        self.active = still_active

        # 2. Prefill phase: admit waiting requests if slot, token budget, and KV budget allow.
        self._sort_waiting(step)
        remaining_waiting: list[SimRequest] = []
        for r in self.waiting:
            can_slot = len(self.active) < self.max_active_sequences
            can_tok = tokens_used + r.prompt_tokens <= self.token_budget_per_step
            can_kv = self.kv.can_allocate(r.prompt_tokens)
            if can_slot and can_tok and can_kv and self.kv.allocate(r.request_id, r.prompt_tokens):
                r.phase = "DECODE"
                r.start_step = step
                tokens_used += r.prompt_tokens
                self.active.append(r)
                if had_decode:
                    self.admissions_between_decodes += 1
            else:
                remaining_waiting.append(r)
        self.waiting = remaining_waiting

        if len(self.active) > self.peak_active:
            self.peak_active = len(self.active)
        self.step_count += 1
        return tokens_used

    def run_all(self, requests: list[SimRequest], max_steps: int = 10000) -> dict:
        by_arrival: dict[int, list[SimRequest]] = {}
        for r in requests:
            by_arrival.setdefault(r.arrival_step, []).append(r)
        pending_arrivals = len(requests)

        stalled = False
        zero_progress_steps = 0
        while self.step_count < max_steps and (pending_arrivals > 0 or self.waiting or self.active):
            arriving = by_arrival.pop(self.step_count, [])
            for r in arriving:
                self.enqueue(r)
                pending_arrivals -= 1
            tokens_used = self.step()
            if tokens_used == 0 and (self.waiting or self.active):
                zero_progress_steps += 1
                if zero_progress_steps >= 5:
                    stalled = True
                    break
            else:
                zero_progress_steps = 0

        ttfts = [r.first_token_step - r.arrival_step for r in self.completed if r.first_token_step is not None]
        e2es = [r.finish_step - r.arrival_step for r in self.completed if r.finish_step is not None]
        slo_met = sum(
            1 for r in self.completed if r.finish_step is not None and (r.finish_step - r.arrival_step) <= r.slo_e2e_steps
        )
        total = max(1, len(self.completed))
        return {
            "policy": self.policy,
            "is_mock": True,
            "is_simulator": True,
            "stalled": stalled,
            "steps": self.step_count,
            "completed": len(self.completed),
            "cancelled": len(self.cancelled),
            "avg_ttft_steps": round(sum(ttfts) / max(1, len(ttfts)), 2),
            "avg_e2e_steps": round(sum(e2es) / max(1, len(e2es)), 2),
            "p95_e2e_steps": sorted(e2es)[min(len(e2es) - 1, int(0.95 * (len(e2es) - 1)))] if e2es else 0,
            "slo_goodput_pct": round(100.0 * slo_met / total, 1),
            "peak_active_sequences": self.peak_active,
            "admissions_between_decodes": self.admissions_between_decodes,
            "active_kv_bytes_after": self.kv.active_bytes,
            "peak_kv_bytes": self.kv.peak_bytes,
        }
