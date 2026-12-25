from __future__ import annotations

import asyncio
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from inferenceforge.admission.controller import AdmissionController
from inferenceforge.backends.base import GenerationRequest, GenerationResult
from inferenceforge.backends.continuous import SequenceState, StepwiseBackend
from inferenceforge.config.settings import Settings
from inferenceforge.memory.kv_manager import KVOwnershipManager
from inferenceforge.scheduler.policies import ScheduledRequest
from inferenceforge.telemetry.metrics import MetricsRecorder

TERMINAL_STATES = frozenset({"COMPLETED", "CANCELLED", "TIMEOUT", "FAILED"})


@dataclass
class _ActiveSeq:
    req: ScheduledRequest
    state: SequenceState
    token_times: list[float]


class ContinuousBatchingEngine:
    """Async continuous batching engine with explicit prefill/decode scheduling & KV ownership.

    Key properties:
    - Runs all backend prefill/decode calls inside a single dedicated GPU worker thread.
    - Admits waiting requests between decoding steps when slot, token budget, and KV budget allow.
    - Drops completed, timed-out, or cancelled sequences at the exact step boundary and frees
      both backend DynamicCache tensors and KVOwnershipManager reservations immediately.
    - Checks KV growth BEFORE running each decode step; under memory pressure, defers the
      lowest-priority active sequence(s) rather than advancing without reserved KV.
    - Unifies streaming and non-streaming requests through the exact same admission, scheduling,
      deadline, cancellation, and Prometheus telemetry lifecycle.
    """

    def __init__(self, backend: StepwiseBackend, settings: Settings):
        self.backend = backend
        self.settings = settings
        self.admission = AdmissionController(settings)
        kv_cfg = backend.get_kv_config()
        if kv_cfg is not None:
            self.admission.update_kv_config(**kv_cfg)
        self.kv = KVOwnershipManager(
            budget_bytes=settings.kv_budget_bytes,
            bytes_per_token=max(1, self.admission.bytes_per_token),
        )
        self.metrics = MetricsRecorder()
        self.metrics.kv_budget_bytes.set(settings.kv_budget_bytes)

        self._queue: list[ScheduledRequest] = []
        self._active: dict[str, _ActiveSeq] = {}
        self._inflight: dict[str, ScheduledRequest] = {}
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker_thread: threading.Thread | None = None
        self._deadline_task: asyncio.Task | None = None
        self._stopping = False

        # Counters & observability
        self.total_completed = 0
        self.total_rejected = 0
        self.total_cancelled = 0
        self.total_timed_out = 0
        self.total_failed = 0
        self.admissions_between_decodes = 0
        self.total_decode_steps = 0
        self.total_prefills = 0

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._stopping = False
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="if-continuous-worker",
            )
            self._worker_thread.start()
        if self._deadline_task is None or self._deadline_task.done():
            self._deadline_task = asyncio.create_task(self._deadline_loop())

    async def stop(self, timeout_sec: float = 5.0) -> None:
        self._stopping = True
        self._wakeup.set()
        if self._deadline_task:
            self._deadline_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._deadline_task
        with self._lock:
            for req in self._inflight.values():
                req.cancel_event.set()
        if self._worker_thread is not None:
            await asyncio.to_thread(self._worker_thread.join, timeout_sec)
        with self._lock:
            for req in list(self._queue):
                self._finalize_locked(req, "CANCELLED")
                self._inflight.pop(req.request_id, None)
            self._queue.clear()
            for rid, req in list(self._inflight.items()):
                self._finalize_locked(req, "CANCELLED")
                if rid not in self._active:
                    self._inflight.pop(rid, None)
            self._sync_gauges_locked()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def running_count(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def active_backend_count(self) -> int:
        with self._lock:
            return len(self._active)

    def _sync_gauges_locked(self) -> None:
        self.admission.active_kv_bytes = self.kv.active_bytes
        if self.kv.peak_bytes > self.admission.peak_kv_bytes:
            self.admission.peak_kv_bytes = self.kv.peak_bytes
        self.metrics.pending_requests.set(len(self._queue))
        self.metrics.running_requests.set(len(self._active))
        self.metrics.active_backend_requests.set(len(self._active))
        self.metrics.active_kv_bytes.set(self.kv.active_bytes)

    def _emit_to_loop(self, fn, *args) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(fn, *args)

    def _emit_stream_event(self, req: ScheduledRequest, event: tuple[str, Any]) -> None:
        if req.stream_queue is None:
            return
        self._emit_to_loop(req.stream_queue.put_nowait, event)

    def _finalize_locked(
        self,
        req: ScheduledRequest,
        state: str,
        result: GenerationResult | None = None,
        exc: BaseException | None = None,
    ) -> bool:
        if req.state in TERMINAL_STATES:
            return False
        req.state = state
        req.finished_at = time.monotonic()
        if state in ("CANCELLED", "TIMEOUT"):
            req.cancel_event.set()

        if state == "COMPLETED":
            self.total_completed += 1
            self.metrics.requests_completed.inc()
            self.metrics.e2e_latency_seconds.observe(max(0.0, req.finished_at - req.enqueued_at))
            if req.started_at is not None:
                self.metrics.queue_time_seconds.observe(max(0.0, req.started_at - req.enqueued_at))
            if req.future is not None and result is not None:
                def _set_res(fut=req.future, res=result):
                    if not fut.done():
                        fut.set_result(res)
                self._emit_to_loop(_set_res)
            if req.stream:
                self._emit_stream_event(req, ("done", result))
        elif state == "CANCELLED":
            self.total_cancelled += 1
            self.metrics.requests_cancelled.inc()
            if req.future is not None:
                def _cancel(fut=req.future):
                    if not fut.done():
                        fut.cancel()
                self._emit_to_loop(_cancel)
            if req.stream:
                self._emit_stream_event(req, ("cancelled", None))
        elif state == "TIMEOUT":
            self.total_timed_out += 1
            self.metrics.requests_timed_out.inc()
            err = exc or TimeoutError("Request deadline exceeded")
            if req.future is not None:
                def _set_exc(fut=req.future, e=err):
                    if not fut.done():
                        fut.set_exception(e)
                self._emit_to_loop(_set_exc)
            if req.stream:
                self._emit_stream_event(req, ("error", err))
        elif state == "FAILED":
            self.total_failed += 1
            self.metrics.requests_failed.inc()
            err = exc or RuntimeError("Request failed")
            if req.future is not None:
                def _set_err(fut=req.future, e=err):
                    if not fut.done():
                        fut.set_exception(e)
                self._emit_to_loop(_set_err)
            if req.stream:
                self._emit_stream_event(req, ("error", err))
        return True

    async def submit(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        priority: int = 0,
        timeout_sec: float | None = None,
        stream: bool = False,
        slo_ms: float | None = None,
    ) -> tuple[ScheduledRequest | None, int, str]:
        input_tokens = self.backend.count_tokens(prompt)
        with self._lock:
            if self._stopping:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 503, "Engine is shutting down"
            if input_tokens <= 0:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 400, f"input_tokens ({input_tokens}) must be positive"
            if max_tokens <= 0:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 400, f"max_tokens ({max_tokens}) must be positive"
            if input_tokens > self.settings.max_input_tokens:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 400, f"input_tokens ({input_tokens}) exceeds limit ({self.settings.max_input_tokens})"
            if input_tokens > self.settings.max_step_tokens:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 400, f"input_tokens ({input_tokens}) exceeds max_step_tokens ({self.settings.max_step_tokens})"
            if max_tokens > self.settings.max_output_tokens:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 400, f"max_tokens ({max_tokens}) exceeds limit ({self.settings.max_output_tokens})"
            if self.kv.estimate_bytes(input_tokens + 1) > self.kv.budget_bytes:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 503, "Request prompt exceeds total KV-cache budget"
            if len(self._queue) >= self.settings.max_pending_requests:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 429, f"queue full ({len(self._queue)}/{self.settings.max_pending_requests})"

            now = time.monotonic()
            deadline = now + (timeout_sec if timeout_sec is not None else self.settings.request_timeout_sec)
            loop = asyncio.get_running_loop()
            req = ScheduledRequest(
                request_id=f"req-{uuid.uuid4().hex[:12]}",
                prompt=prompt,
                input_tokens=input_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                priority=priority,
                kv_bytes=self.kv.estimate_bytes(input_tokens + 1),
                enqueued_at=now,
                deadline_at=deadline,
                slo_ms=slo_ms if slo_ms is not None else self.settings.slo_target_ms,
                stream=stream,
                future=loop.create_future(),
                stream_queue=asyncio.Queue() if stream else None,
            )
            self._queue.append(req)
            self._inflight[req.request_id] = req
            self._sync_gauges_locked()
        self._wakeup.set()
        return req, 200, "ok"

    async def cancel(self, request_id: str) -> bool:
        with self._lock:
            req = self._inflight.get(request_id)
            if not req or req.state in TERMINAL_STATES:
                return False
            if req.state == "PENDING":
                self._queue = [r for r in self._queue if r.request_id != request_id]
                self._finalize_locked(req, "CANCELLED")
                self._inflight.pop(request_id, None)
                self._sync_gauges_locked()
                return True
            if req.state == "RUNNING":
                # Worker thread will drop DynamicCache and release KV at the next step boundary.
                self._finalize_locked(req, "CANCELLED")
                self._sync_gauges_locked()
                return True
            return False

    async def _deadline_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(0.05)
            now = time.monotonic()
            with self._lock:
                still_queued: list[ScheduledRequest] = []
                for req in self._queue:
                    if now >= req.deadline_at:
                        self._finalize_locked(
                            req, "TIMEOUT", exc=TimeoutError("Request deadline exceeded while queued")
                        )
                        self._inflight.pop(req.request_id, None)
                    else:
                        still_queued.append(req)
                self._queue = still_queued
                for req in self._inflight.values():
                    if req.state == "RUNNING" and now >= req.deadline_at:
                        self._finalize_locked(
                            req, "TIMEOUT", exc=TimeoutError("Request deadline exceeded during execution")
                        )
                self._sync_gauges_locked()

    def _sort_waiting_locked(self, now: float) -> None:
        policy = self.settings.scheduler_policy
        aging = self.settings.aging_rate_per_sec
        if policy == "fifo":
            self._queue.sort(key=lambda r: r.enqueued_at)
        elif policy == "length_aware":
            self._queue.sort(key=lambda r: (r.estimated_total_tokens, r.enqueued_at))
        elif policy == "priority":
            self._queue.sort(key=lambda r: (-(r.priority + max(0.0, now - r.enqueued_at) * aging), r.enqueued_at))
        elif policy == "slo_aware":
            def slo_key(r: ScheduledRequest) -> tuple[float, float]:
                waited = max(0.0, now - r.enqueued_at)
                remaining = (r.slo_ms / 1000.0) - waited
                est_cost = r.max_tokens * 0.02
                return (remaining - est_cost - (r.priority * 0.5) - (waited * aging), r.enqueued_at)

            self._queue.sort(key=slo_key)
        else:
            raise ValueError(f"Unknown scheduler policy: {policy}")

    def _build_result(self, entry: _ActiveSeq, finish_reason: str) -> GenerationResult:
        req = entry.req
        st = entry.state
        now = time.monotonic()
        first_at = entry.token_times[0] if entry.token_times else None
        last_at = entry.token_times[-1] if entry.token_times else None
        ttft_ms = round((first_at - req.enqueued_at) * 1000.0, 2) if first_at is not None else None
        tpot_ms: float | None = None
        if first_at is not None and last_at is not None and len(entry.token_times) > 1:
            tpot_sec = (last_at - first_at) / (len(entry.token_times) - 1)
            tpot_ms = round(tpot_sec * 1000.0, 2)
            self.metrics.tpot_seconds.observe(max(0.0, tpot_sec))
        return GenerationResult(
            request_id=req.request_id,
            text=st.decoded_text.strip(),
            prompt_tokens=st.prompt_tokens,
            completion_tokens=st.decoded_tokens,
            finish_reason=finish_reason,
            latency_ms=round((now - (req.started_at or req.enqueued_at)) * 1000.0, 3),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
        )

    def _drop_active_locked(self, rid: str) -> _ActiveSeq | None:
        entry = self._active.pop(rid, None)
        if entry is not None:
            self.kv.release(rid)
            self._inflight.pop(rid, None)
        return entry

    def _worker_loop(self) -> None:
        while not self._stopping:
            # 1. Reap cancelled/expired active sequences BEFORE running the next step.
            to_release: list[SequenceState] = []
            with self._lock:
                for rid in list(self._active.keys()):
                    entry = self._active[rid]
                    if entry.req.cancel_event.is_set() or entry.req.state in TERMINAL_STATES:
                        dropped = self._drop_active_locked(rid)
                        if dropped is not None:
                            to_release.append(dropped.state)
                has_work = bool(self._queue or self._active)
                self._sync_gauges_locked()
            for st in to_release:
                self.backend.release(st)

            if not has_work:
                self._wakeup.wait(timeout=0.05)
                self._wakeup.clear()
                continue

            now = time.monotonic()
            tokens_used = 0
            to_prefill: list[ScheduledRequest] = []
            had_active_before = False

            # 2. Pick waiting requests to prefill between decode steps.
            with self._lock:
                had_active_before = len(self._active) > 0
                self._sort_waiting_locked(now)
                still_waiting: list[ScheduledRequest] = []
                for r in self._queue:
                    if r.state in TERMINAL_STATES:
                        self._inflight.pop(r.request_id, None)
                        continue
                    if now >= r.deadline_at:
                        self._finalize_locked(
                            r, "TIMEOUT", exc=TimeoutError("Request deadline exceeded while queued")
                        )
                        self._inflight.pop(r.request_id, None)
                        continue
                    can_slot = len(self._active) + len(to_prefill) < self.settings.max_batch_size
                    can_tok = tokens_used + r.input_tokens <= self.settings.max_step_tokens
                    if can_slot and can_tok and self.kv.allocate(r.request_id, r.input_tokens + 1):
                        r.state = "RUNNING"
                        r.started_at = now
                        tokens_used += r.input_tokens
                        to_prefill.append(r)
                    else:
                        still_waiting.append(r)
                self._queue = still_waiting
                self._sync_gauges_locked()

            # 3. Execute prefills (emitting the first token immediately).
            for r in to_prefill:
                if self._stopping or r.cancel_event.is_set():
                    with self._lock:
                        self.kv.release(r.request_id)
                        self._finalize_locked(r, "CANCELLED")
                        self._inflight.pop(r.request_id, None)
                        self._sync_gauges_locked()
                    continue
                try:
                    gen_req = GenerationRequest(
                        request_id=r.request_id,
                        prompt=r.prompt,
                        max_tokens=r.max_tokens,
                        temperature=r.temperature,
                        input_tokens=r.input_tokens,
                    )
                    state, first_out = self.backend.prefill(gen_req)
                    self.total_prefills += 1
                    tok_ts = time.monotonic()
                    r.first_token_at = tok_ts
                    self.metrics.ttft_seconds.observe(max(0.0, tok_ts - r.enqueued_at))
                    ttft_ms = round((tok_ts - r.enqueued_at) * 1000.0, 2)
                    entry = _ActiveSeq(req=r, state=state, token_times=[tok_ts])
                    if had_active_before:
                        self.admissions_between_decodes += 1
                    if r.stream and first_out.token_text and not r.cancel_event.is_set():
                        self._emit_stream_event(r, ("token", (first_out.token_text, ttft_ms)))

                    if first_out.finished or r.cancel_event.is_set():
                        self.backend.release(state)
                        with self._lock:
                            self.kv.release(r.request_id)
                            self._inflight.pop(r.request_id, None)
                            if r.state not in TERMINAL_STATES:
                                res = self._build_result(entry, first_out.finish_reason or "stop")
                                self._finalize_locked(r, "COMPLETED", result=res)
                            self._sync_gauges_locked()
                    else:
                        with self._lock:
                            self._active[r.request_id] = entry
                            self._sync_gauges_locked()
                except BaseException as exc:
                    with self._lock:
                        self.kv.release(r.request_id)
                        self._inflight.pop(r.request_id, None)
                        self._finalize_locked(r, "FAILED", exc=exc)
                        self._sync_gauges_locked()

            # 4. Run one batched decode step across active sequences that fit token & KV budgets.
            decode_entries: list[_ActiveSeq] = []
            with self._lock:
                # Prioritize higher-priority / tighter-SLO sequences when KV or step budget is tight.
                candidates = sorted(
                    self._active.values(),
                    key=lambda e: (-e.req.priority, e.req.enqueued_at),
                )
                for entry in candidates:
                    if entry.req.cancel_event.is_set() or entry.req.state in TERMINAL_STATES:
                        continue
                    if tokens_used + 1 > self.settings.max_step_tokens and decode_entries:
                        continue
                    if self.kv.grow(entry.req.request_id, 1):
                        tokens_used += 1
                        decode_entries.append(entry)
                self._sync_gauges_locked()

            if not decode_entries:
                if not to_prefill:
                    # Memory-pressure deadlock breaker: if active sequences cannot grow 1 token,
                    # evict the lowest-priority active sequence (never retry already-streamed output).
                    evict_state: SequenceState | None = None
                    with self._lock:
                        if self._active:
                            victim = min(
                                self._active.values(),
                                key=lambda e: (e.req.priority, -e.req.enqueued_at),
                            )
                            dropped = self._drop_active_locked(victim.req.request_id)
                            if dropped is not None:
                                evict_state = dropped.state
                                self._finalize_locked(
                                    dropped.req,
                                    "FAILED",
                                    exc=RuntimeError("KV-cache budget exhausted during decode"),
                                )
                            self._sync_gauges_locked()
                    if evict_state is not None:
                        self.backend.release(evict_state)
                    else:
                        time.sleep(0.005)
                continue

            states = [e.state for e in decode_entries]
            try:
                step_outs = self.backend.decode_step(states)
                self.total_decode_steps += 1
                tok_ts = time.monotonic()
                done_states: list[SequenceState] = []
                with self._lock:
                    for entry, out in zip(decode_entries, step_outs):
                        r = entry.req
                        entry.token_times.append(tok_ts)
                        ttft_ms = round((entry.token_times[0] - r.enqueued_at) * 1000.0, 2)
                        if r.stream and out.token_text and not r.cancel_event.is_set():
                            self._emit_stream_event(r, ("token", (out.token_text, ttft_ms)))
                        if out.finished or r.cancel_event.is_set() or r.state in TERMINAL_STATES:
                            dropped = self._drop_active_locked(r.request_id)
                            if dropped is not None:
                                done_states.append(dropped.state)
                            if r.state not in TERMINAL_STATES:
                                res = self._build_result(entry, out.finish_reason or "stop")
                                self._finalize_locked(r, "COMPLETED", result=res)
                    self._sync_gauges_locked()
                for st in done_states:
                    self.backend.release(st)
            except BaseException as exc:
                err_states: list[SequenceState] = []
                with self._lock:
                    for entry in decode_entries:
                        dropped = self._drop_active_locked(entry.req.request_id)
                        if dropped is not None:
                            err_states.append(dropped.state)
                        self._finalize_locked(entry.req, "FAILED", exc=exc)
                    self._sync_gauges_locked()
                for st in err_states:
                    self.backend.release(st)

        # Drain active GPU tensors cleanly on exit.
        remaining: list[SequenceState] = []
        with self._lock:
            for rid in list(self._active.keys()):
                dropped = self._drop_active_locked(rid)
                if dropped is not None:
                    remaining.append(dropped.state)
            self._sync_gauges_locked()
        for st in remaining:
            self.backend.release(st)
