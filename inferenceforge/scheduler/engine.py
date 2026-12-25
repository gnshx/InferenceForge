from __future__ import annotations

import asyncio
import threading
import time
import uuid
from contextlib import suppress
from typing import Any

from inferenceforge.admission.controller import AdmissionController
from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.policies import ScheduledRequest, select_batch
from inferenceforge.telemetry.metrics import MetricsRecorder

TERMINAL_STATES = frozenset({"COMPLETED", "CANCELLED", "TIMEOUT", "FAILED"})


class SchedulerEngine:
    """Async coordinator driving bounded admission, static batching, deadlines, streaming, and cancellation.

    Reliability invariants:
    - Every admitted request transitions to exactly one terminal state.
    - Both non-streaming AND streaming requests pass through admission control, scheduling,
      KV-cache reservation, deadlines, and cancellation (no bypass path).
    - Deadlines are monitored independently so slow generations cannot starve queued timeouts.
    - Clients are notified immediately on timeout or cancellation; cancel_event stops streaming
      or cooperative workers at the next token boundary.
    - KV reservations for RUNNING requests are released ONLY when the backend thread actually
      finishes. During bounded shutdown, if backend work is still running after timeout_sec,
      KV reservations remain held honestly until the thread exits.
    - _kv_released is never retained after a request leaves _inflight (bounded memory).
    """

    def __init__(self, backend: InferenceBackend, settings: Settings):
        self.backend = backend
        self.settings = settings
        self.admission = AdmissionController(settings)
        kv_cfg = backend.get_kv_config()
        if kv_cfg is not None:
            self.admission.update_kv_config(**kv_cfg)
        self.metrics = MetricsRecorder()
        self.metrics.kv_budget_bytes.set(settings.kv_budget_bytes)

        self._queue: list[ScheduledRequest] = []
        self._inflight: dict[str, ScheduledRequest] = {}
        self._backend_active: set[str] = set()
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker_task: asyncio.Task | None = None
        self._deadline_task: asyncio.Task | None = None
        self._active_threads: set[threading.Thread] = set()
        self._stopping = False

        # Counters
        self.total_completed = 0
        self.total_rejected = 0
        self.total_cancelled = 0
        self.total_timed_out = 0
        self.total_failed = 0

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._worker_task is None or self._worker_task.done():
            self._stopping = False
            self._worker_task = asyncio.create_task(self._run_loop())
        if self._deadline_task is None or self._deadline_task.done():
            self._deadline_task = asyncio.create_task(self._deadline_loop())

    async def stop(self, timeout_sec: float = 5.0) -> None:
        self._stopping = True
        self._wakeup.set()
        if self._deadline_task:
            self._deadline_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._deadline_task

        # Signal cooperative cancellation to all active requests
        async with self._lock:
            for req in self._inflight.values():
                req.cancel_event.set()

        if self._worker_task:
            try:
                await asyncio.wait_for(self._worker_task, timeout=timeout_sec)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._worker_task

        # Finalize queued requests and release their KV immediately (backend never saw them).
        # For any request still executing inside a backend thread, notify the client as CANCELLED
        # but keep its KV reservation intact until that thread actually exits.
        async with self._lock:
            for req in list(self._queue):
                self._finalize_locked(req, "CANCELLED")
                self._release_kv_locked(req)
                self._inflight.pop(req.request_id, None)
            self._queue.clear()
            for rid, req in list(self._inflight.items()):
                self._finalize_locked(req, "CANCELLED")
                if rid not in self._backend_active:
                    self._release_kv_locked(req)
                    self._inflight.pop(rid, None)
            self._sync_gauges_locked()

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    @property
    def running_count(self) -> int:
        return sum(1 for r in self._inflight.values() if r.state == "RUNNING")

    @property
    def active_backend_count(self) -> int:
        return len(self._backend_active)

    def _sync_gauges_locked(self) -> None:
        self.metrics.pending_requests.set(len(self._queue))
        self.metrics.running_requests.set(sum(1 for r in self._inflight.values() if r.state == "RUNNING"))
        self.metrics.active_backend_requests.set(len(self._backend_active))
        self.metrics.active_kv_bytes.set(self.admission.active_kv_bytes)

    def _release_kv_locked(self, req: ScheduledRequest) -> None:
        if not req.kv_released:
            self.admission.release(req.kv_bytes)
            req.kv_released = True

    def _emit_stream_event(self, req: ScheduledRequest, event: tuple[str, Any]) -> None:
        if req.stream_queue is None or self._loop is None:
            return
        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(req.stream_queue.put_nowait, event)

    def _finalize_locked(
        self,
        req: ScheduledRequest,
        state: str,
        result: GenerationResult | None = None,
        exc: BaseException | None = None,
    ) -> bool:
        """Transition request to a terminal state exactly once. Returns True if transitioned."""
        if req.state in TERMINAL_STATES:
            return False
        req.state = state
        req.finished_at = time.monotonic()
        if state in ("CANCELLED", "TIMEOUT"):
            req.cancel_event.set()

        if state == "COMPLETED":
            self.total_completed += 1
            self.metrics.requests_completed.inc()
            e2e_sec = max(0.0, req.finished_at - req.enqueued_at)
            self.metrics.e2e_latency_seconds.observe(e2e_sec)
            if req.started_at is not None:
                self.metrics.queue_time_seconds.observe(max(0.0, req.started_at - req.enqueued_at))
            if req.future is not None and not req.future.done() and result is not None:
                req.future.set_result(result)
            if req.stream:
                self._emit_stream_event(req, ("done", result))
        elif state == "CANCELLED":
            self.total_cancelled += 1
            self.metrics.requests_cancelled.inc()
            if req.future is not None and not req.future.done():
                req.future.cancel()
            if req.stream:
                self._emit_stream_event(req, ("cancelled", None))
        elif state == "TIMEOUT":
            self.total_timed_out += 1
            self.metrics.requests_timed_out.inc()
            err = exc or TimeoutError("Request deadline exceeded")
            if req.future is not None and not req.future.done():
                req.future.set_exception(err)
            if req.stream:
                self._emit_stream_event(req, ("error", err))
        elif state == "FAILED":
            self.total_failed += 1
            self.metrics.requests_failed.inc()
            err = exc or RuntimeError("Request failed")
            if req.future is not None and not req.future.done():
                req.future.set_exception(err)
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
        if stream and not self.backend.supports_streaming:
            return None, 501, "Configured backend does not support streaming"
        input_tokens = self.backend.count_tokens(prompt)
        async with self._lock:
            if self._stopping:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, 503, "Engine is shutting down"
            ok, code, reason = self.admission.check(len(self._queue), input_tokens, max_tokens)
            if not ok:
                self.total_rejected += 1
                self.metrics.requests_rejected.inc()
                return None, code, reason

            kv_bytes = self.admission.estimate_request_kv(input_tokens, max_tokens)
            self.admission.reserve(kv_bytes)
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
                kv_bytes=kv_bytes,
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
        async with self._lock:
            req = self._inflight.get(request_id)
            if not req or req.state in TERMINAL_STATES:
                return False
            if req.state == "PENDING":
                self._queue = [r for r in self._queue if r.request_id != request_id]
                self._finalize_locked(req, "CANCELLED")
                self._release_kv_locked(req)
                self._inflight.pop(request_id, None)
                self._sync_gauges_locked()
                return True
            if req.state == "RUNNING":
                # Notify client immediately and signal worker; KV is released when backend returns.
                self._finalize_locked(req, "CANCELLED")
                self._sync_gauges_locked()
                return True
            return False

    async def _deadline_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(0.05)
            now = time.monotonic()
            async with self._lock:
                still_queued: list[ScheduledRequest] = []
                for req in self._queue:
                    if now >= req.deadline_at:
                        self._finalize_locked(
                            req, "TIMEOUT", exc=TimeoutError("Request deadline exceeded while queued")
                        )
                        self._release_kv_locked(req)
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

    def _run_stream_sync(self, req: ScheduledRequest) -> GenerationResult:
        t0 = time.monotonic()
        gen_req = GenerationRequest(
            request_id=req.request_id,
            prompt=req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            input_tokens=req.input_tokens,
        )
        chunks: list[str] = []
        first_tok_at: float | None = None
        last_tok_at: float | None = None
        for chunk in self.backend.generate_stream(gen_req, cancel_event=req.cancel_event):
            now = time.monotonic()
            if req.cancel_event.is_set():
                break
            if first_tok_at is None:
                first_tok_at = now
                req.first_token_at = now
                self.metrics.ttft_seconds.observe(max(0.0, now - req.enqueued_at))
            last_tok_at = now
            chunks.append(chunk)
            ttft_ms = round((first_tok_at - req.enqueued_at) * 1000.0, 2)
            self._emit_stream_event(req, ("token", (chunk, ttft_ms)))

        t1 = time.monotonic()
        text = "".join(chunks)
        comp_tokens = len(chunks)
        ttft_ms = round((first_tok_at - req.enqueued_at) * 1000.0, 2) if first_tok_at is not None else None
        tpot_ms: float | None = None
        if first_tok_at is not None and last_tok_at is not None and comp_tokens > 1:
            tpot_sec = (last_tok_at - first_tok_at) / (comp_tokens - 1)
            tpot_ms = round(tpot_sec * 1000.0, 2)
            self.metrics.tpot_seconds.observe(max(0.0, tpot_sec))
        finish = "cancelled" if req.cancel_event.is_set() else ("length" if comp_tokens >= req.max_tokens else "stop")
        return GenerationResult(
            request_id=req.request_id,
            text=text,
            prompt_tokens=req.input_tokens,
            completion_tokens=comp_tokens,
            finish_reason=finish,
            latency_ms=round((t1 - t0) * 1000.0, 3),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
        )

    def _run_batch_thread(
        self,
        batch: list[ScheduledRequest],
        done_event: asyncio.Event,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        thread = threading.current_thread()
        results_by_id: dict[str, GenerationResult] = {}
        error: BaseException | None = None
        try:
            if len(batch) == 1 and batch[0].stream:
                req = batch[0]
                res = self._run_stream_sync(req)
                results_by_id[req.request_id] = res
            else:
                gen_reqs = [
                    GenerationRequest(
                        request_id=r.request_id,
                        prompt=r.prompt,
                        max_tokens=r.max_tokens,
                        temperature=r.temperature,
                        input_tokens=r.input_tokens,
                    )
                    for r in batch
                ]
                results = self.backend.generate_batch(gen_reqs)
                results_by_id = {res.request_id: res for res in results}
        except BaseException as exc:
            error = exc
        finally:
            async def _cleanup() -> None:
                async with self._lock:
                    for r in batch:
                        self._backend_active.discard(r.request_id)
                        self._release_kv_locked(r)
                        self._inflight.pop(r.request_id, None)
                        if r.state in TERMINAL_STATES:
                            continue
                        if error is not None:
                            self._finalize_locked(r, "FAILED", exc=error)
                        else:
                            res = results_by_id.get(r.request_id)
                            if res is None:
                                self._finalize_locked(r, "FAILED", exc=RuntimeError("Missing backend result"))
                            else:
                                self._finalize_locked(r, "COMPLETED", result=res)
                    self._active_threads.discard(thread)
                    self._sync_gauges_locked()
                done_event.set()

            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(lambda: loop.create_task(_cleanup()))

    async def _run_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stopping:
            if not self._queue:
                self._wakeup.clear()
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue

            if self.settings.batch_window_ms > 0 and len(self._queue) < self.settings.max_batch_size:
                await asyncio.sleep(self.settings.batch_window_ms / 1000.0)

            now = time.monotonic()
            async with self._lock:
                still_valid: list[ScheduledRequest] = []
                for r in self._queue:
                    if r.state in TERMINAL_STATES:
                        continue
                    if now >= r.deadline_at:
                        self._finalize_locked(
                            r, "TIMEOUT", exc=TimeoutError("Request deadline exceeded while queued")
                        )
                        self._release_kv_locked(r)
                        self._inflight.pop(r.request_id, None)
                    else:
                        still_valid.append(r)
                self._queue = still_valid

                if not self._queue:
                    self._sync_gauges_locked()
                    continue

                batch = select_batch(
                    self._queue,
                    policy=self.settings.scheduler_policy,
                    max_batch_size=self.settings.max_batch_size,
                    aging_rate_per_sec=self.settings.aging_rate_per_sec,
                    now=now,
                )
                batch_ids = {r.request_id for r in batch}
                self._queue = [r for r in self._queue if r.request_id not in batch_ids]
                for r in batch:
                    r.state = "RUNNING"
                    r.started_at = now
                    self._backend_active.add(r.request_id)
                self._sync_gauges_locked()

            done_event = asyncio.Event()
            thread = threading.Thread(
                target=self._run_batch_thread,
                args=(batch, done_event, loop),
                daemon=True,
                name=f"if-worker-{batch[0].request_id}",
            )
            self._active_threads.add(thread)
            thread.start()
            # Wait for this backend batch to finish so KV ownership is strictly accurate.
            # If stop() cancels this await early, _run_batch_thread's finally block STILL
            # releases KV only when the thread actually exits.
            await done_event.wait()
