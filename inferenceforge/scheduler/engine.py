from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import suppress

from inferenceforge.admission.controller import AdmissionController
from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.policies import ScheduledRequest, select_batch

TERMINAL_STATES = frozenset({"COMPLETED", "CANCELLED", "TIMEOUT", "FAILED"})


class SchedulerEngine:
    """Async coordinator driving bounded admission, static batching, deadlines, and cancellation.

    Key reliability invariants:
    - Every admitted request transitions to exactly one terminal state.
    - Deadlines are monitored independently so slow generations cannot starve queued timeouts.
    - Clients are notified immediately on timeout or cancellation.
    - KV reservations for RUNNING requests are released only when the backend call actually finishes,
      avoiding premature over-admission or double-release.
    """

    def __init__(self, backend: InferenceBackend, settings: Settings):
        self.backend = backend
        self.settings = settings
        self.admission = AdmissionController(settings)
        self._queue: list[ScheduledRequest] = []
        self._inflight: dict[str, ScheduledRequest] = {}
        self._kv_released: set[str] = set()
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._worker_task: asyncio.Task | None = None
        self._deadline_task: asyncio.Task | None = None
        self._stopping = False

        # Counters
        self.total_completed = 0
        self.total_rejected = 0
        self.total_cancelled = 0
        self.total_timed_out = 0
        self.total_failed = 0

    def start(self) -> None:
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
        if self._worker_task:
            try:
                await asyncio.wait_for(self._worker_task, timeout=timeout_sec)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._worker_task

        async with self._lock:
            for req in list(self._queue):
                self._finalize_locked(req, "CANCELLED")
                self._release_kv_locked(req)
            self._queue.clear()
            for req in list(self._inflight.values()):
                self._finalize_locked(req, "CANCELLED")
            self._inflight.clear()

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    def _release_kv_locked(self, req: ScheduledRequest) -> None:
        if req.request_id not in self._kv_released:
            self.admission.release(req.kv_bytes)
            self._kv_released.add(req.request_id)

    def _cleanup_kv_marker_locked(self, req: ScheduledRequest) -> None:
        self._kv_released.discard(req.request_id)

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
        if state == "COMPLETED":
            self.total_completed += 1
            if not req.future.done() and result is not None:
                req.future.set_result(result)
        elif state == "CANCELLED":
            self.total_cancelled += 1
            if not req.future.done():
                req.future.cancel()
        elif state == "TIMEOUT":
            self.total_timed_out += 1
            if not req.future.done():
                req.future.set_exception(exc or TimeoutError("Request deadline exceeded"))
        elif state == "FAILED":
            self.total_failed += 1
            if not req.future.done():
                req.future.set_exception(exc or RuntimeError("Request failed"))
        return True

    async def submit(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        priority: int = 0,
        timeout_sec: float | None = None,
    ) -> tuple[ScheduledRequest, int, str]:
        input_tokens = self.backend.count_tokens(prompt)
        async with self._lock:
            ok, code, reason = self.admission.check(len(self._queue), input_tokens, max_tokens)
            if not ok:
                self.total_rejected += 1
                return None, code, reason  # type: ignore[return-value]

            kv_bytes = self.admission.estimate_request_kv(input_tokens, max_tokens)
            self.admission.reserve(kv_bytes)
            now = time.monotonic()
            deadline = now + (timeout_sec if timeout_sec is not None else self.settings.request_timeout_sec)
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
                future=asyncio.get_running_loop().create_future(),
            )
            self._queue.append(req)
            self._inflight[req.request_id] = req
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
                return True
            if req.state == "RUNNING":
                # Notify client immediately; KV is released when the backend batch actually finishes.
                self._finalize_locked(req, "CANCELLED")
                return True
            return False

    async def _deadline_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(0.05)
            now = time.monotonic()
            async with self._lock:
                # Expire queued requests immediately and release KV
                still_queued: list[ScheduledRequest] = []
                for req in self._queue:
                    if now >= req.deadline_at:
                        self._finalize_locked(req, "TIMEOUT", exc=TimeoutError("Request deadline exceeded while queued"))
                        self._release_kv_locked(req)
                        self._inflight.pop(req.request_id, None)
                    else:
                        still_queued.append(req)
                self._queue = still_queued

                # Notify expired running requests immediately (KV released when backend returns)
                for req in self._inflight.values():
                    if req.state == "RUNNING" and now >= req.deadline_at:
                        self._finalize_locked(
                            req, "TIMEOUT", exc=TimeoutError("Request deadline exceeded during execution")
                        )

    async def _run_loop(self) -> None:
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
                        self._finalize_locked(r, "TIMEOUT", exc=TimeoutError("Request deadline exceeded while queued"))
                        self._release_kv_locked(r)
                        self._inflight.pop(r.request_id, None)
                    else:
                        still_valid.append(r)
                self._queue = still_valid

                if not self._queue:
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

            try:
                results: list[GenerationResult] = await asyncio.to_thread(self.backend.generate_batch, gen_reqs)
                by_id = {res.request_id: res for res in results}
                async with self._lock:
                    for r in batch:
                        self._release_kv_locked(r)
                        self._inflight.pop(r.request_id, None)
                        self._cleanup_kv_marker_locked(r)
                        if r.state in TERMINAL_STATES:
                            continue
                        res = by_id.get(r.request_id)
                        if res is None:
                            self._finalize_locked(r, "FAILED", exc=RuntimeError("Missing backend result"))
                        else:
                            self._finalize_locked(r, "COMPLETED", result=res)
            except Exception as exc:
                async with self._lock:
                    for r in batch:
                        self._release_kv_locked(r)
                        self._inflight.pop(r.request_id, None)
                        self._cleanup_kv_marker_locked(r)
                        self._finalize_locked(r, "FAILED", exc=exc)
