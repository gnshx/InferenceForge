from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import suppress

from inferenceforge.admission.controller import AdmissionController
from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.policies import ScheduledRequest, select_batch


class SchedulerEngine:
    """Async coordinator driving bounded admission, static batching, deadlines, and cancellation."""

    def __init__(self, backend: InferenceBackend, settings: Settings):
        self.backend = backend
        self.settings = settings
        self.admission = AdmissionController(settings)
        self._queue: list[ScheduledRequest] = []
        self._inflight: dict[str, ScheduledRequest] = {}
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._worker_task: asyncio.Task | None = None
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

    async def stop(self) -> None:
        self._stopping = True
        self._wakeup.set()
        if self._worker_task:
            with suppress(asyncio.CancelledError):
                await self._worker_task
        async with self._lock:
            for req in self._queue:
                if not req.future.done():
                    req.state = "CANCELLED"
                    self.total_cancelled += 1
                    self.admission.release(req.kv_bytes)
                    req.future.cancel()
            self._queue.clear()

    @property
    def pending_count(self) -> int:
        return len(self._queue)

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
            deadline = now + (timeout_sec or self.settings.request_timeout_sec)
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
            if not req:
                return False
            if req.state == "PENDING":
                self._queue = [r for r in self._queue if r.request_id != request_id]
                req.state = "CANCELLED"
                self.total_cancelled += 1
                self.admission.release(req.kv_bytes)
                self._inflight.pop(request_id, None)
                if not req.future.done():
                    req.future.cancel()
                return True
            if req.state == "RUNNING":
                # Cooperative cancel: stop delivering output once batch returns
                req.state = "CANCELLED"
                return True
            return False

    async def _run_loop(self) -> None:
        while not self._stopping:
            if not self._queue:
                self._wakeup.clear()
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue

            # Batch collection window
            if self.settings.batch_window_ms > 0 and len(self._queue) < self.settings.max_batch_size:
                await asyncio.sleep(self.settings.batch_window_ms / 1000.0)

            now = time.monotonic()
            async with self._lock:
                # Reap expired pending requests immediately
                still_valid: list[ScheduledRequest] = []
                for r in self._queue:
                    if now >= r.deadline_at:
                        r.state = "TIMEOUT"
                        self.total_timed_out += 1
                        self.admission.release(r.kv_bytes)
                        self._inflight.pop(r.request_id, None)
                        if not r.future.done():
                            r.future.set_exception(TimeoutError("Request deadline exceeded while queued"))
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
                        self.admission.release(r.kv_bytes)
                        self._inflight.pop(r.request_id, None)
                        if r.state == "CANCELLED":
                            self.total_cancelled += 1
                            if not r.future.done():
                                r.future.cancel()
                            continue
                        res = by_id.get(r.request_id)
                        if res is None:
                            r.state = "FAILED"
                            self.total_failed += 1
                            if not r.future.done():
                                r.future.set_exception(RuntimeError("Missing backend result"))
                        else:
                            r.state = "COMPLETED"
                            self.total_completed += 1
                            if not r.future.done():
                                r.future.set_result(res)
            except Exception as exc:
                async with self._lock:
                    for r in batch:
                        self.admission.release(r.kv_bytes)
                        self._inflight.pop(r.request_id, None)
                        r.state = "FAILED"
                        self.total_failed += 1
                        if not r.future.done():
                            r.future.set_exception(exc)
