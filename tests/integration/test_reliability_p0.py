from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from inferenceforge.api.app import create_app
from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend
from inferenceforge.backends.mock import MockBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.engine import SchedulerEngine


class SlowBackend(InferenceBackend):
    def __init__(self, delay_sec: float = 0.4):
        self._delay_sec = delay_sec

    @property
    def model_id(self) -> str:
        return "slow-mock"

    @property
    def is_mock(self) -> bool:
        return True

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        time.sleep(self._delay_sec)
        return [
            GenerationResult(
                request_id=r.request_id,
                text="ok",
                prompt_tokens=r.input_tokens or 1,
                completion_tokens=1,
                finish_reason="stop",
                latency_ms=self._delay_sec * 1000.0,
            )
            for r in requests
        ]


def test_running_request_timeout_notifies_early_and_releases_kv():
    async def _run():
        settings = Settings(batch_window_ms=0.0, max_batch_size=1, request_timeout_sec=10.0)
        engine = SchedulerEngine(SlowBackend(delay_sec=0.35), settings)
        engine.start()
        try:
            req, code, _ = await engine.submit(prompt="hello world", max_tokens=4, timeout_sec=0.1)
            assert code == 200
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                await req.future
            elapsed = time.monotonic() - t0
            assert elapsed < 0.25, f"Expected immediate timeout notification, got {elapsed:.3f}s"
            assert engine.total_timed_out == 1
            # Wait for backend thread to finish so KV is safely released
            await asyncio.sleep(0.35)
            assert engine.admission.active_kv_bytes == 0
            assert engine.total_completed == 0
        finally:
            await engine.stop()

    asyncio.run(_run())


def test_running_request_cancellation_single_terminal_state():
    async def _run():
        settings = Settings(batch_window_ms=0.0, max_batch_size=1)
        engine = SchedulerEngine(SlowBackend(delay_sec=0.25), settings)
        engine.start()
        try:
            req, code, _ = await engine.submit(prompt="cancel me", max_tokens=4)
            assert code == 200
            await asyncio.sleep(0.05)
            assert req.state == "RUNNING"
            ok = await engine.cancel(req.request_id)
            assert ok is True
            # Second cancel must be a no-op
            assert await engine.cancel(req.request_id) is False
            await asyncio.sleep(0.3)
            assert engine.total_cancelled == 1
            assert engine.total_completed == 0
            assert engine.admission.active_kv_bytes == 0
        finally:
            await engine.stop()

    asyncio.run(_run())


def test_sse_streaming_completions_and_chat():
    settings = Settings(backend="mock", batch_window_ms=0.0)
    app = create_app(settings=settings, backend=MockBackend(per_token_delay_ms=0.0))
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/completions",
            json={"model": "mock-small-model", "prompt": "hi", "max_tokens": 4, "stream": True},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert "data: " in body
            assert "ttft_ms" in body
            assert "data: [DONE]" in body

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mock-small-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert "chat.completion.chunk" in body
            assert "data: [DONE]" in body


def test_streaming_returns_501_when_backend_does_not_support_it():
    app = create_app(settings=Settings(), backend=SlowBackend(delay_sec=0.01))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/completions",
            json={"model": "slow-mock", "prompt": "hi", "max_tokens": 4, "stream": True},
        )
        assert resp.status_code == 501
