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
from inferenceforge.scheduler.policies import ScheduledRequest, select_batch


class SlowCancelBackend(InferenceBackend):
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


def test_streaming_goes_through_admission_control_and_auth():
    settings = Settings(
        backend="mock",
        max_input_tokens=3,
        batch_window_ms=0.0,
        api_key="secret-token",
    )
    app = create_app(settings=settings, backend=MockBackend(per_token_delay_ms=0.0))
    with TestClient(app) as client:
        # Missing API key rejected
        r_unauth = client.post(
            "/v1/completions",
            json={"prompt": "hi", "max_tokens": 2, "stream": True},
        )
        assert r_unauth.status_code == 401

        # Overlong streaming prompt is rejected by admission control (NOT bypassed!)
        r_bad = client.post(
            "/v1/completions",
            headers={"Authorization": "Bearer secret-token"},
            json={"prompt": "one two three four five", "max_tokens": 2, "stream": True},
        )
        assert r_bad.status_code == 400

        # Valid streaming request passes through scheduler & records Prometheus metrics
        with client.stream(
            "POST",
            "/v1/completions",
            headers={"Authorization": "Bearer secret-token"},
            json={"prompt": "hi there", "max_tokens": 4, "stream": True},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert "ttft_ms" in body
            assert "data: [DONE]" in body

        metrics = client.get("/metrics").text
        assert "inferenceforge_requests_completed_total 1.0" in metrics
        assert "inferenceforge_ttft_seconds_count 1.0" in metrics


def test_bounded_shutdown_keeps_kv_ownership_until_thread_exits():
    async def _run():
        settings = Settings(batch_window_ms=0.0, max_batch_size=1, request_timeout_sec=10.0)
        engine = SchedulerEngine(SlowCancelBackend(delay_sec=0.35), settings)
        engine.start()
        req, code, _ = await engine.submit(prompt="long running", max_tokens=4)
        assert code == 200 and req is not None
        await asyncio.sleep(0.05)
        assert req.state == "RUNNING"
        assert engine.active_backend_count == 1
        kv_before = engine.admission.active_kv_bytes
        assert kv_before > 0

        t0 = time.monotonic()
        await engine.stop(timeout_sec=0.05)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"stop() should be bounded, took {elapsed:.3f}s"
        # Underlying thread is still running -> KV ownership MUST still be held honestly
        assert engine.active_backend_count == 1
        assert engine.admission.active_kv_bytes == kv_before

        # Once backend thread finishes, cleanup releases KV to zero
        await asyncio.sleep(0.45)
        assert engine.active_backend_count == 0
        assert engine.admission.active_kv_bytes == 0

    asyncio.run(_run())


def test_slo_aware_static_policy_prioritizes_tight_slo():
    q = [
        ScheduledRequest("bg", "x", 20, 100, 0.0, priority=0, kv_bytes=0, enqueued_at=0.0, slo_ms=60000.0),
        ScheduledRequest("interactive", "x", 20, 16, 0.0, priority=10, kv_bytes=0, enqueued_at=0.1, slo_ms=2000.0),
    ]
    picked = select_batch(q, "slo_aware", max_batch_size=1, now=0.2)
    assert [r.request_id for r in picked] == ["interactive"]
