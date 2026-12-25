from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from inferenceforge.api.app import create_app
from inferenceforge.backends.continuous import MockStepwiseBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.continuous_engine import ContinuousBatchingEngine


def test_continuous_engine_dynamic_admission_and_zero_kv_leak():
    async def _run():
        backend = MockStepwiseBackend(prefill_delay_ms=1.0, decode_delay_ms=5.0)
        settings = Settings(
            engine_mode="continuous",
            scheduler_policy="slo_aware",
            max_batch_size=4,
            max_step_tokens=256,
            kv_budget_bytes=10**9,
        )
        engine = ContinuousBatchingEngine(backend, settings)
        engine.start()
        try:
            r1, c1, _ = await engine.submit("alpha beta", max_tokens=8, priority=0, slo_ms=5000)
            r2, c2, _ = await engine.submit("gamma delta", max_tokens=6, priority=0, slo_ms=5000)
            assert c1 == 200 and c2 == 200 and r1 is not None and r2 is not None
            await asyncio.sleep(0.012)
            # r3 arrives while r1 and r2 are mid-decode -> joins between decode steps!
            r3, c3, _ = await engine.submit("urgent short", max_tokens=3, priority=10, slo_ms=500)
            assert c3 == 200 and r3 is not None

            res1, res2, res3 = await asyncio.gather(r1.future, r2.future, r3.future)
            assert res1.completion_tokens == 8
            assert res2.completion_tokens == 6
            assert res3.completion_tokens == 3
            assert res3.ttft_ms is not None and res3.tpot_ms is not None
            assert engine.admissions_between_decodes >= 1
            assert backend.max_decode_batch_seen >= 2
            assert engine.kv.active_bytes == 0
            assert len(backend.released_ids) == 3
        finally:
            await engine.stop()

    asyncio.run(_run())


def test_continuous_engine_cancellation_and_timeout_release_kv():
    async def _run():
        backend = MockStepwiseBackend(prefill_delay_ms=1.0, decode_delay_ms=20.0)
        settings = Settings(
            engine_mode="continuous",
            scheduler_policy="priority",
            max_batch_size=2,
            kv_budget_bytes=10**9,
        )
        engine = ContinuousBatchingEngine(backend, settings)
        engine.start()
        try:
            rc, _, _ = await engine.submit("cancel target", max_tokens=20)
            rt, _, _ = await engine.submit("timeout target", max_tokens=20, timeout_sec=0.06)
            assert rc is not None and rt is not None
            await asyncio.sleep(0.025)
            assert await engine.cancel(rc.request_id) is True
            assert await engine.cancel(rc.request_id) is False  # idempotent
            with pytest.raises(TimeoutError):
                await rt.future
            await asyncio.sleep(0.08)
            assert engine.total_cancelled == 1
            assert engine.total_timed_out == 1
            assert engine.kv.active_bytes == 0
            assert len(backend.released_ids) == 2
        finally:
            await engine.stop()

    asyncio.run(_run())


def test_continuous_engine_memory_pressure_breaks_deadlock():
    async def _run():
        backend = MockStepwiseBackend(prefill_delay_ms=0.0, decode_delay_ms=2.0)
        # Configure tiny KV geometry: 1 layer, 1 kv head, dim 1, fp16 => 2 * 1 * 1 * 1 * 2 = 4 bytes/tok
        # Budget 40 bytes => 10 tokens total. Two prompts of 4 tokens + 1 initial token = 10 tokens.
        # Neither can grow without evicting the lower-priority sequence!
        settings = Settings(
            engine_mode="continuous",
            scheduler_policy="priority",
            max_batch_size=2,
            num_layers=1,
            num_kv_heads=1,
            head_dim=1,
            kv_bytes_per_elem=2,
            kv_safety_margin=1.0,
            kv_budget_bytes=40,  # 4 bytes/tok (K+V) => 10 tokens total
        )
        engine = ContinuousBatchingEngine(backend, settings)
        low, _, _ = await engine.submit("a b c d", max_tokens=3, priority=0)
        high, _, _ = await engine.submit("e f g h", max_tokens=3, priority=10)
        engine.start()
        try:
            assert low is not None and high is not None
            # High-priority must complete while low-priority is cleanly evicted under memory pressure
            res_high = await asyncio.wait_for(high.future, timeout=2.0)
            assert res_high.completion_tokens == 3
            with pytest.raises(RuntimeError, match="KV-cache budget exhausted"):
                await low.future
            assert engine.kv.active_bytes == 0
            assert engine.total_completed == 1
            assert engine.total_failed == 1
        finally:
            await engine.stop()

    asyncio.run(_run())


def test_continuous_engine_fastapi_sse_streaming():
    settings = Settings(
        engine_mode="continuous",
        scheduler_policy="slo_aware",
        backend="mock",
    )
    app = create_app(settings=settings, backend=MockStepwiseBackend(decode_delay_ms=1.0))
    with TestClient(app) as client:
        assert client.get("/readyz").json()["engine_mode"] == "continuous"
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mock-continuous-model",
                "messages": [{"role": "user", "content": "explain kv cache"}],
                "max_tokens": 5,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert "chat.completion.chunk" in body
            assert "t1" in body and "t5" in body
            assert "ttft_ms" in body
            assert "data: [DONE]" in body

        status = client.get("/v1/scheduler/status").json()
        assert status["engine_mode"] == "continuous"
        assert status["total_completed"] == 1
        assert status["active_kv_bytes"] == 0


def test_continuous_engine_rejects_prompt_exceeding_max_step_tokens():
    async def _run():
        settings = Settings(
            engine_mode="continuous",
            max_input_tokens=64,
            max_step_tokens=3,
            kv_budget_bytes=10**9,
        )
        engine = ContinuousBatchingEngine(MockStepwiseBackend(), settings)
        engine.start()
        try:
            req, code, reason = await engine.submit("one two three four five", max_tokens=4)
            assert req is None
            assert code == 400
            assert "max_step_tokens" in reason
            assert engine.total_rejected == 1
            assert engine.total_prefills == 0
            assert engine.total_timed_out == 0
        finally:
            await engine.stop()

    asyncio.run(_run())


def test_settings_validation_rejects_invalid_budgets_and_modes():
    for kwargs in [
        {"max_batch_size": 0},
        {"max_step_tokens": -1},
        {"max_pending_requests": 0},
        {"kv_budget_bytes": 0},
        {"kv_safety_margin": 0.9},
        {"batch_window_ms": -1.0},
        {"request_timeout_sec": 0.0},
        {"scheduler_policy": "invalid"},
        {"engine_mode": "invalid"},
        {"backend": "invalid"},
    ]:
        with pytest.raises(ValueError):
            Settings(**kwargs)

