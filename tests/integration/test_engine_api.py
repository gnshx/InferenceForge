import asyncio
from inferenceforge.backends.mock import MockBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.engine import SchedulerEngine


async def test_engine_handles_concurrent_requests_and_backpressure():
    settings = Settings(max_pending_requests=8, max_batch_size=4, batch_window_ms=5.0, kv_budget_bytes=10**12)
    engine = SchedulerEngine(MockBackend(per_token_delay_ms=0.2), settings)
    engine.start()
    try:
        tasks = []
        rejected = 0
        for i in range(20):
            req, code, _ = await engine.submit(f"prompt {i}", max_tokens=8)
            if code == 200 and req is not None:
                tasks.append(req.future)
            else:
                rejected += 1
        results = await asyncio.gather(*tasks)
        assert len(results) + rejected == 20
        assert engine.total_completed == len(results)
        assert engine.admission.active_kv_bytes == 0
    finally:
        await engine.stop()


async def test_cancel_queued_request():
    settings = Settings(max_pending_requests=10, max_batch_size=1, batch_window_ms=100.0, kv_budget_bytes=10**12)
    engine = SchedulerEngine(MockBackend(per_token_delay_ms=0.0), settings)
    engine.start()
    try:
        req, code, _ = await engine.submit("cancel me", max_tokens=8)
        assert code == 200 and req is not None
        ok = await engine.cancel(req.request_id)
        assert ok is True
        assert req.future.cancelled() is True
        assert engine.total_cancelled == 1
        assert engine.admission.active_kv_bytes == 0
    finally:
        await engine.stop()
