import time
from inferenceforge.admission.controller import AdmissionController, estimate_kv_cache_bytes
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.policies import ScheduledRequest, select_batch


def _make_req(rid: str, inp: int, out: int, prio: int = 0, enq: float = 0.0) -> ScheduledRequest:
    return ScheduledRequest(
        request_id=rid,
        prompt="x",
        input_tokens=inp,
        max_tokens=out,
        temperature=0.0,
        priority=prio,
        kv_bytes=0,
        enqueued_at=enq,
        future=None,  # type: ignore[arg-type]
    )


def test_kv_cache_estimator():
    # 24 layers, 8 kv heads, 128 head_dim, 1024 tokens, FP16 (2 bytes) = 96 MiB per sequence
    b = estimate_kv_cache_bytes(1024, 24, 8, 128, 2)
    assert b == 2 * 24 * 8 * 128 * 1024 * 2


def test_admission_control_limits():
    s = Settings(max_pending_requests=2, max_input_tokens=100, max_output_tokens=50, kv_budget_bytes=10**12)
    ac = AdmissionController(s)
    assert ac.check(0, 10, 10)[0] is True
    assert ac.check(2, 10, 10)[:2] == (False, 429)
    assert ac.check(0, 200, 10)[:2] == (False, 400)
    assert ac.check(0, 10, 60)[:2] == (False, 400)


def test_fifo_length_aware_priority_policies():
    q = [
        _make_req("r1", 10, 10, prio=0, enq=0.0),
        _make_req("r2", 400, 100, prio=0, enq=1.0),
        _make_req("r3", 12, 10, prio=0, enq=2.0),
        _make_req("r4", 50, 10, prio=10, enq=3.0),
    ]
    assert [r.request_id for r in select_batch(q, "fifo", 2)] == ["r1", "r2"]
    assert [r.request_id for r in select_batch(q, "length_aware", 2)] == ["r1", "r3"]
    assert select_batch(q, "priority", 2, aging_rate_per_sec=0.5, now=4.0)[0].request_id == "r4"
    # Aging protects old low-priority request against a newly arrived high-priority request
    q[-1].enqueued_at = 98.0
    assert select_batch(q, "priority", 2, aging_rate_per_sec=1.0, now=100.0)[0].request_id == "r1"
