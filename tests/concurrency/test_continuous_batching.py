from __future__ import annotations

from inferenceforge.memory.kv_manager import KVOwnershipManager
from inferenceforge.scheduler.continuous_batching import ContinuousBatchingSimulator, SimRequest


def test_kv_ownership_budget_and_idempotent_release():
    kv = KVOwnershipManager(budget_bytes=100, bytes_per_token=10)
    assert kv.allocate("r1", 6) is True
    assert kv.active_bytes == 60
    assert kv.allocate("r2", 6) is False  # exceeds budget
    assert kv.allocate("r2", 4) is True
    assert kv.active_bytes == 100
    assert kv.grow("r1", 1) is False
    assert kv.release("r1") == 60
    assert kv.release("r1") == 0  # idempotent
    assert kv.active_bytes == 40
    assert kv.release("r2") == 40
    assert kv.active_bytes == 0


def test_continuous_batching_admits_between_decodes_and_releases_kv():
    sim = ContinuousBatchingSimulator(policy="slo_aware", max_active_sequences=2, token_budget_per_step=128)
    reqs = [
        SimRequest("r1", arrival_step=0, prompt_tokens=16, output_tokens=6, priority=10, slo_e2e_steps=20),
        SimRequest("r2", arrival_step=0, prompt_tokens=16, output_tokens=4, priority=0, slo_e2e_steps=30),
        SimRequest("r3", arrival_step=2, prompt_tokens=16, output_tokens=4, priority=10, slo_e2e_steps=20),
    ]
    summary = sim.run_all(reqs)
    assert summary["completed"] == 3
    assert summary["active_kv_bytes_after"] == 0
    assert summary["admissions_between_decodes"] >= 1


def test_continuous_batching_cancel_releases_kv():
    sim = ContinuousBatchingSimulator(policy="fifo", max_active_sequences=2, token_budget_per_step=128)
    sim.enqueue(SimRequest("r1", arrival_step=0, prompt_tokens=16, output_tokens=10))
    sim.step()
    assert sim.kv.active_bytes > 0
    assert sim.cancel("r1") is True
    assert sim.cancel("r1") is False
    assert sim.kv.active_bytes == 0


def test_continuous_batching_rejects_invalid_duplicate_and_oversized():
    import pytest

    sim = ContinuousBatchingSimulator(kv_budget_tokens=16, bytes_per_token=10)
    with pytest.raises(ValueError, match="Invalid token counts"):
        sim.enqueue(SimRequest("bad1", arrival_step=0, prompt_tokens=0, output_tokens=4))
    with pytest.raises(ValueError, match="Invalid token counts"):
        sim.enqueue(SimRequest("bad2", arrival_step=0, prompt_tokens=4, output_tokens=0))
    with pytest.raises(ValueError, match="exceeds entire KV budget"):
        sim.enqueue(SimRequest("huge", arrival_step=0, prompt_tokens=20, output_tokens=1))

    sim.enqueue(SimRequest("dup", arrival_step=0, prompt_tokens=4, output_tokens=2))
    with pytest.raises(ValueError, match="Duplicate request_id"):
        sim.enqueue(SimRequest("dup", arrival_step=0, prompt_tokens=4, output_tokens=2))


def test_continuous_batching_kv_full_defers_and_detects_stall():
    # Two sequences fill 100% of KV budget (10 tokens each = 20 tokens). Neither can grow 1 token.
    sim = ContinuousBatchingSimulator(
        policy="fifo", max_active_sequences=2, token_budget_per_step=128, kv_budget_tokens=20, bytes_per_token=10
    )
    reqs = [
        SimRequest("r1", arrival_step=0, prompt_tokens=10, output_tokens=2),
        SimRequest("r2", arrival_step=0, prompt_tokens=10, output_tokens=2),
    ]
    summary = sim.run_all(reqs)
    assert summary["stalled"] is True
    assert summary["completed"] == 0
    assert all(r.decoded_tokens == 0 for r in reqs)
    assert summary["peak_kv_bytes"] == 200
