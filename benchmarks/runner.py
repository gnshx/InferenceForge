#!/usr/bin/env python3
"""Reproducible scheduler benchmark runner for InferenceForge.

Note: When run with MockBackend, results measure scheduler/queue/batching behavior
ONLY and are explicitly labeled `is_mock=True`. Real neural inference benchmarks
use `--backend transformers`.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from pathlib import Path

from inferenceforge.backends.mock import MockBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.engine import SchedulerEngine


def build_workload(n: int = 40, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        is_long = rng.random() < 0.25
        prompt_words = rng.randint(60, 120) if is_long else rng.randint(4, 14)
        max_tokens = rng.randint(48, 96) if is_long else rng.randint(8, 16)
        priority = 10 if (not is_long and rng.random() < 0.5) else 0
        items.append({
            "idx": i,
            "prompt": " ".join(["token"] * prompt_words),
            "max_tokens": max_tokens,
            "priority": priority,
        })
    return items


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[k], 2)


async def run_policy(policy: str, workload: list[dict], batch_size: int = 4) -> dict:
    settings = Settings(
        scheduler_policy=policy,
        max_batch_size=batch_size,
        max_pending_requests=128,
        batch_window_ms=5.0,
        kv_budget_bytes=10**12,
    )
    backend = MockBackend(model_id="mock-bench", per_token_delay_ms=0.25)
    engine = SchedulerEngine(backend, settings)
    engine.start()

    latencies_ms: list[float] = []
    interactive_lats_ms: list[float] = []
    rejected = 0
    t_start = time.perf_counter()

    async def send(item: dict):
        nonlocal rejected
        t0 = time.perf_counter()
        req, code, _ = await engine.submit(
            prompt=item["prompt"],
            max_tokens=item["max_tokens"],
            priority=item["priority"],
        )
        if code != 200 or req is None:
            rejected += 1
            return
        await req.future
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        if item["priority"] >= 10:
            interactive_lats_ms.append(dt_ms)

    await asyncio.gather(*(send(it) for it in workload))
    wall_s = time.perf_counter() - t_start
    await engine.stop()

    return {
        "policy": policy,
        "is_mock": True,
        "batch_size": batch_size,
        "total_requests": len(workload),
        "completed": engine.total_completed,
        "rejected": rejected,
        "wall_sec": round(wall_s, 3),
        "throughput_rps": round(engine.total_completed / max(wall_s, 1e-6), 2),
        "e2e_p50_ms": percentile(latencies_ms, 50),
        "e2e_p95_ms": percentile(latencies_ms, 95),
        "e2e_p99_ms": percentile(latencies_ms, 99),
        "interactive_p95_ms": percentile(interactive_lats_ms, 95),
        "mean_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
    }


async def main() -> None:
    workload = build_workload(n=40, seed=42)
    results = []
    for policy in ["fifo", "length_aware", "priority"]:
        res = await run_policy(policy, workload, batch_size=4)
        results.append(res)
        print(json.dumps(res))

    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scheduler_mock_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
