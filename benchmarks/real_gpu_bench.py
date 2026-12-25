#!/usr/bin/env python3
"""Real neural GPU benchmark for InferenceForge using TransformersBackend.

Loads Qwen/Qwen2.5-3B-Instruct + optional local LoRA adapter on CUDA and compares
FIFO, length_aware, and priority scheduling policies on identical mixed-length prompts.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from pathlib import Path

from inferenceforge.backends.transformers import TransformersBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.engine import SchedulerEngine

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER = "/home/user/codepulse-ai-coach/adapters/qwen25-3b-codepulse-coach-v2-lora"


def build_real_workload(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    short_prompts = [
        "Explain binary search in one sentence.",
        "What is the time complexity of merge sort?",
        "Name two graph traversal algorithms.",
        "What is a hash collision?",
    ]
    long_prompts = [
        "Explain dynamic programming, state definition, overlapping subproblems, optimal substructure, and memoization vs tabulation with a concise example in competitive programming.",
        "Explain Dijkstra's shortest path algorithm, why negative weights break it, how stale priority queue entries are skipped, and its time complexity with a binary heap.",
    ]
    items = []
    for i in range(8):
        is_long = i in (1, 5)
        prompt = rng.choice(long_prompts if is_long else short_prompts)
        max_tokens = 96 if is_long else 24
        priority = 10 if (not is_long and i % 2 == 0) else 0
        items.append({"idx": i, "prompt": prompt, "max_tokens": max_tokens, "priority": priority})
    return items


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[k], 2)


async def run_policy(backend: TransformersBackend, policy: str, workload: list[dict], batch_size: int = 2) -> dict:
    settings = Settings(
        scheduler_policy=policy,
        max_batch_size=batch_size,
        max_pending_requests=32,
        batch_window_ms=15.0,
        kv_budget_bytes=8 * 1024 * 1024 * 1024,
    )
    engine = SchedulerEngine(backend, settings)
    engine.start()

    lats: list[float] = []
    interactive_lats: list[float] = []
    total_out_tokens = 0
    t_start = time.perf_counter()

    async def send(item: dict):
        nonlocal total_out_tokens
        t0 = time.perf_counter()
        req, code, _ = await engine.submit(
            prompt=item["prompt"],
            max_tokens=item["max_tokens"],
            priority=item["priority"],
        )
        assert code == 200 and req is not None
        res = await req.future
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lats.append(dt_ms)
        total_out_tokens += res.completion_tokens
        if item["priority"] >= 10:
            interactive_lats.append(dt_ms)

    await asyncio.gather(*(send(it) for it in workload))
    wall_s = time.perf_counter() - t_start
    await engine.stop()

    return {
        "policy": policy,
        "is_mock": False,
        "model": backend.model_id,
        "batch_size": batch_size,
        "completed": engine.total_completed,
        "total_output_tokens": total_out_tokens,
        "wall_sec": round(wall_s, 2),
        "throughput_rps": round(engine.total_completed / max(wall_s, 1e-6), 3),
        "output_tokens_per_sec": round(total_out_tokens / max(wall_s, 1e-6), 2),
        "e2e_p50_ms": percentile(lats, 50),
        "e2e_p95_ms": percentile(lats, 95),
        "interactive_p95_ms": percentile(interactive_lats, 95),
        "mean_ms": round(statistics.mean(lats), 2),
    }


async def main() -> None:
    print(f"Loading real backend: {BASE_MODEL} + {ADAPTER}", flush=True)
    backend = TransformersBackend(model_id=BASE_MODEL, adapter_path=ADAPTER)
    # Warm-up
    _ = await run_policy(backend, "fifo", build_real_workload(seed=1)[:2], batch_size=2)
    print("Warm-up complete.", flush=True)

    workload = build_real_workload(seed=42)
    results = []
    for policy in ["fifo", "length_aware", "priority"]:
        print(f"\n=== Running {policy} ===", flush=True)
        res = await run_policy(backend, policy, workload, batch_size=2)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rtx3060_real_3b_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSAVED benchmarks/results/rtx3060_real_3b_summary.json", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
