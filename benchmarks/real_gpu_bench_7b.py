#!/usr/bin/env python3
"""Real neural GPU benchmark for InferenceForge using Qwen2.5-7B-Instruct (4-bit NF4).

Loads Qwen/Qwen2.5-7B-Instruct + local CodePulse v2 LoRA adapter in 4-bit NF4 on CUDA
and compares FIFO, length_aware, and priority scheduling policies on a realistic mixed
CodePulse workload (short Roadmap topic-selector requests vs longer AI Coach JSON requests).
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

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "/home/user/codepulse-ai-coach/adapters/qwen25_7b_v2"


def build_codepulse_workload(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    roadmap_prompts = [
        "CodePulse Roadmap: User rating 1100, weak in greedy and binary search. Return 3 short next-topic titles as JSON.",
        "CodePulse Roadmap: User rating 1350, weak in graphs and BFS/DFS. Return 3 short next-topic titles as JSON.",
        "CodePulse Roadmap: User rating 1200, weak in prefix sums and two pointers. Return 3 short next-topic titles as JSON.",
        "CodePulse Roadmap: User rating 1450, weak in DP on arrays and bitmasks. Return 3 short next-topic titles as JSON.",
    ]
    coach_prompts = [
        (
            "CodePulse AI Coach: Rating 1280, weak topics: dynamic programming (38% AC), "
            "graphs (45% AC). Give a concise 2-week coaching plan in JSON with keys: "
            "week1_focus, week2_focus, pitfalls, and prerequisites."
        ),
        (
            "CodePulse AI Coach: Rating 1420, weak topics: shortest paths (40% AC), "
            "segment trees (25% AC). Give a concise 2-week coaching plan in JSON with keys: "
            "week1_focus, week2_focus, pitfalls, and prerequisites."
        ),
    ]
    items = []
    for i in range(8):
        is_long = i in (1, 5)
        prompt = rng.choice(coach_prompts if is_long else roadmap_prompts)
        max_tokens = 160 if is_long else 48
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
        max_output_tokens=256,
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
        req, code, err = await engine.submit(
            prompt=item["prompt"],
            max_tokens=item["max_tokens"],
            priority=item["priority"],
        )
        assert code == 200 and req is not None, f"submit failed: code={code}, err={err}"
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
        "quantization": "4bit-nf4",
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
    print(f"Loading real 4-bit NF4 backend: {BASE_MODEL} + {ADAPTER}", flush=True)
    backend = TransformersBackend(model_id=BASE_MODEL, adapter_path=ADAPTER, load_in_4bit=True)
    # Warm-up
    _ = await run_policy(backend, "fifo", build_codepulse_workload(seed=1)[:2], batch_size=2)
    print("Warm-up complete.", flush=True)

    workload = build_codepulse_workload(seed=42)
    results = []
    for policy in ["fifo", "length_aware", "priority"]:
        print(f"\n=== Running {policy} ===", flush=True)
        res = await run_policy(backend, policy, workload, batch_size=2)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rtx3060_real_7b_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
