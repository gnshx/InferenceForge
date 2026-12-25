#!/usr/bin/env python3
"""Matched apples-to-apples Static vs Continuous Batching benchmark on the same GPU & workload.

Shares a single loaded PyTorch/PEFT model between:
  - TransformersBackend (static left-padded model.generate batching via SchedulerEngine)
  - TransformersStepwiseBackend (continuous DynamicCache prefill/decode via ContinuousBatchingEngine)
so there is zero model-reload or weight-dtype discrepancy. Records nvidia-smi telemetry
(temp, power, clock) before/after every run plus per-request traces.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

from benchmarks.continuous_gpu_bench import build_workload, percentile, run_continuous_trial, sample_gpu_telemetry
from inferenceforge.backends.continuous import TransformersStepwiseBackend
from inferenceforge.backends.transformers import TransformersBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.engine import SchedulerEngine


async def run_static_trial(
    static_be: TransformersBackend,
    policy: str,
    workload: list[dict],
    batch_size: int,
    trial: int,
) -> dict:
    gpu_before = sample_gpu_telemetry()
    kv_cfg = static_be.get_kv_config()
    settings = Settings(
        engine_mode="static",
        scheduler_policy=policy,
        max_batch_size=batch_size,
        batch_window_ms=15.0,
        max_input_tokens=512,
        max_output_tokens=256,
        kv_budget_bytes=4 * 1024 * 1024 * 1024,
        num_layers=kv_cfg["num_layers"],
        num_kv_heads=kv_cfg["num_kv_heads"],
        head_dim=kv_cfg["head_dim"],
        kv_bytes_per_elem=kv_cfg["bytes_per_element"],
    )
    engine = SchedulerEngine(static_be, settings)
    engine.start()

    traces = []
    t_start = time.perf_counter()

    async def send(item: dict):
        if item["arrival_delay_ms"] > 0:
            await asyncio.sleep(item["arrival_delay_ms"] / 1000.0)
        t0 = time.perf_counter()
        req, code, err = await engine.submit(
            prompt=item["prompt"],
            max_tokens=item["max_tokens"],
            priority=item["priority"],
            slo_ms=item["slo_ms"],
        )
        assert code == 200 and req is not None, f"submit failed: {code} {err}"
        res = await req.future
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        queue_ms = ((req.started_at - req.enqueued_at) * 1000.0) if req.started_at else 0.0
        traces.append(
            {
                "idx": item["idx"],
                "priority": item["priority"],
                "is_long": item["is_long"],
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "queue_ms": round(queue_ms, 2),
                "ttft_ms": None,  # non-streaming static batching has no true first-token measurement
                "tpot_ms": None,
                "e2e_ms": round(e2e_ms, 2),
                "slo_ms": item["slo_ms"],
                "slo_met": e2e_ms <= item["slo_ms"],
                "finish_reason": res.finish_reason,
            }
        )

    await asyncio.gather(*(send(it) for it in workload))
    wall_s = time.perf_counter() - t_start
    await engine.stop()
    gpu_after = sample_gpu_telemetry()

    e2es = [t["e2e_ms"] for t in traces]
    inter_e2es = [t["e2e_ms"] for t in traces if t["priority"] >= 10]
    total_out = sum(t["completion_tokens"] for t in traces)
    slo_met = sum(1 for t in traces if t["slo_met"])
    return {
        "trial": trial,
        "engine_mode": "static",
        "policy": policy,
        "is_mock": False,
        "model": static_be.model_id,
        "batch_size": batch_size,
        "completed": len(traces),
        "total_output_tokens": total_out,
        "wall_sec": round(wall_s, 3),
        "throughput_rps": round(len(traces) / max(wall_s, 1e-6), 3),
        "output_tokens_per_sec": round(total_out / max(wall_s, 1e-6), 2),
        "slo_goodput_pct": round(100.0 * slo_met / max(1, len(traces)), 1),
        "e2e_p50_ms": percentile(e2es, 50),
        "e2e_p95_ms": percentile(e2es, 95),
        "interactive_e2e_p95_ms": percentile(inter_e2es, 95),
        "active_kv_bytes_after": engine.admission.active_kv_bytes,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "traces": sorted(traces, key=lambda x: x["idx"]),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--num-requests", type=int, default=8)
    ap.add_argument("--short-max", type=int, default=20)
    ap.add_argument("--long-max", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    # Load model once, wrap the exact same weights & tokenizer in both backends
    cont_be = TransformersStepwiseBackend(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    static_be = object.__new__(TransformersBackend)
    static_be._model_id = cont_be._model_id
    static_be._torch = cont_be._torch
    static_be._tokenizer = cont_be._tokenizer
    static_be._tokenizer.padding_side = "left"
    static_be._model = cont_be._model
    static_be._load_in_4bit = args.load_in_4bit

    workload = build_workload(args.num_requests, seed=args.seed, short_max=args.short_max, long_max=args.long_max)
    # Warm up both paths
    _ = await run_static_trial(static_be, "fifo", workload[:2], args.batch_size, -1)
    _ = await run_continuous_trial(cont_be, "fifo", workload[:2], args.batch_size, -1)

    configs = [
        ("static", "fifo"),
        ("static", "slo_aware"),
        ("continuous", "fifo"),
        ("continuous", "slo_aware"),
    ]
    rng = random.Random(args.seed)
    runs = []
    orders = []
    for t in range(args.trials):
        order = list(configs)
        rng.shuffle(order)
        orders.append([f"{m}:{p}" for m, p in order])
        print(f"\n=== Trial {t + 1}/{args.trials} order={orders[-1]} ===", flush=True)
        for mode, policy in order:
            if mode == "static":
                res = await run_static_trial(static_be, policy, workload, args.batch_size, t)
            else:
                res = await run_continuous_trial(cont_be, policy, workload, args.batch_size, t)
            runs.append(res)
            print(
                f"  [{mode:10s}:{policy:10s}] wall={res['wall_sec']:5.2f}s tok={res['total_output_tokens']} "
                f"tok/s={res['output_tokens_per_sec']:5.2f} int_e2e_p95={res['interactive_e2e_p95_ms']:7.1f}ms "
                f"T={res['gpu_after'].get('temp_c')}C P={res['gpu_after'].get('power_w')}W",
                flush=True,
            )

    agg = {}
    for mode, policy in configs:
        key = f"{mode}:{policy}"
        items = [r for r in runs if r["engine_mode"] == mode and r["policy"] == policy]
        agg[key] = {
            "trials": len(items),
            "wall_sec_mean": round(statistics.mean(x["wall_sec"] for x in items), 3),
            "wall_sec_stdev": round(statistics.stdev(x["wall_sec"] for x in items), 3) if len(items) > 1 else 0.0,
            "tok_per_sec_mean": round(statistics.mean(x["output_tokens_per_sec"] for x in items), 2),
            "tok_per_sec_stdev": round(statistics.stdev(x["output_tokens_per_sec"] for x in items), 2) if len(items) > 1 else 0.0,
            "e2e_p95_ms_mean": round(statistics.mean(x["e2e_p95_ms"] for x in items), 2),
            "interactive_e2e_p95_ms_mean": round(statistics.mean(x["interactive_e2e_p95_ms"] for x in items), 2),
            "slo_goodput_pct_mean": round(statistics.mean(x["slo_goodput_pct"] for x in items), 1),
            "max_temp_c": max((x["gpu_after"].get("temp_c", 0.0) for x in items), default=0.0),
        }

    out = {
        "is_mock": False,
        "model": cont_be.model_id,
        "load_in_4bit": args.load_in_4bit,
        "batch_size": args.batch_size,
        "trials": args.trials,
        "num_requests_per_trial": args.num_requests,
        "randomized_orders": orders,
        "aggregate": agg,
        "runs": runs,
    }
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== AGGREGATE ===\n" + json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
