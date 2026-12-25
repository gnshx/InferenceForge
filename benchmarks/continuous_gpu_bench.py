#!/usr/bin/env python3
"""Reproducible GPU benchmark & correctness verifier for InferenceForge.

Features:
  1. Verifies TransformersStepwiseBackend greedy (temperature=0) output against
     HuggingFace model.generate() for heterogeneous-length continuous batching (B=2).
  2. Runs repeated trials (default: 5) with randomized policy execution order and
     identical mixed arrival schedules across:
       - policies: fifo, length_aware, priority, slo_aware
       - modes: static, continuous (using a single loaded model to avoid reload drift)
  3. Logs nvidia-smi telemetry (temp, fan, power, clock, VRAM) before & after every run
     plus per-request traces (queue_ms, ttft_ms, tpot_ms, e2e_ms, slo_met).
  4. Never hardcodes local adapter paths — pass --model-id and optional --adapter-path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from inferenceforge.backends.base import GenerationRequest
from inferenceforge.backends.continuous import TransformersStepwiseBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.continuous_engine import ContinuousBatchingEngine


def sample_gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,fan.speed,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "name": parts[0],
            "temp_c": float(parts[1]),
            "fan_pct": float(parts[2]) if parts[2] not in ("[N/A]", "") else None,
            "power_w": float(parts[3]),
            "clock_mhz": float(parts[4]),
            "mem_used_mib": float(parts[5]),
            "mem_total_mib": float(parts[6]),
            "util_pct": float(parts[7]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[k], 2)


def build_workload(num_requests: int = 8, seed: int = 42, short_max: int = 20, long_max: int = 64) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    short_prompts = [
        "CodePulse Roadmap: Rating 1100, weak in binary search. List 2 next topics concisely.",
        "CodePulse Roadmap: Rating 1300, weak in BFS and DFS. List 2 next topics concisely.",
        "CodePulse Roadmap: Rating 1200, weak in greedy algorithms. List 2 next topics concisely.",
        "CodePulse Roadmap: Rating 1400, weak in prefix sums. List 2 next topics concisely.",
    ]
    long_prompts = [
        (
            "CodePulse AI Coach: User rating 1280, weak in dynamic programming (38% AC) and "
            "graphs (45% AC). Provide a concise 2-week study plan covering prerequisites, "
            "daily practice focus, and common pitfalls to avoid."
        ),
        (
            "CodePulse AI Coach: User rating 1420, weak in Dijkstra shortest paths (40% AC) and "
            "segment trees (25% AC). Provide a concise 2-week study plan covering prerequisites, "
            "daily practice focus, and common pitfalls to avoid."
        ),
    ]
    items: list[dict[str, Any]] = []
    for i in range(num_requests):
        is_long = (i % 4 == 1)
        prompt = rng.choice(long_prompts if is_long else short_prompts)
        max_tokens = long_max if is_long else short_max
        priority = 10 if (not is_long and i % 2 == 0) else 0
        slo_ms = 8000.0 if priority >= 10 else 40000.0
        # Slight staggered arrivals so continuous batching admits requests mid-decode
        arrival_delay_ms = i * 50.0
        items.append(
            {
                "idx": i,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "priority": priority,
                "slo_ms": slo_ms,
                "arrival_delay_ms": arrival_delay_ms,
                "is_long": is_long,
            }
        )
    return items


def verify_greedy_equivalence(backend: TransformersStepwiseBackend, max_new_tokens: int = 16) -> dict[str, Any]:
    """Compare heterogeneous B=2 continuous batching decode against HF model.generate()."""
    import torch

    prompts = [
        "Binary search works on sorted arrays by",
        (
            "In competitive programming, dynamic programming solves problems with overlapping "
            "subproblems and optimal substructure. Memoization works top-down while tabulation"
        ),
    ]
    tok = backend._tokenizer
    model = backend._model
    dev = backend._input_device()

    # 1. Reference single-sequence greedy model.generate()
    ref_ids: list[list[int]] = []
    for p in prompts:
        enc = tok(p, return_tensors="pt").to(dev)
        p_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        ids = out[0][p_len:].tolist()
        # Trim at first EOS
        trimmed = []
        for tid in ids:
            trimmed.append(tid)
            if tok.eos_token_id is not None and tid == tok.eos_token_id:
                break
        ref_ids.append(trimmed)

    # 2. Continuous batching: prefill seq0, decode 1 step, dynamically admit seq1, finish both
    s0, o0 = backend.prefill(GenerationRequest("v0", prompts[0], max_new_tokens, 0.0))
    active = [s0] if not o0.finished else []
    if active:
        backend.decode_step(active)
        active = [s for s in active if not s.finished]
    s1, o1 = backend.prefill(GenerationRequest("v1", prompts[1], max_new_tokens, 0.0))
    if not o1.finished:
        active.append(s1)
    while active:
        backend.decode_step(active)
        active = [s for s in active if not s.finished]

    cb_ids = [s0.decoded_ids, s1.decoded_ids]
    backend.release(s0)
    backend.release(s1)

    checks = []
    for i, (r, c) in enumerate(zip(ref_ids, cb_ids)):
        prefix_match = 0
        for a, b in zip(r, c):
            if a == b:
                prefix_match += 1
            else:
                break
        checks.append(
            {
                "seq": i,
                "prompt_len": len(tok(prompts[i])["input_ids"]),
                "exact_match": r == c,
                "ref_len": len(r),
                "cb_len": len(c),
                "matching_prefix_tokens": prefix_match,
                "ref_text": tok.decode(r, skip_special_tokens=True),
                "cb_text": tok.decode(c, skip_special_tokens=True),
            }
        )
    return {
        "all_exact_match": all(x["exact_match"] for x in checks),
        "sequences": checks,
    }


async def run_continuous_trial(
    backend: TransformersStepwiseBackend,
    policy: str,
    workload: list[dict[str, Any]],
    batch_size: int,
    trial: int,
) -> dict[str, Any]:
    gpu_before = sample_gpu_telemetry()
    kv_cfg = backend.get_kv_config()
    settings = Settings(
        engine_mode="continuous",
        scheduler_policy=policy,
        max_batch_size=batch_size,
        max_step_tokens=1024,
        max_input_tokens=512,
        max_output_tokens=256,
        kv_budget_bytes=4 * 1024 * 1024 * 1024,
        num_layers=kv_cfg["num_layers"],
        num_kv_heads=kv_cfg["num_kv_heads"],
        head_dim=kv_cfg["head_dim"],
        kv_bytes_per_elem=kv_cfg["bytes_per_element"],
    )
    engine = ContinuousBatchingEngine(backend, settings)
    engine.start()

    traces: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    async def send(item: dict[str, Any]):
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
                "ttft_ms": res.ttft_ms,
                "tpot_ms": res.tpot_ms,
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
    ttfts = [t["ttft_ms"] for t in traces if t["ttft_ms"] is not None]
    tpots = [t["tpot_ms"] for t in traces if t["tpot_ms"] is not None]
    inter_e2es = [t["e2e_ms"] for t in traces if t["priority"] >= 10]
    inter_ttfts = [t["ttft_ms"] for t in traces if t["priority"] >= 10 and t["ttft_ms"] is not None]
    total_out = sum(t["completion_tokens"] for t in traces)
    slo_met = sum(1 for t in traces if t["slo_met"])

    return {
        "trial": trial,
        "engine_mode": "continuous",
        "policy": policy,
        "is_mock": False,
        "model": backend.model_id,
        "batch_size": batch_size,
        "completed": len(traces),
        "total_output_tokens": total_out,
        "wall_sec": round(wall_s, 3),
        "throughput_rps": round(len(traces) / max(wall_s, 1e-6), 3),
        "output_tokens_per_sec": round(total_out / max(wall_s, 1e-6), 2),
        "slo_goodput_pct": round(100.0 * slo_met / max(1, len(traces)), 1),
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "interactive_ttft_p95_ms": percentile(inter_ttfts, 95),
        "tpot_p50_ms": percentile(tpots, 50),
        "e2e_p50_ms": percentile(e2es, 50),
        "e2e_p95_ms": percentile(e2es, 95),
        "e2e_p99_ms": percentile(e2es, 99),
        "interactive_e2e_p95_ms": percentile(inter_e2es, 95),
        "admissions_between_decodes": engine.admissions_between_decodes,
        "total_prefills": engine.total_prefills,
        "total_decode_steps": engine.total_decode_steps,
        "active_kv_bytes_after": engine.kv.active_bytes,
        "peak_kv_bytes": engine.kv.peak_bytes,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "traces": sorted(traces, key=lambda x: x["idx"]),
    }


def aggregate_policy_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_policy.setdefault(r["policy"], []).append(r)
    agg = {}
    for p, items in by_policy.items():
        agg[p] = {
            "trials": len(items),
            "wall_sec_mean": round(statistics.mean(x["wall_sec"] for x in items), 3),
            "wall_sec_stdev": round(statistics.stdev(x["wall_sec"] for x in items), 3) if len(items) > 1 else 0.0,
            "tok_per_sec_mean": round(statistics.mean(x["output_tokens_per_sec"] for x in items), 2),
            "tok_per_sec_stdev": round(statistics.stdev(x["output_tokens_per_sec"] for x in items), 2) if len(items) > 1 else 0.0,
            "ttft_p50_ms_mean": round(statistics.mean(x["ttft_p50_ms"] for x in items), 2),
            "interactive_ttft_p95_ms_mean": round(statistics.mean(x["interactive_ttft_p95_ms"] for x in items), 2),
            "interactive_e2e_p95_ms_mean": round(statistics.mean(x["interactive_e2e_p95_ms"] for x in items), 2),
            "e2e_p95_ms_mean": round(statistics.mean(x["e2e_p95_ms"] for x in items), 2),
            "slo_goodput_pct_mean": round(statistics.mean(x["slo_goodput_pct"] for x in items), 1),
            "admissions_between_decodes_mean": round(statistics.mean(x["admissions_between_decodes"] for x in items), 1),
            "max_temp_c": max((x["gpu_after"].get("temp_c", 0.0) for x in items), default=0.0),
            "min_power_w": min((x["gpu_after"].get("power_w", 0.0) for x in items), default=0.0),
        }
    return agg


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--num-requests", type=int, default=8)
    ap.add_argument("--short-max", type=int, default=20)
    ap.add_argument("--long-max", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    print(f"Loading TransformersStepwiseBackend: {args.model_id} (adapter={args.adapter_path}, 4bit={args.load_in_4bit})", flush=True)
    backend = TransformersStepwiseBackend(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    kv_cfg = backend.get_kv_config()
    print("Derived KV config:", json.dumps(kv_cfg), flush=True)
    print("GPU at load:", json.dumps(sample_gpu_telemetry()), flush=True)

    print("\n=== Verifying greedy equivalence vs model.generate() ===", flush=True)
    verify = verify_greedy_equivalence(backend, max_new_tokens=16)
    print(json.dumps(verify, indent=2), flush=True)

    if args.verify_only:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"model": backend.model_id, "verify": verify}, indent=2), encoding="utf-8")
        return

    # Warm-up
    _ = await run_continuous_trial(backend, "fifo", build_workload(2, seed=999, short_max=8, long_max=12), args.batch_size, trial=-1)
    print("Warm-up complete.", flush=True)

    policies = ["fifo", "length_aware", "priority", "slo_aware"]
    rng = random.Random(args.seed)
    workload = build_workload(args.num_requests, seed=args.seed, short_max=args.short_max, long_max=args.long_max)
    runs: list[dict[str, Any]] = []
    order_log: list[list[str]] = []

    for trial in range(args.trials):
        order = list(policies)
        rng.shuffle(order)
        order_log.append(order)
        print(f"\n=== Trial {trial + 1}/{args.trials} order={order} ===", flush=True)
        for policy in order:
            res = await run_continuous_trial(backend, policy, workload, args.batch_size, trial=trial)
            runs.append(res)
            print(
                f"  [{policy:12s}] wall={res['wall_sec']:6.2f}s tok/s={res['output_tokens_per_sec']:5.2f} "
                f"ttft_p50={res['ttft_p50_ms']:7.1f}ms int_e2e_p95={res['interactive_e2e_p95_ms']:7.1f}ms "
                f"goodput={res['slo_goodput_pct']:5.1f}% admits_mid={res['admissions_between_decodes']} "
                f"T={res['gpu_after'].get('temp_c')}C P={res['gpu_after'].get('power_w')}W",
                flush=True,
            )

    summary = {
        "is_mock": False,
        "engine_mode": "continuous",
        "model": backend.model_id,
        "load_in_4bit": args.load_in_4bit,
        "kv_config": kv_cfg,
        "batch_size": args.batch_size,
        "trials": args.trials,
        "num_requests_per_trial": args.num_requests,
        "short_max": args.short_max,
        "long_max": args.long_max,
        "seed": args.seed,
        "randomized_policy_orders": order_log,
        "greedy_verification": verify,
        "aggregate": aggregate_policy_runs(runs),
        "runs": runs,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path}", flush=True)
    print("\n=== AGGREGATE ===", flush=True)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
