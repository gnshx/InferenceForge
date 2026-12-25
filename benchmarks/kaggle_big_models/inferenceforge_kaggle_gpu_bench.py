#!/usr/bin/env python3
"""Self-contained Kaggle GPU benchmark for InferenceForge on larger open-weight models.

Benchmarks FIFO, length_aware, and priority scheduling across real mixed CodePulse prompts
on Kaggle GPUs (e.g., 2x Tesla T4 32 GB total VRAM or P100 16 GB).
Automatically selects models that fit in the detected total GPU VRAM:
  - >= 12 GB VRAM: Qwen/Qwen2.5-7B-Instruct (4-bit NF4)
  - >= 14 GB VRAM: Qwen/Qwen2.5-14B-Instruct (4-bit NF4)
  - >= 26 GB VRAM: Qwen/Qwen2.5-32B-Instruct (4-bit NF4, sharded via device_map='auto')

Saves structured JSON results to /kaggle/working/kaggle_big_models_summary.json.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Ensure required packages exist in Kaggle runtime
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers>=4.45.0",
        "accelerate>=0.34.0",
        "bitsandbytes>=0.43.0",
    ],
    check=False,
)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def detect_gpus() -> dict:
    count = torch.cuda.device_count()
    gpus = []
    total_gb = 0.0
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        mem_gb = round(props.total_memory / (1024**3), 2)
        total_gb += mem_gb
        gpus.append({"index": i, "name": props.name, "vram_gb": mem_gb})
    return {"gpu_count": count, "total_vram_gb": round(total_gb, 2), "gpus": gpus}


def build_workload(seed: int = 42) -> list[dict]:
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
        max_tokens = 128 if is_long else 40
        priority = 10 if (not is_long and i % 2 == 0) else 0
        items.append({"idx": i, "prompt": prompt, "max_tokens": max_tokens, "priority": priority})
    return items


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[k], 2)


@dataclass
class Req:
    idx: int
    prompt: str
    max_tokens: int
    priority: int
    submit_ts: float
    est_tokens: int
    out_tokens: int = 0
    done_ts: float = 0.0


def select_batch(pending: list[Req], policy: str, batch_size: int, now: float) -> list[Req]:
    if policy == "fifo":
        batch = pending[:batch_size]
        del pending[:batch_size]
        return batch
    if policy == "length_aware":
        pending.sort(key=lambda r: (r.est_tokens, r.submit_ts))
        batch = pending[:batch_size]
        del pending[:batch_size]
        return batch
    if policy == "priority":
        # Priority with simple aging (+1 priority per 5s waited)
        pending.sort(key=lambda r: (-(r.priority + (now - r.submit_ts) / 5.0), r.submit_ts))
        batch = pending[:batch_size]
        del pending[:batch_size]
        return batch
    raise ValueError(f"Unknown policy: {policy}")


def run_policy(model, tokenizer, model_id: str, policy: str, workload: list[dict], batch_size: int = 2) -> dict:
    t0 = time.perf_counter()
    pending = [
        Req(
            idx=it["idx"],
            prompt=it["prompt"],
            max_tokens=it["max_tokens"],
            priority=it["priority"],
            submit_ts=t0,
            est_tokens=len(tokenizer(it["prompt"])["input_ids"]) + it["max_tokens"],
        )
        for it in workload
    ]
    completed: list[Req] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    while pending:
        batch = select_batch(pending, policy, batch_size, time.perf_counter())
        prompts = [r.prompt for r in batch]
        max_new = max(r.max_tokens for r in batch)
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        p_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                do_sample=False,
            )
        done = time.perf_counter()
        for idx, r in enumerate(batch):
            gen_ids = out[idx][p_len:][: r.max_tokens]
            r.out_tokens = int(gen_ids.numel())
            r.done_ts = done
            completed.append(r)

    wall_s = time.perf_counter() - t0
    lats = [(r.done_ts - r.submit_ts) * 1000.0 for r in completed]
    inter_lats = [(r.done_ts - r.submit_ts) * 1000.0 for r in completed if r.priority >= 10]
    total_out = sum(r.out_tokens for r in completed)

    return {
        "policy": policy,
        "is_mock": False,
        "model": model_id,
        "quantization": "4bit-nf4",
        "batch_size": batch_size,
        "completed": len(completed),
        "total_output_tokens": total_out,
        "wall_sec": round(wall_s, 2),
        "throughput_rps": round(len(completed) / max(wall_s, 1e-6), 3),
        "output_tokens_per_sec": round(total_out / max(wall_s, 1e-6), 2),
        "e2e_p50_ms": percentile(lats, 50),
        "e2e_p95_ms": percentile(lats, 95),
        "interactive_p95_ms": percentile(inter_lats, 95),
        "mean_ms": round(statistics.mean(lats), 2),
    }


def main() -> None:
    hw = detect_gpus()
    print("DETECTED HARDWARE:", json.dumps(hw, indent=2), flush=True)

    candidates = []
    if hw["total_vram_gb"] >= 14:
        candidates.append("Qwen/Qwen2.5-14B-Instruct")
    if hw["total_vram_gb"] >= 26:
        candidates.append("Qwen/Qwen2.5-32B-Instruct")
    if not candidates and hw["total_vram_gb"] >= 8:
        candidates.append("Qwen/Qwen2.5-7B-Instruct")

    workload = build_workload(seed=42)
    all_results = {"hardware": hw, "models": {}}

    for model_id in candidates:
        print(f"\n================ {model_id} ================", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                quantization_config=bnb,
                trust_remote_code=True,
            )
            model.eval()

            # Warm-up
            _ = run_policy(model, tok, model_id, "fifo", build_workload(seed=1)[:2], batch_size=2)

            rows = []
            for policy in ["fifo", "length_aware", "priority"]:
                print(f"--- Running {policy} ---", flush=True)
                res = run_policy(model, tok, model_id, policy, workload, batch_size=2)
                rows.append(res)
                print(json.dumps(res, indent=2), flush=True)

            all_results["models"][model_id] = rows
            del model
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"ERROR on {model_id}: {exc}", flush=True)
            all_results["models"][model_id] = {"error": str(exc)}

    out_path = Path("/kaggle/working/kaggle_big_models_summary.json")
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
