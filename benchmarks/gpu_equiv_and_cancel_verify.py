#!/usr/bin/env python3
"""Broader GPU correctness & memory-reclamation suite for InferenceForge.

Runs two real CUDA checks on TransformersStepwiseBackend:
  1. Multi-length greedy equivalence (B=2 & B=3, short/medium/long prompts) vs HF model.generate(),
     recording exact top-1 vs top-2 logit margins wherever BF16 batched math diverges.
  2. Sustained mid-decode cancellation memory check: verifies both KVOwnershipManager
     active_kv_bytes == 0 AND actual PyTorch torch.cuda.memory_allocated() reclamation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from inferenceforge.backends.base import GenerationRequest
from inferenceforge.backends.continuous import TransformersStepwiseBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.continuous_engine import ContinuousBatchingEngine


def greedy_equivalence_with_logits(backend: TransformersStepwiseBackend, max_new_tokens: int = 24) -> dict[str, Any]:
    import torch

    prompts = [
        "Binary search works by",
        "Dynamic programming solves problems with overlapping subproblems by",
        (
            "In competitive programming, Dijkstra's shortest path algorithm uses a min-heap "
            "priority queue to greedily relax outgoing edges from the closest unvisited node. "
            "Negative edge weights break its invariant because"
        ),
    ]
    tok = backend._tokenizer
    model = backend._model
    dev = backend._input_device()

    # 1. Single-sequence greedy reference + top1/top2 logit margins per step
    ref_ids: list[list[int]] = []
    ref_margins: list[list[float]] = []
    for p in prompts:
        enc = tok(p, return_tensors="pt").to(dev)
        p_len = enc["input_ids"].shape[1]
        cur_ids = enc["input_ids"]
        cur_mask = enc["attention_mask"]
        gen: list[int] = []
        margins: list[float] = []
        for _ in range(max_new_tokens):
            with torch.no_grad():
                out = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False)
                logits = out.logits[0, -1, :].float()
                top2 = torch.topk(logits, k=2)
                margins.append(round(float((top2.values[0] - top2.values[1]).item()), 4))
                nid = int(top2.indices[0].item())
            gen.append(nid)
            if tok.eos_token_id is not None and nid == tok.eos_token_id:
                break
            cur_ids = torch.cat([cur_ids, torch.tensor([[nid]], device=dev)], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)
        ref_ids.append(gen)
        ref_margins.append(margins)

    # 2. Continuous batching B=3 staggered mid-decode admission
    s0, o0 = backend.prefill(GenerationRequest("m0", prompts[0], max_new_tokens, 0.0))
    active = [s0] if not o0.finished else []
    if active:
        backend.decode_step(active)
        active = [s for s in active if not s.finished]

    s1, o1 = backend.prefill(GenerationRequest("m1", prompts[1], max_new_tokens, 0.0))
    if not o1.finished:
        active.append(s1)
    if active:
        backend.decode_step(active)
        active = [s for s in active if not s.finished]

    s2, o2 = backend.prefill(GenerationRequest("m2", prompts[2], max_new_tokens, 0.0))
    if not o2.finished:
        active.append(s2)

    while active:
        backend.decode_step(active)
        active = [s for s in active if not s.finished]

    cb_ids = [s0.decoded_ids, s1.decoded_ids, s2.decoded_ids]
    for s in (s0, s1, s2):
        backend.release(s)

    results = []
    for i, (r, c, margins) in enumerate(zip(ref_ids, cb_ids, ref_margins)):
        prefix = 0
        for a, b in zip(r, c):
            if a == b:
                prefix += 1
            else:
                break
        div_margin = margins[prefix] if prefix < len(margins) else None
        results.append(
            {
                "seq": i,
                "prompt_tokens": len(tok(prompts[i])["input_ids"]),
                "exact_match": r == c,
                "matching_prefix_tokens": prefix,
                "ref_tokens": len(r),
                "cb_tokens": len(c),
                "first_divergence_pos": prefix if r != c else None,
                "ref_top1_minus_top2_logit_at_divergence": div_margin,
                "ref_text": tok.decode(r, skip_special_tokens=True),
                "cb_text": tok.decode(c, skip_special_tokens=True),
            }
        )
    return {"max_new_tokens": max_new_tokens, "all_exact_match": all(x["exact_match"] for x in results), "sequences": results}


async def cancellation_memory_reclamation_test(backend: TransformersStepwiseBackend) -> dict[str, Any]:
    import gc
    import torch

    torch.cuda.empty_cache()
    gc.collect()
    baseline_mib = round(torch.cuda.memory_allocated() / (1024**2), 2)

    kv_cfg = backend.get_kv_config()
    settings = Settings(
        engine_mode="continuous",
        scheduler_policy="slo_aware",
        max_batch_size=4,
        max_step_tokens=1024,
        kv_budget_bytes=4 * 1024 * 1024 * 1024,
        num_layers=kv_cfg["num_layers"],
        num_kv_heads=kv_cfg["num_kv_heads"],
        head_dim=kv_cfg["head_dim"],
        kv_bytes_per_elem=kv_cfg["bytes_per_element"],
    )
    engine = ContinuousBatchingEngine(backend, settings)
    engine.start()

    reqs = []
    for i in range(12):
        req, code, err = await engine.submit(
            prompt=f"Write a detailed explanation of graph algorithm #{i} including complexity and pitfalls.",
            max_tokens=48,
            priority=10 if i % 2 == 0 else 0,
        )
        assert code == 200 and req is not None, f"submit failed: {code} {err}"
        reqs.append(req)

    # Wait briefly until sequences enter decode, then cancel half of them mid-generation.
    await asyncio.sleep(0.4)
    cancelled_reqs = []
    for i in range(0, len(reqs), 2):
        if await engine.cancel(reqs[i].request_id):
            cancelled_reqs.append(reqs[i].request_id)

    peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    await asyncio.gather(*(r.future for r in reqs), return_exceptions=True)
    await engine.stop()

    torch.cuda.empty_cache()
    gc.collect()
    after_mib = round(torch.cuda.memory_allocated() / (1024**2), 2)
    delta_mib = round(after_mib - baseline_mib, 2)

    return {
        "submitted": len(reqs),
        "cancelled_mid_flight": len(cancelled_reqs),
        "total_completed": engine.total_completed,
        "total_cancelled": engine.total_cancelled,
        "active_kv_bytes_after": engine.kv.active_bytes,
        "cuda_baseline_mib": baseline_mib,
        "cuda_peak_mib": peak_mib,
        "cuda_after_mib": after_mib,
        "cuda_delta_mib": delta_mib,
        "zero_kv_leak": engine.kv.active_bytes == 0 and abs(delta_mib) < 16.0,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    be = TransformersStepwiseBackend(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    equiv = greedy_equivalence_with_logits(be, max_new_tokens=24)
    cancel = await cancellation_memory_reclamation_test(be)

    out = {
        "is_mock": False,
        "model": be.model_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "greedy_b3_with_logits": equiv,
        "sustained_cancellation_memory": cancel,
    }
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
