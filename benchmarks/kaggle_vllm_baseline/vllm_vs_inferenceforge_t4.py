#!/usr/bin/env python3
"""Self-contained Kaggle T4 matched baseline: InferenceForge vs vLLM.

Runs on Tesla T4 (FP16, same Qwen/Qwen2.5-3B-Instruct weights, same mixed prompts,
temperature=0.0, greedy decoding):
  1. InferenceForge-style DynamicCache continuous batching (fifo & slo_aware, B=4)
     on 32 mixed requests (3 randomized trials) + 100 mixed requests (1 sustained run).
  2. vLLM continuous-batching baseline (PagedAttention) on the EXACT SAME 32 & 100
     mixed requests (3 trials on 32-req, 1 run on 100-req).

Records nvidia-smi telemetry (temp, power, clock, VRAM) before & after every run.
Saves raw JSON to /kaggle/working/kaggle_vllm_vs_inferenceforge.json.
"""

from __future__ import annotations

import json
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Install vLLM in Kaggle environment (keep existing torch/cuda if possible)
print("Installing vllm...", flush=True)
pip_res = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "vllm"],
    capture_output=True,
    text=True,
)
print(f"pip install vllm exit={pip_res.returncode}", flush=True)
if pip_res.returncode != 0:
    print(pip_res.stderr[-2000:], flush=True)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "temp_c": float(parts[1]),
            "power_w": float(parts[2]),
            "clock_mhz": float(parts[3]),
            "mem_used_mib": float(parts[4]),
            "mem_total_mib": float(parts[5]),
            "util_pct": float(parts[6]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def build_workload(n: int, seed: int = 42, short_max: int = 20, long_max: int = 64) -> list[dict[str, Any]]:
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
    items = []
    for i in range(n):
        is_long = (i % 4 == 1)
        prompt = rng.choice(long_prompts if is_long else short_prompts)
        items.append(
            {
                "idx": i,
                "prompt": prompt,
                "max_tokens": long_max if is_long else short_max,
                "priority": 10 if (not is_long and i % 2 == 0) else 0,
                "slo_ms": 8000.0 if (not is_long and i % 2 == 0) else 40000.0,
                "is_long": is_long,
            }
        )
    return items


@dataclass
class ActiveSeq:
    idx: int
    prompt: str
    max_tokens: int
    priority: int
    slo_ms: float
    enqueue_ts: float
    cache: Any
    decoded_ids: list[int] = field(default_factory=list)
    last_tok: int = 0
    first_tok_ts: float | None = None
    done_ts: float | None = None


def run_if_continuous(model, tok, workload: list[dict[str, Any]], policy: str, batch_size: int = 4) -> dict[str, Any]:
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    pre = gpu_telemetry()
    t_start = time.perf_counter()

    waiting = list(workload)
    active: list[ActiveSeq] = []
    done: list[ActiveSeq] = []

    def sort_waiting(now: float) -> None:
        if policy == "fifo":
            return
        if policy == "slo_aware":
            waiting.sort(
                key=lambda r: (
                    (r["slo_ms"] / 1000.0) - (now - t_start) - r["max_tokens"] * 0.02 - r["priority"] * 0.5,
                    r["idx"],
                )
            )

    while waiting or active:
        now = time.perf_counter()
        if waiting and len(active) < batch_size:
            sort_waiting(now)
            while waiting and len(active) < batch_size:
                it = waiting.pop(0)
                enc = tok(it["prompt"], return_tensors="pt", truncation=True).to(dev)
                c = DynamicCache()
                with torch.no_grad():
                    out = model(**enc, past_key_values=c, use_cache=True)
                    nid = int(torch.argmax(out.logits[0, -1, :]).item())
                ts = time.perf_counter()
                s = ActiveSeq(
                    idx=it["idx"],
                    prompt=it["prompt"],
                    max_tokens=it["max_tokens"],
                    priority=it["priority"],
                    slo_ms=it["slo_ms"],
                    enqueue_ts=t_start,
                    cache=c,
                    decoded_ids=[nid],
                    last_tok=nid,
                    first_tok_ts=ts,
                )
                if nid == eos_id or len(s.decoded_ids) >= s.max_tokens:
                    s.done_ts = ts
                    s.cache = None
                    done.append(s)
                else:
                    active.append(s)

        if not active:
            continue

        if len(active) == 1:
            s = active[0]
            cur_len = int(s.cache.get_seq_length())
            with torch.no_grad():
                out = model(
                    input_ids=torch.tensor([[s.last_tok]], dtype=torch.long, device=dev),
                    attention_mask=torch.ones((1, cur_len + 1), dtype=torch.long, device=dev),
                    position_ids=torch.tensor([[cur_len]], dtype=torch.long, device=dev),
                    cache_position=torch.tensor([cur_len], dtype=torch.long, device=dev),
                    past_key_values=s.cache,
                    use_cache=True,
                )
                nid = int(torch.argmax(out.logits[0, -1, :]).item())
            ts = time.perf_counter()
            s.decoded_ids.append(nid)
            s.last_tok = nid
            if nid == eos_id or len(s.decoded_ids) >= s.max_tokens:
                s.done_ts = ts
                s.cache = None
                done.append(s)
                active = []
        else:
            cur_lens = [int(s.cache.get_seq_length()) for s in active]
            max_len = max(cur_lens)
            pad_left = [max_len - L for L in cur_lens]
            n_layers = len(active[0].cache.layers)
            merged = DynamicCache()
            for li in range(n_layers):
                ks, vs = [], []
                for s, p in zip(active, pad_left):
                    k, v = s.cache.layers[li].keys, s.cache.layers[li].values
                    if p > 0:
                        k = F.pad(k, (0, 0, p, 0))
                        v = F.pad(v, (0, 0, p, 0))
                    ks.append(k)
                    vs.append(v)
                merged.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), li)
            attn = torch.ones((len(active), max_len + 1), dtype=torch.long, device=dev)
            for i, p in enumerate(pad_left):
                if p > 0:
                    attn[i, :p] = 0
            with torch.no_grad():
                out = model(
                    input_ids=torch.tensor([[s.last_tok] for s in active], dtype=torch.long, device=dev),
                    attention_mask=attn,
                    position_ids=torch.tensor([[L] for L in cur_lens], dtype=torch.long, device=dev),
                    cache_position=torch.tensor([max_len], dtype=torch.long, device=dev),
                    past_key_values=merged,
                    use_cache=True,
                )
                nids = [int(x) for x in torch.argmax(out.logits[:, -1, :], dim=-1).tolist()]
            ts = time.perf_counter()
            next_active = []
            for i, (s, nid, p) in enumerate(zip(active, nids, pad_left)):
                s.decoded_ids.append(nid)
                s.last_tok = nid
                if nid == eos_id or len(s.decoded_ids) >= s.max_tokens:
                    s.done_ts = ts
                    s.cache = None
                    done.append(s)
                else:
                    nc = DynamicCache()
                    for li in range(n_layers):
                        ml = merged.layers[li]
                        nc.update(ml.keys[i : i + 1, :, p:, :].contiguous(), ml.values[i : i + 1, :, p:, :].contiguous(), li)
                    s.cache = nc
                    next_active.append(s)
            del merged
            active = next_active

    wall_s = time.perf_counter() - t_start
    post = gpu_telemetry()
    total_out = sum(len(s.decoded_ids) for s in done)
    e2es = [(s.done_ts - s.enqueue_ts) * 1000.0 for s in done if s.done_ts]
    ttfts = [(s.first_tok_ts - s.enqueue_ts) * 1000.0 for s in done if s.first_tok_ts]
    inter_ttfts = [(s.first_tok_ts - s.enqueue_ts) * 1000.0 for s in done if s.priority >= 10 and s.first_tok_ts]
    return {
        "engine": f"inferenceforge_continuous_{policy}",
        "num_requests": len(workload),
        "batch_size": batch_size,
        "total_output_tokens": total_out,
        "wall_sec": round(wall_s, 3),
        "output_tokens_per_sec": round(total_out / max(wall_s, 1e-6), 2),
        "throughput_rps": round(len(workload) / max(wall_s, 1e-6), 3),
        "ttft_p50_ms": percentile(ttfts, 50),
        "interactive_ttft_p95_ms": percentile(inter_ttfts, 95),
        "e2e_p50_ms": percentile(e2es, 50),
        "e2e_p95_ms": percentile(e2es, 95),
        "gpu_before": pre,
        "gpu_after": post,
    }


def main() -> None:
    report: dict[str, Any] = {
        "is_mock": False,
        "model": MODEL_ID,
        "dtype": "float16",
        "hardware": gpu_telemetry(),
        "inferenceforge_32req_trials": [],
        "inferenceforge_100req": None,
        "vllm_32req_trials": [],
        "vllm_100req": None,
        "vllm_error": None,
    }
    print("Hardware:", json.dumps(report["hardware"]), flush=True)

    wl32 = build_workload(32, seed=42)
    wl100 = build_workload(100, seed=42)

    # ---- Part 1: Run vLLM in a clean isolated process (avoids Transformers VRAM holdover) ----
    vllm_only_script = f'''
import json, subprocess, time
from pathlib import Path
from vllm import LLM, SamplingParams

MODEL_ID = {MODEL_ID!r}
wl32 = {wl32!r}
wl100 = {wl100!r}

def gpu_telemetry():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=5
    ).strip()
    p = [x.strip() for x in out.splitlines()[0].split(",")]
    return {{"name": p[0], "temp_c": float(p[1]), "power_w": float(p[2]), "clock_mhz": float(p[3]), "mem_used_mib": float(p[4]), "mem_total_mib": float(p[5]), "util_pct": float(p[6])}}

llm = LLM(model=MODEL_ID, dtype="float16", max_model_len=512, gpu_memory_utilization=0.90, max_num_seqs=32, enforce_eager=True)
_ = llm.generate([it["prompt"] for it in wl32[:4]], [SamplingParams(temperature=0.0, max_tokens=it["max_tokens"]) for it in wl32[:4]])

out_obj = {{"vllm_32req_trials": [], "vllm_100req": None}}
prompts32 = [it["prompt"] for it in wl32]
sp32 = [SamplingParams(temperature=0.0, max_tokens=it["max_tokens"]) for it in wl32]
for t in range(3):
    pre = gpu_telemetry()
    t0 = time.perf_counter()
    outs = llm.generate(prompts32, sp32)
    wall_s = time.perf_counter() - t0
    post = gpu_telemetry()
    total_out = sum(len(o.outputs[0].token_ids) for o in outs)
    rec = {{"engine": "vllm_paged_attention", "trial": t, "num_requests": len(wl32), "total_output_tokens": total_out, "wall_sec": round(wall_s, 3), "output_tokens_per_sec": round(total_out / max(wall_s, 1e-6), 2), "throughput_rps": round(len(wl32) / max(wall_s, 1e-6), 3), "gpu_before": pre, "gpu_after": post}}
    out_obj["vllm_32req_trials"].append(rec)
    print(f"[vLLM T{{t}}] 32r wall={{wall_s:.2f}}s tok/s={{rec['output_tokens_per_sec']:.2f}}", flush=True)

prompts100 = [it["prompt"] for it in wl100]
sp100 = [SamplingParams(temperature=0.0, max_tokens=it["max_tokens"]) for it in wl100]
pre = gpu_telemetry()
t0 = time.perf_counter()
outs100 = llm.generate(prompts100, sp100)
wall_s = time.perf_counter() - t0
post = gpu_telemetry()
total_out = sum(len(o.outputs[0].token_ids) for o in outs100)
out_obj["vllm_100req"] = {{"engine": "vllm_paged_attention", "num_requests": len(wl100), "total_output_tokens": total_out, "wall_sec": round(wall_s, 3), "output_tokens_per_sec": round(total_out / max(wall_s, 1e-6), 2), "throughput_rps": round(len(wl100) / max(wall_s, 1e-6), 3), "gpu_before": pre, "gpu_after": post}}
print(f"[vLLM 100r] wall={{wall_s:.2f}}s tok/s={{out_obj['vllm_100req']['output_tokens_per_sec']:.2f}}", flush=True)
Path("/tmp/vllm_res.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
'''
    Path("/tmp/run_vllm_sub.py").write_text(vllm_only_script, encoding="utf-8")
    vllm_proc = subprocess.run([sys.executable, "-u", "/tmp/run_vllm_sub.py"], check=False)
    if vllm_proc.returncode == 0 and Path("/tmp/vllm_res.json").exists():
        vr = json.loads(Path("/tmp/vllm_res.json").read_text(encoding="utf-8"))
        report["vllm_32req_trials"] = vr["vllm_32req_trials"]
        report["vllm_100req"] = vr["vllm_100req"]
    else:
        report["vllm_error"] = f"vllm subprocess exited {vllm_proc.returncode}"

    # ---- Part 2: InferenceForge DynamicCache Continuous Batching (fresh GPU memory) ----
    print(f"\nLoading Transformers FP16 {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda:0")
    model.eval()

    # Warm-up
    _ = run_if_continuous(model, tok, wl32[:4], "fifo", batch_size=4)
    rng = random.Random(42)
    for t in range(3):
        order = ["fifo", "slo_aware"]
        rng.shuffle(order)
        for pol in order:
            r = run_if_continuous(model, tok, wl32, pol, batch_size=4)
            r["trial"] = t
            report["inferenceforge_32req_trials"].append(r)
            print(f"[IF T{t} {pol:9s}] 32r wall={r['wall_sec']:.2f}s tok/s={r['output_tokens_per_sec']:.2f} int_ttft_p95={r['interactive_ttft_p95_ms']:.0f}ms", flush=True)

    r100 = run_if_continuous(model, tok, wl100, "slo_aware", batch_size=4)
    report["inferenceforge_100req"] = r100
    print(f"[IF 100r slo_aware] wall={r100['wall_sec']:.2f}s tok/s={r100['output_tokens_per_sec']:.2f} e2e_p95={r100['e2e_p95_ms']:.0f}ms", flush=True)

    out_path = Path("/kaggle/working/kaggle_vllm_vs_inferenceforge.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
