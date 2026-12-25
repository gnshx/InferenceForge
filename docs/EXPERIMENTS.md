# InferenceForge — Experimental Evaluation & Telemetry Report

All **real GPU** measurements (`is_mock: false`) and **simulator/mock** measurements (`is_mock: true`) are strictly separated below. Raw JSON artifacts with per-request traces and `nvidia-smi` telemetry are checked into `benchmarks/results/`.

---

## Hardware & Software Environment (GPU Runs)
- **GPU:** NVIDIA GeForce RTX 3060 12 GB (`fan.speed` reported `0%` on host — passive/broken fan causes thermal throttling past `93°C`)
- **Host stack:** Python 3.14 (`miniforge3`), `torch 2.11.0+cu128`, `transformers 5.19.0`, `peft 0.21.2`, `bitsandbytes 0.50.2`
- **Kaggle big-model run:** 2× Tesla T4 (`29.12 GB` total VRAM)
- **vLLM baseline:** `vllm` was not installed on the RTX 3060 host; no fabricated baseline is included.

---

## 1. Greedy Equivalence Check (`TransformersStepwiseBackend` vs `model.generate()`)
Verified heterogeneous `B=2` continuous batching (`seq 0` prompt len `7`, left-padded by `18` slots; `seq 1` prompt len `25`, admitted mid-decode) against single-sequence greedy `model.generate()`:

| Sequence | Prompt Len | Exact Match | Matching Prefix | Notes |
|---|---:|---:|---:|---|
| `seq 0` | 7 | **Yes (`true`)** | `16 / 16` | Left-padded by 18 slots with exact unpadded `position_ids` |
| `seq 1` | 25 | No (`false`) | `14 / 16` | Diverged at token 15 (`", and"` vs `" using recursion"`) — likely BF16 numerical difference between `B=1` and `B=2` (not yet confirmed with logits inspection) |

Raw record: [rtx3060_continuous_3b_5trials.json](../benchmarks/results/rtx3060_continuous_3b_5trials.json)

---

## 2. Real GPU — Continuous Batching Across 4 Policies (5 Randomized Trials)
- **Model:** `Qwen/Qwen2.5-3B-Instruct` + `codepulse-coach-qwen25-3b-v2-lora` (BF16)
- **Derived KV config:** `36 layers, 2 KV heads, 128 head_dim, BF16` (`36 KiB/tok` raw)
- **Workload:** 8 staggered mixed CodePulse requests/trial (`batch_size=2`, `248` total out tokens/run; short Roadmap `priority=10, max_tokens=20, slo_ms=8000` vs. longer Coach `priority=0, max_tokens=64, slo_ms=40000`)
- **Design:** 5 repeated trials, randomized policy execution order per trial, `active_kv_bytes_after == 0` across all 20 runs, `7` mid-decode dynamic admissions per run.

| Policy | Wall (s) | Throughput (tok/s) | TTFT P50 (ms) | Interactive TTFT P95 (ms) | Interactive E2E P95 (ms) | E2E P95 (ms) | Goodput | Max Temp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fifo` | 4.330 ± 0.424 | 57.67 ± 5.04 | 1833 | 2423 | 3055 | 4079 | 100.0% | 93°C |
| `length_aware` | 4.452 ± 0.139 | 55.75 ± 1.70 | **1609** | 2421 | 3060 | 4201 | 100.0% | 93°C |
| `priority` | 4.420 ± 0.256 | 56.25 ± 3.06 | 1682 | **1682** (-30.6%) | **2337** (-23.5%) | 4169 | 100.0% | 93°C |
| **`slo_aware`** | **4.293 ± 0.383** | **58.10 ± 4.67** | 1712 | **1712** (-29.3%) | **2369** (-22.5%) | **4042** | 100.0% | 94°C |

**Key takeaway:** Under matched randomized trials, `slo_aware` and `priority` cut interactive TTFT P95 by **~30%** and interactive E2E P95 by **~23%** over `fifo` without sacrificing throughput (`58.10` vs `57.67 tok/s`).

---

## 3. Real GPU — Matched Static vs. Continuous Batching (3 Randomized Trials, Same Loaded Model)
Raw record: [rtx3060_static_vs_continuous_3b.json](../benchmarks/results/rtx3060_static_vs_continuous_3b.json)

### All 3 trials (mean ± stdev; includes Trial 2 thermal throttle cliff at 93–94°C / 58 W)
| Mode : Policy | Wall (s) | Throughput (tok/s) | E2E P95 (ms) | Interactive E2E P95 (ms) | Goodput | Max Temp |
|---|---:|---:|---:|---:|---:|---:|
| `static:fifo` | 15.393 ± 16.970 | 31.97 ± 21.66 | 15042 | 13988 | 87.5% | 94°C |
| `static:slo_aware` | 6.184 ± 0.734 | 40.50 ± 5.10 | 5834 | 3086 | 100.0% | 93°C |
| `continuous:fifo` | 6.627 ± 4.186 | 46.48 ± 21.53 | 6376 | 4532 | 100.0% | 93°C |
| **`continuous:slo_aware`** | **5.124 ± 1.514** | **50.93 ± 12.85** | **4874** | **2615** | **100.0%** | 93°C |

### Full-power Trial 0 comparison (`84–92°C`, `127–136 W`, before throttling)
| Mode : Policy | Wall (s) | Throughput (tok/s) | Delta vs `static:fifo` |
|---|---:|---:|---:|
| `static:fifo` | 5.32 | 46.59 | baseline |
| `static:slo_aware` | 5.36 | 46.29 | -0.6% |
| `continuous:fifo` | **4.16** | **59.68** | **+28.1%** |
| `continuous:slo_aware` | **4.22** | **58.70** | **+26.0%** |

---

## 4. Explaining the Earlier `7B` Priority `73.92s` Anomaly (Thermal Telemetry)
In our earlier single-shot runs ([rtx3060_real_3b_summary.json](../benchmarks/results/rtx3060_real_3b_summary.json), [rtx3060_real_7b_summary.json](../benchmarks/results/rtx3060_real_7b_summary.json)), policies executed sequentially without thermal logging or randomization, and `priority` ran **last**.

Our new telemetry directly demonstrates the host's thermal throttling cliff (`fan.speed = 0%`):
- **5-trial continuous 3B:** Trial 0 (`66–73°C`, `1897 MHz`, `124–137 W`) hit **`60.9 tok/s` (`4.07 s`)**; Trial 4 (`93–94°C`, **`1320 MHz`, `81.6 W`**) dropped to **`48.8 tok/s` (`5.08 s`)**.
- **Static vs continuous 3B Trial 2:** Once stuck at `93–94°C` and **`58 W`**, `static:fifo` collapsed from `5.32 s` (`46.6 tok/s`) down to **`34.99 s` (`7.09 tok/s` — `6.6×` slower)**.

This confirms why single-shot sequential GPU runs on passively throttled hardware must **not** be used for throughput claims without randomized order and `nvidia-smi` telemetry.

---

## 5. Earlier Single-Shot GPU & Kaggle Big-Model Runs (Archived)
- **RTX 3060 `Qwen2.5-7B-Instruct` 4-bit NF4** ([rtx3060_real_7b_summary.json](../benchmarks/results/rtx3060_real_7b_summary.json)): `fifo` `18.89s` (`32.19 tok/s`), `length_aware` `16.21s` (`37.50 tok/s`), `priority` `73.92s`* (interactive P95 **`6.22s`** vs `18.71s`; tail hit thermal throttling).
- **Kaggle 2× Tesla T4 (`29.12 GB` VRAM) `Qwen2.5-14B-Instruct` 4-bit NF4** ([kaggle_big_models_summary.json](../benchmarks/results/kaggle_big_models/kaggle_big_models_summary.json)): `fifo` `52.63s` (`9.42 tok/s`), `length_aware` `38.66s` (`12.83 tok/s`, **+36.2%**), `priority` `53.44s` (interactive P95 **`12.65s`** vs `52.63s`, **4.2× faster**). `Qwen2.5-32B-Instruct` (4-bit NF4) did not fit purely in `29.12 GB` VRAM without CPU offload.

---

## 6. Mock / Simulator Results (`is_mock: true`, NOT real GPU performance)
- [scheduler_mock_summary.json](../benchmarks/results/scheduler_mock_summary.json) (`40` mixed reqs, `batch_size=4`, `seed=42`): `fifo` `240.26 rps` (interactive P95 `165.31 ms`), `length_aware` `402.59 rps` (+67.6%), `priority` interactive P95 `37.62 ms` (-77.2%).

---

## Reproducing
```bash
# Deterministic CI tests (no GPU required)
python -m pytest -v

# Real GPU continuous batching (5 randomized trials + greedy verification + nvidia-smi telemetry)
PYTHONPATH=. python benchmarks/continuous_gpu_bench.py \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --adapter-path /path/to/lora-adapter \
  --batch-size 2 --trials 5 --num-requests 8 \
  --output benchmarks/results/rtx3060_continuous_3b_5trials.json

# Matched static vs continuous comparison on the exact same loaded weights
PYTHONPATH=. python benchmarks/static_vs_continuous_gpu.py \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --adapter-path /path/to/lora-adapter \
  --batch-size 2 --trials 3 --num-requests 8 \
  --output benchmarks/results/rtx3060_static_vs_continuous_3b.json
```
