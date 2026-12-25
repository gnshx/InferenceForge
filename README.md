# InferenceForge

A resource-aware LLM inference gateway, scheduler, and single-GPU continuous batching engine built from first principles in Python.

[![CI](https://github.com/gnshx/InferenceForge/actions/workflows/ci.yml/badge.svg)](https://github.com/gnshx/InferenceForge/actions/workflows/ci.yml)

## Key Capabilities

- **Unified Serving Lifecycle (No Bypass Paths):** Both non-streaming and SSE streaming (`POST /v1/completions`, `POST /v1/chat/completions`) pass through optional Bearer auth (`IF_API_KEY`), token limits, bounded queues (`HTTP 429`), model-derived KV budgets (`HTTP 503`), scheduling, independent deadline monitoring (`HTTP 504`), and cooperative cancellation.
- **Single-GPU Continuous Batching (`IF_ENGINE_MODE=continuous`):** Explicit `StepwiseBackend` (`prefill`, `decode_step`, `release`) backed by per-sequence Hugging Face `DynamicCache` tensors with left-padded heterogeneous decode, exact unpadded `position_ids`, dynamic admission between decode steps, immediate KV reclamation, and memory-pressure deadlock eviction (never retrying already-streamed output).
- **4 Scheduling Policies:** `fifo`, `length_aware`, `priority` (with aging), and `slo_aware` (remaining SLO slack minus estimated decode cost, boosted by priority and aging).
- **Model-Aware KV Budgeting & Token Accounting:** Derives `num_layers`, `num_kv_heads`, and `head_dim` from `model.config` with configurable `kv_safety_margin`; trims generated token counts strictly at the first EOS or trailing pad token; `trust_remote_code` is opt-in.
- **Observability:** Per-engine Prometheus metrics (`/metrics`) exporting gauges, terminal-state counters, and latency histograms (`queue_time`, `ttft`, `tpot`, `e2e_latency`).
- **Strict Mock/Real Separation:** Deterministic mock backends (`is_mock: true`) run in CI; all GPU numbers (`is_mock: false`) are recorded separately with raw traces and `nvidia-smi` telemetry.

## Measured GPU Summary (RTX 3060 12 GB, `Qwen2.5-3B-Instruct` + v2 LoRA)

Full methodology, thermal throttling analysis, and raw traces: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

**5 randomized continuous-batching trials** (`batch_size=2`, `8` mixed reqs/trial, **0 KV leaks** across all 20 runs):

| Policy | Throughput (tok/s) | Interactive TTFT P95 (ms) | Interactive E2E P95 (ms) | E2E P95 (ms) |
|---|---:|---:|---:|---:|
| `fifo` | 57.67 ± 5.04 | 2423 | 3055 | 4079 |
| `length_aware` | 55.75 ± 1.70 | 2421 | 3060 | 4201 |
| `priority` | 56.25 ± 3.06 | **1682** (-30.6%) | **2337** (-23.5%) | 4169 |
| **`slo_aware`** | **58.10 ± 4.67** | **1712** (-29.3%) | **2369** (-22.5%) | **4042** |

**Matched Static vs. Continuous (full-power Trial 0, `84–92°C` / `127–136 W`, same loaded weights):**
- `static:fifo`: `5.32 s` (`46.59 tok/s`) vs. `continuous:fifo`: **`4.16 s` (`59.68 tok/s`, +28.1%)**
- `static:slo_aware`: `5.36 s` (`46.29 tok/s`) vs. `continuous:slo_aware`: **`4.22 s` (`58.70 tok/s`, +26.8%)**

**Cooled Tesla T4 — Matched `InferenceForge` vs. `vLLM` (FP16, `32` mixed reqs × `3` trials + `100` reqs sustained):**
- `InferenceForge` (`slo_aware`, `B=4`, `DynamicCache`): **`62.72 ± 0.39 tok/s` (+22.1% vs `fifo` `51.36`)**, interactive TTFT P95 **`4.43 s` (-70.8% vs `fifo` `15.15 s`)**, `100`-req sustained **`55.28 tok/s`** at flat `6,151 MiB` VRAM.
- `vLLM` (PagedAttention, `max_num_seqs=32`, `enforce_eager=True`): **`247.95 ± 2.71 tok/s` (4.0× IF)** on 32 reqs and **`346.48 tok/s` (6.3× IF)** on 100 reqs (`12,931 MiB` VRAM).

## Known Limitations
- Per-step `DynamicCache` merge/split for `B > 1` copies tensors rather than using custom PagedAttention CUDA kernels; single-GPU only.
- RTX 3060 test host has `fan.speed = 0%`, causing throttling past `93°C` (documented via `nvidia-smi` telemetry in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).
- `vLLM` ran at `max_num_seqs=32` vs InferenceForge's `B=4` (`enforce_eager=True`, offline `LLM.generate`); full per-engine breakdown in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -v

# Default server uses the deterministic MOCK backend (is_mock: true) for local testing
IF_BACKEND=mock IF_ENGINE_MODE=continuous IF_SCHEDULER_POLICY=slo_aware \
  uvicorn inferenceforge.api.app:app --port 8080

# Real GPU backend example (requires optional .[transformers] dependencies)
IF_BACKEND=transformers IF_MODEL_ID=Qwen/Qwen2.5-3B-Instruct \
  IF_ENGINE_MODE=continuous IF_SCHEDULER_POLICY=slo_aware \
  uvicorn inferenceforge.api.app:app --port 8080
```

Or with Docker:

```bash
docker compose up --build
```

## Documentation
- [docs/HLD.md](docs/HLD.md) — High-level architecture
- [docs/DESIGN.md](docs/DESIGN.md) — Continuous batching, KV budgeting, and policy design
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Reproducible benchmarks, telemetry, and limitations
- [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md) — Failure modes, cancellation, and shutdown guarantees
