# InferenceForge — High-Level Design (HLD)

## Goals

1. Build a clean, testable, resource-aware LLM serving gateway, scheduler, and single-GPU continuous batching engine.
2. Run locally on CPU with zero paid APIs; attach CUDA GPU / LoRA / 4-bit NF4 models optionally.
3. Measure **real** client-observed latency (TTFT, TPOT, queue time, E2E P50/P95/P99), throughput, SLO goodput, rejections, KV usage, and GPU telemetry.

## Dual-Mode Serving Architecture

```text
Client Request (streaming or non-streaming)
  -> FastAPI Validation & Optional Bearer Auth (app.py, schemas.py)
  -> engine.submit(...)  [single path — no streaming bypass]
  -> Admission Control (token caps, bounded queue 429, model-derived KV budget 503)
  -> Independent Deadline Monitor (_deadline_loop, 50 ms tick)
  -> Scheduler Policy (fifo | length_aware | priority+aging | slo_aware)
       |
       +-- static mode (SchedulerEngine):
       |     Left-padded model.generate() batching / solo cooperative TextIteratorStreamer
       |
       +-- continuous mode (ContinuousBatchingEngine):
             Single GPU worker thread driving StepwiseBackend (prefill / decode_step / release)
             Per-sequence DynamicCache + KVOwnershipManager + mid-decode dynamic admission
  -> Single Terminal State + Prometheus Histograms (/metrics)
```

## Terminal States

Every admitted request reaches **exactly one** terminal state:
- `COMPLETED`
- `CANCELLED`
- `TIMEOUT`
- `FAILED`

Rejected requests (`400` / `429` / `503`) are counted before entering the queue and never hold KV reservations.

## Non-Goals (v0.2)

- No custom CUDA kernels or PagedAttention block tables.
- No distributed multi-node autoscaling / Kubernetes / Kafka / Redis.
- Mock/simulator results (`is_mock: true`) are strictly separated from real neural GPU measurements (`is_mock: false`).
