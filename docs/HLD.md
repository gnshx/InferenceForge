# InferenceForge — High-Level Design (HLD)

## Goals

1. Build a clean, testable, resource-aware LLM serving gateway and custom scheduler.
2. Run locally on CPU with zero paid APIs; optionally attach CUDA GPU / LoRA models or vLLM.
3. Measure **real** client-observed latency (TTFT, queue time, E2E P50/P95/P99), throughput, goodput, rejections, and memory.

## Request Lifecycle

```text
Client Request
  -> FastAPI Validation (schemas.py)
  -> Admission Controller (queue cap, input/output token limits, KV-cache budget)
  -> Scheduler Queue (FIFO | Length-Aware | Priority + Aging)
  -> Static Batch Assembler (compatible sampling settings, max_batch_size, batch_window_ms)
  -> Model Backend Worker (Mock | Transformers CPU/GPU | optional vLLM adapter)
  -> Demultiplexed Response / SSE Stream -> Terminal State
```

## Terminal States

Every admitted request reaches exactly one terminal state:
- `COMPLETED`
- `CANCELLED`
- `TIMEOUT`
- `REJECTED` (HTTP `429` or `503`)
- `FAILED`

## Non-Goals (v1)

- No custom CUDA kernels or paged attention implementation from scratch.
- No distributed multi-node autoscaling / Kubernetes / Kafka / Redis in v1.
- Mock backend benchmarks are strictly separated from real neural model benchmarks.
