# InferenceForge

A resource-aware LLM inference gateway and request scheduler built from first principles in Python.

## Features

- **Admission Control:** Bounded async queue (`HTTP 429/503` backpressure), token-length limits, and KV-cache budget estimator.
- **Custom Request Schedulers:** Compare **FIFO**, **Length-Aware** (padding reduction), and **Priority with Aging** (starvation protection) under identical workloads.
- **Static Batching:** Left-padded batched generation with accurate output-to-request demultiplexing, EOS, and truncation handling.
- **Reliability:** Queued cancellation, deadlines, terminal-state guarantees, SSE streaming, health/readiness probes, and Prometheus metrics.
- **Pluggable Backends:** Deterministic mock backend (for fast CI), local Hugging Face `transformers` backend (CPU/GPU + optional LoRA adapters such as `gnshx/codepulse-coach-qwen25-3b-v2-lora`).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
uvicorn inferenceforge.api.app:app --host 0.0.0.0 --port 8080
```

## Architecture

See [docs/HLD.md](docs/HLD.md).
