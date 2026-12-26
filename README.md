# InferenceForge

[![CI](https://github.com/gnshx/InferenceForge/actions/workflows/ci.yml/badge.svg)](https://github.com/gnshx/InferenceForge/actions/workflows/ci.yml)

InferenceForge is a Python inference gateway for studying how **scheduling and batching affect time to first token** on a single GPU. It implements admission control, scheduling, the decode loop and request cancellation. PyTorch and Hugging Face Transformers provide the model and tensor operations.

On a Tesla T4 running Qwen2.5-3B-Instruct, the SLO-aware scheduler reduced interactive P95 time to first token from **15.15 s to 4.43 s** in a mixed workload. The experiment used 32 requests per trial and three trials. The result depends on the request mix and batch limit.

[Architecture](docs/HLD.md) · [Scheduler design](docs/DESIGN.md) · [Failure modes](docs/FAILURE_MODES.md) · [Experiments](docs/EXPERIMENTS.md)

## Run the CPU demo

Use Python 3.11 or 3.12, Bash and curl. The deterministic mock backend runs without model downloads or API credentials.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
bash scripts/demo.sh
```

The demo starts a temporary server on port 8089, sends a completion and streams a chat response over SSE. Look for `data: [DONE]`, then check that scheduler status reports `total_completed=2` and `active_kv_bytes=0`. This verifies logical reservations. GPU allocator usage requires separate measurement.

## How a request runs

```mermaid
flowchart LR
    A[FastAPI] --> B[Token limits and admission]
    B --> C[Bounded queue]
    C --> D[Scheduler]
    D --> E[Static batch]
    D --> F[Prefill and decode steps]
    F -->|Free slot| D
    E --> G[Completion]
    F --> H[SSE or completion]
```

- **Admission** checks input and output limits, queue capacity and estimated key-value cache usage. Defaults allow 128 pending requests, batches of four and a 512 MiB logical KV budget.
- **Scheduling** supports FIFO, length-aware, priority with aging and SLO-aware policies. The last uses deadline slack and estimated decode cost to rank requests.
- **Continuous batching** admits new sequences between decode steps. Each sequence owns a DynamicCache. Merging and splitting those caches copies tensors, which adds overhead as batches grow.
- **Cancellation** is cooperative. A static batch already in flight can continue consuming compute. A partially streamed response cannot be safely replayed.

## Compare scheduling policies

The [CPU runner](benchmarks/runner.py) replays the same 40 synthetic requests with seed 42 for all four policies. Open-loop arrivals follow a target rate. Closed-loop clients wait for a response before sending another request. Omitting both options submits one burst.

```bash
python -m benchmarks.runner --rate 100 --batch-size 4
python -m benchmarks.runner --concurrency 8 --batch-size 2
```

Each run prints JSON and replaces `artifacts/scheduler_mock_summary.json`. Compare latency and rejections under the same load. These mock timings measure scheduler behavior only.

## GPU results

Recorded Kaggle Tesla T4 runs used FP16, greedy decoding and identical prompt workloads. Throughput counts generated tokens per second.

| Engine and policy | Sequence limit | 32 requests, mean tok/s | Interactive P95 first token | 100 requests, tok/s |
|---|---:|---:|---:|---:|
| InferenceForge FIFO | 4 | 51.36 | 15.15 s | — |
| InferenceForge SLO-aware | 4 | 62.72 | 4.43 s | 55.28 |
| vLLM offline, eager mode | 32 | 247.95 | — | 346.48 |

The policy change increased mean throughput by 22.1% within InferenceForge. vLLM achieved about 4× the throughput on the 32-request workload with a larger sequence limit and a different execution engine. The experiment cannot isolate the contribution of individual kernels. Dashes indicate metrics omitted from this comparison.

[Raw T4 results](benchmarks/results/kaggle_vllm_v2/kaggle_vllm_vs_inferenceforge.json) · [Benchmark script](benchmarks/kaggle_vllm_baseline/vllm_vs_inferenceforge_t4.py) · [RTX 3060 trials, thermal effects and cancellation checks](docs/EXPERIMENTS.md)

## Serve a real model

Install the optional dependencies in the same environment. The following example requires access to the model weights and sufficient GPU memory.

```bash
python -m pip install -e '.[transformers]'
IF_BACKEND=transformers IF_MODEL_ID=Qwen/Qwen2.5-3B-Instruct \
IF_ENGINE_MODE=continuous IF_SCHEDULER_POLICY=slo_aware \
python -m uvicorn inferenceforge.api.app:app --ws none --port 8080
```

From a second terminal, verify `is_mock` is false before measuring inference.

```bash
curl -fsS http://127.0.0.1:8080/readyz
curl -fsSN http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-3B-Instruct","prompt":"Explain KV caching.","max_tokens":64,"stream":true}'
```

Inspect `/v1/scheduler/status` and `/metrics` for queue depth, reservations and latency. Keep the server on a trusted interface. Set `IF_API_KEY` for bearer authentication on API routes and restrict access to metrics separately. See [settings](inferenceforge/config/settings.py) for limits and timeouts.
