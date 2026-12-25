# InferenceForge — Failure Modes & Recovery

| Failure mode | Behavior | Guarantee / Limitation |
|---|---|---|
| Queue full (`pending >= max_pending_requests`) | Rejected immediately with `HTTP 429` | Never allows unbounded queue growth |
| Prompt exceeds `max_input_tokens` or `max_tokens > max_output_tokens` | Rejected with `HTTP 400` | Enforced for both streaming and non-streaming |
| KV budget exceeded at admission | Rejected with `HTTP 503` | Uses model-derived geometry × `kv_safety_margin` |
| KV budget exhausted mid-decode (continuous mode) | Lowest-priority active sequence is evicted (`FAILED`) and its `DynamicCache` is released immediately | Breaks deadlocks deterministically; never retries partial streamed output |
| Client disconnects during SSE stream | Stream loop calls `engine.cancel(request_id)`, setting `cancel_event` | Cooperative stop at next token boundary; KV freed when backend returns |
| Deadline expires while queued | Removed from queue immediately by `_deadline_loop`, returns `HTTP 504` | Never executes on GPU |
| Deadline expires while running | Client notified immediately (`TIMEOUT` / `HTTP 504`) and `cancel_event` set | Static batching waits for current `model.generate` call before releasing KV; continuous mode drops the sequence at the next decode step |
| Duplicate `cancel()` calls | Second call returns `404` / `False` | Single terminal state transition enforced under lock |
| Graceful shutdown under load (`stop(timeout_sec)`) | Signals `cancel_event`, stops waiting after `timeout_sec` | Queued KV freed immediately; still-executing backend KV stays reserved honestly until the thread exits |
| Backend raises exception | All affected requests transition to `FAILED`, caches dropped, KV released | Prevents permanent memory leak on backend error |
| Streaming requested on non-streaming backend | Returns `HTTP 501` | Checked inside `engine.submit()` |
| GPU thermal throttling (RTX 3060 fan 0%) | Logged via `nvidia-smi` telemetry before/after every run | Explains variance in sustained multi-minute runs; see [EXPERIMENTS.md](EXPERIMENTS.md) |
