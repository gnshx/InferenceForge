# InferenceForge — Design Decisions

## 1. Unified Lifecycle (No Streaming Bypass)
Both non-streaming (`POST /v1/completions`, `POST /v1/chat/completions`) and streaming (`stream=true`) requests enter through the exact same `engine.submit(...)` path:
- API-key authentication (`IF_API_KEY`, optional).
- Token validation and bounded queue (`HTTP 400 / 429`).
- KV-cache budget reservation (`HTTP 503`).
- Scheduler policy selection (`fifo | length_aware | priority | slo_aware`).
- Independent deadline monitoring (`_deadline_loop` every 50 ms).
- Single terminal state transition (`COMPLETED | CANCELLED | TIMEOUT | FAILED`).
- Safe KV ownership: reservations for `RUNNING` work are released **only after** the backend worker actually finishes (including on bounded shutdown timeouts).

## 2. Explicit Prefill/Decode Continuous Batching
`TransformersStepwiseBackend` implements `StepwiseBackend` (`prefill`, `decode_step`, `release`):
- Each active sequence owns an unpadded per-sequence Hugging Face `DynamicCache` of shape `(1, H_kv, L_i, D)`.
- When `B > 1` sequences decode together with heterogeneous lengths `L_i`:
  - Keys and values are left-padded to `max(L_i)` and concatenated along the batch dimension.
  - `attention_mask` masks out the left-padded slots per row.
  - `position_ids` passes each sequence's **exact unpadded RoPE position `L_i`**.
  - After the single forward pass, surviving caches are sliced back to unpadded length `L_i + 1` (`.contiguous()`), while completed or cancelled sequences drop their cache immediately.
- New waiting requests can be prefilled and admitted between any two decode steps whenever slot, `max_step_tokens`, and KV budget permit.

### Known Trade-off vs PagedAttention / vLLM
Copying/concatenating `DynamicCache` tensors on every decode step when `B > 1` adds memory bandwidth overhead compared to vLLM's block-table PagedAttention kernels. We implement this explicitly so the mechanism is clear, self-contained, verified token-for-token against `model.generate()`, and honestly benchmarked against static batching.

## 3. Model-Aware KV Budgeting & Memory-Pressure Handling
KV memory per token is derived from the loaded model config (`2 * L * H_KV * D * B * safety_margin`).
Under continuous batching:
- Every decode step calls `KVOwnershipManager.grow(request_id, 1)` **before** advancing tokens.
- If two active sequences completely exhaust KV budget so no sequence can grow 1 token, the engine evicts the lowest-priority active sequence (`FAILED: KV-cache budget exhausted during decode`) and releases its cache immediately so higher-priority sequences make forward progress.
- Already-streamed generations are never silently retried to prevent duplicate tokens.

## 4. Scheduler Policies
| Policy | Selection rule | Trade-off |
|---|---|---|
| `fifo` | Oldest arrival first | Simple, suffers head-of-line blocking |
| `length_aware` | Group similar estimated total tokens | Reduces padding waste, can delay long requests |
| `priority` | Highest `priority + wait * aging_rate` | Protects interactive latency; aging prevents starvation |
| `slo_aware` | Tightest remaining SLO slack minus estimated cost, boosted by priority & aging | Balances interactive deadline goodput with fairness |
