from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    max_pending_requests: int = int(os.getenv("IF_MAX_PENDING_REQUESTS", "128"))
    max_batch_size: int = int(os.getenv("IF_MAX_BATCH_SIZE", "4"))
    max_input_tokens: int = int(os.getenv("IF_MAX_INPUT_TOKENS", "512"))
    max_output_tokens: int = int(os.getenv("IF_MAX_OUTPUT_TOKENS", "128"))
    batch_window_ms: float = float(os.getenv("IF_BATCH_WINDOW_MS", "10.0"))
    request_timeout_sec: float = float(os.getenv("IF_REQUEST_TIMEOUT_SEC", "120.0"))
    scheduler_policy: str = os.getenv("IF_SCHEDULER_POLICY", "fifo")  # fifo | length_aware | priority
    backend: str = os.getenv("IF_BACKEND", "mock")  # mock | transformers
    model_id: str = os.getenv("IF_MODEL_ID", "mock-small-model")
    adapter_path: str | None = os.getenv("IF_ADAPTER_PATH") or None
    aging_rate_per_sec: float = float(os.getenv("IF_AGING_RATE_PER_SEC", "0.5"))
    kv_budget_bytes: int = int(os.getenv("IF_KV_BUDGET_BYTES", str(512 * 1024 * 1024)))
    num_layers: int = int(os.getenv("IF_NUM_LAYERS", "24"))
    num_kv_heads: int = int(os.getenv("IF_NUM_KV_HEADS", "8"))
    head_dim: int = int(os.getenv("IF_HEAD_DIM", "128"))
    kv_bytes_per_elem: int = int(os.getenv("IF_KV_BYTES_PER_ELEM", "2"))
