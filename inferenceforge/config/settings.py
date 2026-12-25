from __future__ import annotations

import os
from dataclasses import dataclass, replace


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    max_pending_requests: int = int(os.getenv("IF_MAX_PENDING_REQUESTS", "128"))
    max_batch_size: int = int(os.getenv("IF_MAX_BATCH_SIZE", "4"))
    max_input_tokens: int = int(os.getenv("IF_MAX_INPUT_TOKENS", "512"))
    max_output_tokens: int = int(os.getenv("IF_MAX_OUTPUT_TOKENS", "128"))
    max_step_tokens: int = int(os.getenv("IF_MAX_STEP_TOKENS", "512"))
    batch_window_ms: float = float(os.getenv("IF_BATCH_WINDOW_MS", "10.0"))
    request_timeout_sec: float = float(os.getenv("IF_REQUEST_TIMEOUT_SEC", "120.0"))
    slo_target_ms: float = float(os.getenv("IF_SLO_TARGET_MS", "5000.0"))
    # fifo | length_aware | priority | slo_aware
    scheduler_policy: str = os.getenv("IF_SCHEDULER_POLICY", "fifo")
    # static | continuous
    engine_mode: str = os.getenv("IF_ENGINE_MODE", "static")
    # mock | transformers
    backend: str = os.getenv("IF_BACKEND", "mock")
    model_id: str = os.getenv("IF_MODEL_ID", "mock-small-model")
    adapter_path: str | None = os.getenv("IF_ADAPTER_PATH") or None
    load_in_4bit: bool = _env_bool("IF_LOAD_IN_4BIT", False)
    trust_remote_code: bool = _env_bool("IF_TRUST_REMOTE_CODE", False)
    aging_rate_per_sec: float = float(os.getenv("IF_AGING_RATE_PER_SEC", "0.5"))
    kv_budget_bytes: int = int(os.getenv("IF_KV_BUDGET_BYTES", str(512 * 1024 * 1024)))
    kv_safety_margin: float = float(os.getenv("IF_KV_SAFETY_MARGIN", "1.15"))
    num_layers: int = int(os.getenv("IF_NUM_LAYERS", "24"))
    num_kv_heads: int = int(os.getenv("IF_NUM_KV_HEADS", "8"))
    head_dim: int = int(os.getenv("IF_HEAD_DIM", "128"))
    kv_bytes_per_elem: int = int(os.getenv("IF_KV_BYTES_PER_ELEM", "2"))
    api_key: str | None = os.getenv("IF_API_KEY") or None

    def __post_init__(self) -> None:
        positive_ints = {
            "max_pending_requests": self.max_pending_requests,
            "max_batch_size": self.max_batch_size,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_step_tokens": self.max_step_tokens,
            "kv_budget_bytes": self.kv_budget_bytes,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "kv_bytes_per_elem": self.kv_bytes_per_elem,
        }
        for name, val in positive_ints.items():
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.batch_window_ms < 0:
            raise ValueError(f"batch_window_ms must be >= 0, got {self.batch_window_ms}")
        if self.request_timeout_sec <= 0:
            raise ValueError(f"request_timeout_sec must be positive, got {self.request_timeout_sec}")
        if self.slo_target_ms <= 0:
            raise ValueError(f"slo_target_ms must be positive, got {self.slo_target_ms}")
        if self.aging_rate_per_sec < 0:
            raise ValueError(f"aging_rate_per_sec must be >= 0, got {self.aging_rate_per_sec}")
        if self.kv_safety_margin < 1.0:
            raise ValueError(f"kv_safety_margin must be >= 1.0, got {self.kv_safety_margin}")
        if self.scheduler_policy not in ("fifo", "length_aware", "priority", "slo_aware"):
            raise ValueError(f"Unknown scheduler_policy: {self.scheduler_policy}")
        if self.engine_mode not in ("static", "continuous"):
            raise ValueError(f"Unknown engine_mode: {self.engine_mode}")
        if self.backend not in ("mock", "transformers"):
            raise ValueError(f"Unknown backend: {self.backend}")

    def with_kv_config(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        bytes_per_element: int = 2,
    ) -> Settings:
        return replace(
            self,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_bytes_per_elem=bytes_per_element,
        )
