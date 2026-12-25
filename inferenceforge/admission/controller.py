from __future__ import annotations

import math

from inferenceforge.config.settings import Settings


def estimate_kv_cache_bytes(
    total_tokens: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
    safety_margin: float = 1.0,
) -> int:
    """Estimate conventional unquantized transformer KV-cache memory:

    M_KV = ceil(safety_margin * 2 * L * H_KV * D * T * B)
    """
    raw = 2 * num_layers * num_kv_heads * head_dim * max(0, total_tokens) * bytes_per_elem
    return int(math.ceil(raw * max(1.0, safety_margin)))


class AdmissionController:
    """Bounded queue, token limits, and model-aware KV-cache budget admission control."""

    def __init__(self, settings: Settings):
        self._s = settings
        self.active_kv_bytes = 0
        self.peak_kv_bytes = 0

    @property
    def bytes_per_token(self) -> int:
        return estimate_kv_cache_bytes(
            total_tokens=1,
            num_layers=self._s.num_layers,
            num_kv_heads=self._s.num_kv_heads,
            head_dim=self._s.head_dim,
            bytes_per_elem=self._s.kv_bytes_per_elem,
            safety_margin=self._s.kv_safety_margin,
        )

    def update_kv_config(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        bytes_per_element: int = 2,
    ) -> None:
        """Update KV-cache geometry from a loaded model config."""
        self._s = self._s.with_kv_config(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            bytes_per_element=bytes_per_element,
        )

    def estimate_request_kv(self, input_tokens: int, max_tokens: int) -> int:
        return estimate_kv_cache_bytes(
            total_tokens=input_tokens + max_tokens,
            num_layers=self._s.num_layers,
            num_kv_heads=self._s.num_kv_heads,
            head_dim=self._s.head_dim,
            bytes_per_elem=self._s.kv_bytes_per_elem,
            safety_margin=self._s.kv_safety_margin,
        )

    def estimate_padded_batch_kv(self, seq_total_tokens: list[int]) -> int:
        """Estimate rectangular left-padded static batch KV footprint."""
        if not seq_total_tokens:
            return 0
        max_len = max(seq_total_tokens)
        return estimate_kv_cache_bytes(
            total_tokens=len(seq_total_tokens) * max_len,
            num_layers=self._s.num_layers,
            num_kv_heads=self._s.num_kv_heads,
            head_dim=self._s.head_dim,
            bytes_per_elem=self._s.kv_bytes_per_elem,
            safety_margin=self._s.kv_safety_margin,
        )

    def check(self, pending_count: int, input_tokens: int, max_tokens: int) -> tuple[bool, int, str]:
        if input_tokens <= 0:
            return False, 400, f"input_tokens ({input_tokens}) must be positive"
        if max_tokens <= 0:
            return False, 400, f"max_tokens ({max_tokens}) must be positive"
        if input_tokens > self._s.max_input_tokens:
            return False, 400, f"input_tokens ({input_tokens}) exceeds limit ({self._s.max_input_tokens})"
        if max_tokens > self._s.max_output_tokens:
            return False, 400, f"max_tokens ({max_tokens}) exceeds limit ({self._s.max_output_tokens})"
        if pending_count >= self._s.max_pending_requests:
            return False, 429, f"queue full ({pending_count}/{self._s.max_pending_requests})"
        req_kv = self.estimate_request_kv(input_tokens, max_tokens)
        if self.active_kv_bytes + req_kv > self._s.kv_budget_bytes:
            return False, 503, f"KV-cache budget exceeded ({self.active_kv_bytes + req_kv} > {self._s.kv_budget_bytes})"
        return True, 200, "ok"

    def reserve(self, kv_bytes: int) -> None:
        self.active_kv_bytes += kv_bytes
        if self.active_kv_bytes > self.peak_kv_bytes:
            self.peak_kv_bytes = self.active_kv_bytes

    def release(self, kv_bytes: int) -> None:
        self.active_kv_bytes = max(0, self.active_kv_bytes - kv_bytes)
