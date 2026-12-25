from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SequenceKVReservation:
    request_id: str
    allocated_bytes: int
    tokens_cached: int = 0
    released: bool = False


class KVOwnershipManager:
    """Explicit per-sequence KV-cache memory ownership and budget enforcement.

    Used by continuous batching to admit sequences only when sufficient KV budget exists
    and to reclaim memory deterministically on completion, cancellation, or failure.
    """

    def __init__(self, budget_bytes: int, bytes_per_token: int = 16384):
        self.budget_bytes = budget_bytes
        self.bytes_per_token = bytes_per_token
        self.active_bytes = 0
        self.peak_bytes = 0
        self._reservations: dict[str, SequenceKVReservation] = {}

    def estimate_bytes(self, num_tokens: int) -> int:
        return max(0, num_tokens) * self.bytes_per_token

    def can_allocate(self, num_tokens: int) -> bool:
        return self.active_bytes + self.estimate_bytes(num_tokens) <= self.budget_bytes

    def allocate(self, request_id: str, num_tokens: int) -> bool:
        if request_id in self._reservations:
            return True
        needed = self.estimate_bytes(num_tokens)
        if self.active_bytes + needed > self.budget_bytes:
            return False
        self._reservations[request_id] = SequenceKVReservation(
            request_id=request_id,
            allocated_bytes=needed,
            tokens_cached=num_tokens,
        )
        self.active_bytes += needed
        if self.active_bytes > self.peak_bytes:
            self.peak_bytes = self.active_bytes
        return True

    def grow(self, request_id: str, extra_tokens: int = 1) -> bool:
        res = self._reservations.get(request_id)
        if res is None or res.released:
            return False
        needed = self.estimate_bytes(extra_tokens)
        if self.active_bytes + needed > self.budget_bytes:
            return False
        res.allocated_bytes += needed
        res.tokens_cached += extra_tokens
        self.active_bytes += needed
        if self.active_bytes > self.peak_bytes:
            self.peak_bytes = self.active_bytes
        return True

    def release(self, request_id: str) -> int:
        """Idempotently release a sequence's KV reservation. Returns bytes freed."""
        res = self._reservations.pop(request_id, None)
        if res is None or res.released:
            return 0
        res.released = True
        self.active_bytes = max(0, self.active_bytes - res.allocated_bytes)
        return res.allocated_bytes
