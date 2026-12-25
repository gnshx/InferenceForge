from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    prompt: str
    max_tokens: int
    temperature: float = 0.0
    input_tokens: int = 0


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"  # stop | length | error | cancelled
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    tpot_ms: float | None = None


class InferenceBackend(ABC):
    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the loaded model."""

    @property
    @abstractmethod
    def is_mock(self) -> bool:
        """True if this backend produces deterministic synthetic outputs for testing."""

    @property
    def supports_streaming(self) -> bool:
        """True if this backend implements token-level streaming."""
        return False

    def get_kv_config(self) -> dict[str, int] | None:
        """Return model-derived KV geometry (num_layers, num_kv_heads, head_dim, bytes_per_element) if available."""
        return None

    def format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        """Format chat messages using the backend's chat template when available."""
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens using the backend tokenizer."""

    @abstractmethod
    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        """Run a static batch of requests and return results aligned by index."""

    def generate_stream(
        self,
        request: GenerationRequest,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Yield incremental text chunks for a single request.

        Backends should check cancel_event.is_set() between tokens to stop cooperatively.
        Backends that do not support token-level streaming raise NotImplementedError.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support streaming")
