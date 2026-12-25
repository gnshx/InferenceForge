from __future__ import annotations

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
    finish_reason: str = "stop"  # stop | length | error
    latency_ms: float = 0.0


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

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens using the backend tokenizer."""

    @abstractmethod
    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        """Run a static batch of requests and return results aligned by index."""

    def generate_stream(self, request: GenerationRequest) -> Iterator[str]:
        """Yield incremental text chunks for a single request.

        Backends that do not support token-level streaming raise NotImplementedError.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support streaming")
