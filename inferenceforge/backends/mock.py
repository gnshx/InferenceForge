from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend


class MockBackend(InferenceBackend):
    """Deterministic fake backend for fast CI correctness & scheduler tests.

    Never report MockBackend latency/throughput as real neural inference performance.
    """

    def __init__(self, model_id: str = "mock-small-model", per_token_delay_ms: float = 0.5):
        self._model_id = model_id
        self._per_token_delay_ms = per_token_delay_ms

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_mock(self) -> bool:
        return True

    @property
    def supports_streaming(self) -> bool:
        return True

    def count_tokens(self, text: str) -> int:
        if not text.strip():
            return 0
        return max(1, len(text.split()))

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        if not requests:
            return []
        t0 = time.perf_counter()
        max_out = max(r.max_tokens for r in requests)
        if self._per_token_delay_ms > 0:
            time.sleep((max_out * self._per_token_delay_ms) / 1000.0)
        batch_ms = (time.perf_counter() - t0) * 1000.0

        results: list[GenerationResult] = []
        for r in requests:
            p_tok = r.input_tokens or self.count_tokens(r.prompt)
            c_tok = min(r.max_tokens, max(1, min(16, r.max_tokens)))
            text = f"[mock:{self._model_id}] req={r.request_id} out_tokens={c_tok}"
            finish = "length" if c_tok >= r.max_tokens else "stop"
            results.append(
                GenerationResult(
                    request_id=r.request_id,
                    text=text,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    finish_reason=finish,
                    latency_ms=round(batch_ms, 3),
                )
            )
        return results

    def generate_stream(
        self,
        request: GenerationRequest,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        c_tok = min(request.max_tokens, max(1, min(16, request.max_tokens)))
        for i in range(1, c_tok + 1):
            if cancel_event is not None and cancel_event.is_set():
                return
            if self._per_token_delay_ms > 0:
                time.sleep(self._per_token_delay_ms / 1000.0)
            if cancel_event is not None and cancel_event.is_set():
                return
            tok = f"tok{i}"
            yield tok if i == 1 else f" {tok}"
