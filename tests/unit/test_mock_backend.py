from inferenceforge.backends.base import GenerationRequest
from inferenceforge.backends.mock import MockBackend


def test_mock_backend_batch_alignment():
    backend = MockBackend(model_id="mock-test", per_token_delay_ms=0.0)
    reqs = [
        GenerationRequest(request_id="r1", prompt="hello world", max_tokens=8),
        GenerationRequest(request_id="r2", prompt="a b c d e", max_tokens=4),
    ]
    out = backend.generate_batch(reqs)
    assert len(out) == 2
    assert out[0].request_id == "r1"
    assert out[1].request_id == "r2"
    assert out[0].prompt_tokens == 2
    assert out[1].prompt_tokens == 5
    assert out[1].completion_tokens <= 4
    assert backend.is_mock is True
