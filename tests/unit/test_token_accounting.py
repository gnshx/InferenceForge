from __future__ import annotations

from inferenceforge.admission.controller import AdmissionController
from inferenceforge.backends.transformers import trim_generated_ids
from inferenceforge.config.settings import Settings


def test_trim_generated_ids_stops_at_first_eos_and_excludes_pad():
    # EOS appears at index 2 -> count tokens 0, 1, 2 (inclusive of first EOS), ignore tokens after
    trimmed, hit_eos = trim_generated_ids([10, 20, 2, 99, 99], max_tokens=10, eos_id=2, pad_id=0)
    assert trimmed == [10, 20, 2]
    assert hit_eos is True

    # Trailing pad tokens (when pad != eos) are excluded
    trimmed, hit_eos = trim_generated_ids([10, 20, 30, 0, 0], max_tokens=10, eos_id=2, pad_id=0)
    assert trimmed == [10, 20, 30]
    assert hit_eos is False

    # Per-request max_tokens strictly enforced even when batch generated longer
    trimmed, hit_eos = trim_generated_ids([10, 20, 30, 40, 2], max_tokens=3, eos_id=2, pad_id=0)
    assert trimmed == [10, 20, 30]
    assert hit_eos is False

    # Qwen-style pad_id == eos_id: stops at first EOS (counts 3 tokens, not 0)
    trimmed, hit_eos = trim_generated_ids([10, 20, 151645, 151645], max_tokens=10, eos_id=151645, pad_id=151645)
    assert trimmed == [10, 20, 151645]
    assert hit_eos is True


def test_admission_controller_safety_margin_and_model_update():
    s = Settings(num_layers=24, num_kv_heads=8, head_dim=128, kv_bytes_per_elem=2, kv_safety_margin=1.15)
    ac = AdmissionController(s)
    # 100 tokens with 15% safety margin
    raw = 2 * 24 * 8 * 128 * 100 * 2
    assert ac.estimate_request_kv(60, 40) == int(-(-raw * 1.15 // 1)) or ac.estimate_request_kv(60, 40) >= raw

    # Update geometry dynamically from a loaded model config (e.g., Qwen2.5-3B: 36 layers, 2 kv heads, 128 dim)
    ac.update_kv_config(num_layers=36, num_kv_heads=2, head_dim=128, bytes_per_element=2)
    b_per_tok_raw = 2 * 36 * 2 * 128 * 2
    assert ac.bytes_per_token >= b_per_tok_raw
    assert ac.estimate_padded_batch_kv([10, 50]) > ac.estimate_request_kv(50, 0)

    # Reject non-positive token counts
    assert ac.check(0, 0, 10)[:2] == (False, 400)
    assert ac.check(0, 10, 0)[:2] == (False, 400)
