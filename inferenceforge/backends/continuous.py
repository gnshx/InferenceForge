from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from inferenceforge.backends.base import GenerationRequest


@dataclass
class SequenceState:
    request_id: str
    prompt_tokens: int
    max_tokens: int
    temperature: float
    cache: Any = None
    decoded_ids: list[int] = field(default_factory=list)
    decoded_text: str = ""
    last_token_id: int = 0
    finished: bool = False
    hit_eos: bool = False
    finish_reason: str = "stop"  # stop | length | cancelled | error

    @property
    def decoded_tokens(self) -> int:
        return len(self.decoded_ids)


@dataclass(frozen=True)
class StepOutput:
    request_id: str
    token_id: int
    token_text: str
    finished: bool
    hit_eos: bool
    finish_reason: str  # stop | length | cancelled | ""


class StepwiseBackend(ABC):
    """Explicit prefill/decode interface for continuous batching engines."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the loaded model."""

    @property
    @abstractmethod
    def is_mock(self) -> bool:
        """True if this backend emits deterministic synthetic outputs."""

    def get_kv_config(self) -> dict[str, int] | None:
        return None

    def format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count prompt tokens."""

    @abstractmethod
    def prefill(self, request: GenerationRequest) -> tuple[SequenceState, StepOutput]:
        """Process prompt tokens, initialize per-sequence KV state, and emit the first token."""

    @abstractmethod
    def decode_step(self, states: list[SequenceState]) -> list[StepOutput]:
        """Advance all active sequences by exactly one decoding step."""

    @abstractmethod
    def release(self, state: SequenceState) -> None:
        """Release per-sequence KV tensors / memory owned by the backend."""


class MockStepwiseBackend(StepwiseBackend):
    """Deterministic CPU stepwise backend for testing continuous batching without a GPU.

    Never report MockStepwiseBackend timings as real GPU inference performance.
    """

    def __init__(
        self,
        model_id: str = "mock-continuous-model",
        prefill_delay_ms: float = 0.0,
        decode_delay_ms: float = 0.0,
        eos_after_tokens: int | None = None,
    ):
        self._model_id = model_id
        self._prefill_delay_ms = prefill_delay_ms
        self._decode_delay_ms = decode_delay_ms
        self._eos_after_tokens = eos_after_tokens
        self.released_ids: list[str] = []
        self.max_decode_batch_seen = 0
        self.decode_steps_called = 0
        self.prefills_called = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_mock(self) -> bool:
        return True

    def count_tokens(self, text: str) -> int:
        if not text.strip():
            return 0
        return max(1, len(text.split()))

    def _next_step_output(self, state: SequenceState) -> StepOutput:
        idx = len(state.decoded_ids) + 1
        tok_text = f"t{idx}" if idx == 1 else f" t{idx}"
        state.decoded_ids.append(idx)
        state.decoded_text += tok_text
        state.last_token_id = idx

        hit_eos = self._eos_after_tokens is not None and idx >= self._eos_after_tokens
        hit_len = idx >= state.max_tokens
        if hit_eos:
            state.finished = True
            state.hit_eos = True
            state.finish_reason = "stop"
        elif hit_len:
            state.finished = True
            state.finish_reason = "length"
        return StepOutput(
            request_id=state.request_id,
            token_id=idx,
            token_text=tok_text,
            finished=state.finished,
            hit_eos=state.hit_eos,
            finish_reason=state.finish_reason if state.finished else "",
        )

    def prefill(self, request: GenerationRequest) -> tuple[SequenceState, StepOutput]:
        self.prefills_called += 1
        if self._prefill_delay_ms > 0:
            time.sleep(self._prefill_delay_ms / 1000.0)
        p_tok = request.input_tokens or self.count_tokens(request.prompt)
        state = SequenceState(
            request_id=request.request_id,
            prompt_tokens=p_tok,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            cache={"tokens": p_tok},
        )
        out = self._next_step_output(state)
        return state, out

    def decode_step(self, states: list[SequenceState]) -> list[StepOutput]:
        if not states:
            return []
        self.decode_steps_called += 1
        if len(states) > self.max_decode_batch_seen:
            self.max_decode_batch_seen = len(states)
        if self._decode_delay_ms > 0:
            time.sleep(self._decode_delay_ms / 1000.0)
        outputs: list[StepOutput] = []
        for s in states:
            s.cache["tokens"] += 1
            outputs.append(self._next_step_output(s))
        return outputs

    def release(self, state: SequenceState) -> None:
        state.cache = None
        self.released_ids.append(state.request_id)


class TransformersStepwiseBackend(StepwiseBackend):
    """Real single-GPU continuous batching backend built on PyTorch + HuggingFace DynamicCache.

    Each active sequence owns an unpadded per-sequence DynamicCache of shape (1, H_kv, L_i, D).
    When B > 1 sequences decode together with heterogeneous lengths L_i:
      - Keys and values are left-padded to max(L_i) and concatenated along batch dim.
      - attention_mask masks out the left-padded slots per sequence.
      - position_ids carries each sequence's exact unpadded RoPE position L_i.
      - After the single batched forward pass, surviving caches are sliced back to unpadded
        length L_i + 1 (.contiguous()) so finished/cancelled sequences free GPU memory immediately.

    Tested against HuggingFace model.generate() greedy decoding on CUDA.
    Limitations:
      - Not paged attention (per-step cache merge/split incurs tensor copy overhead for B > 1).
      - Single-GPU only; designed for clarity, correctness, and fair benchmarking vs static batching.
    """

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        device: str = "auto",
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.cache_utils import DynamicCache

        self._torch = torch
        self._DynamicCache = DynamicCache
        self._model_id = model_id if not adapter_path else f"{model_id}+{adapter_path}"
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if device == "auto":
            kwargs["device_map"] = "auto" if torch.cuda.is_available() else "cpu"
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        else:
            kwargs["device_map"] = device
            kwargs["dtype"] = torch.bfloat16 if "cuda" in device else torch.float32

        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            if not load_in_4bit:
                model = model.merge_and_unload()
        model.eval()
        self._model = model
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_mock(self) -> bool:
        return False

    def get_kv_config(self) -> dict[str, int]:
        cfg = self._model.config
        num_layers = int(getattr(cfg, "num_hidden_layers", 24))
        num_heads = int(getattr(cfg, "num_attention_heads", 16))
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
        head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "hidden_size", 2048) // max(1, num_heads)))
        return {
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "bytes_per_element": 2,
        }

    def format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        if getattr(self._tokenizer, "chat_template", None):
            try:
                return str(
                    self._tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        return super().format_chat_prompt(messages)

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer(text, add_special_tokens=True)["input_ids"])

    def _input_device(self):
        return next(self._model.parameters()).device

    def _sample_next_token(self, logits_1d, temperature: float) -> int:
        torch = self._torch
        if temperature <= 0.0:
            return int(torch.argmax(logits_1d, dim=-1).item())
        probs = torch.softmax(logits_1d.float() / max(temperature, 1e-5), dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _finalize_token(self, state: SequenceState, token_id: int) -> StepOutput:
        eos_id = self._tokenizer.eos_token_id
        prev_text = state.decoded_text
        state.decoded_ids.append(token_id)
        state.last_token_id = token_id
        new_full_text = self._tokenizer.decode(state.decoded_ids, skip_special_tokens=True)
        delta = new_full_text[len(prev_text) :]
        state.decoded_text = new_full_text

        hit_eos = eos_id is not None and token_id == eos_id
        hit_len = len(state.decoded_ids) >= state.max_tokens
        if hit_eos:
            state.finished = True
            state.hit_eos = True
            state.finish_reason = "stop"
        elif hit_len:
            state.finished = True
            state.finish_reason = "length"
        return StepOutput(
            request_id=state.request_id,
            token_id=token_id,
            token_text=delta,
            finished=state.finished,
            hit_eos=state.hit_eos,
            finish_reason=state.finish_reason if state.finished else "",
        )

    def prefill(self, request: GenerationRequest) -> tuple[SequenceState, StepOutput]:
        torch = self._torch
        dev = self._input_device()
        encoded = self._tokenizer(request.prompt, return_tensors="pt", truncation=True).to(dev)
        p_len = int(encoded["input_ids"].shape[1])
        cache = self._DynamicCache()
        with self._lock, torch.no_grad():
            outputs = self._model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                past_key_values=cache,
                use_cache=True,
            )
            next_tok = self._sample_next_token(outputs.logits[0, -1, :], request.temperature)
        state = SequenceState(
            request_id=request.request_id,
            prompt_tokens=p_len,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            cache=cache,
        )
        out = self._finalize_token(state, next_tok)
        return state, out

    def decode_step(self, states: list[SequenceState]) -> list[StepOutput]:
        if not states:
            return []
        torch = self._torch
        F = torch.nn.functional
        dev = self._input_device()

        # Fast zero-copy path for single active sequence
        if len(states) == 1:
            s = states[0]
            cur_len = int(s.cache.get_seq_length())
            input_ids = torch.tensor([[s.last_token_id]], dtype=torch.long, device=dev)
            position_ids = torch.tensor([[cur_len]], dtype=torch.long, device=dev)
            cache_position = torch.tensor([cur_len], dtype=torch.long, device=dev)
            attention_mask = torch.ones((1, cur_len + 1), dtype=torch.long, device=dev)
            with self._lock, torch.no_grad():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    past_key_values=s.cache,
                    use_cache=True,
                )
                next_tok = self._sample_next_token(outputs.logits[0, -1, :], s.temperature)
            return [self._finalize_token(s, next_tok)]

        # Batched heterogeneous decode path: left-pad per-sequence KV caches to max_len,
        # keep exact unpadded RoPE position_ids, then split back to per-sequence DynamicCaches.
        cur_lengths = [int(s.cache.get_seq_length()) for s in states]
        max_len = max(cur_lengths)
        pad_left = [max_len - L for L in cur_lengths]
        num_layers = len(states[0].cache.layers)

        merged_cache = self._DynamicCache()
        for layer_idx in range(num_layers):
            ks = []
            vs = []
            for s, p_left in zip(states, pad_left):
                layer = s.cache.layers[layer_idx]
                k = layer.keys
                v = layer.values
                if p_left > 0:
                    k = F.pad(k, (0, 0, p_left, 0))
                    v = F.pad(v, (0, 0, p_left, 0))
                ks.append(k)
                vs.append(v)
            merged_cache.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), layer_idx)

        input_ids = torch.tensor([[s.last_token_id] for s in states], dtype=torch.long, device=dev)
        position_ids = torch.tensor([[L] for L in cur_lengths], dtype=torch.long, device=dev)
        cache_position = torch.tensor([max_len], dtype=torch.long, device=dev)
        attention_mask = torch.ones((len(states), max_len + 1), dtype=torch.long, device=dev)
        for i, p_left in enumerate(pad_left):
            if p_left > 0:
                attention_mask[i, :p_left] = 0

        with self._lock, torch.no_grad():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache_position=cache_position,
                past_key_values=merged_cache,
                use_cache=True,
            )
            logits_last = outputs.logits[:, -1, :]
            next_tokens = [self._sample_next_token(logits_last[i], s.temperature) for i, s in enumerate(states)]

        step_outputs: list[StepOutput] = []
        for i, (s, tok_id, p_left) in enumerate(zip(states, next_tokens, pad_left)):
            out = self._finalize_token(s, tok_id)
            step_outputs.append(out)
            if not s.finished:
                new_cache = self._DynamicCache()
                for layer_idx in range(num_layers):
                    ml = merged_cache.layers[layer_idx]
                    k_i = ml.keys[i : i + 1, :, p_left:, :].contiguous()
                    v_i = ml.values[i : i + 1, :, p_left:, :].contiguous()
                    new_cache.update(k_i, v_i, layer_idx)
                s.cache = new_cache
            else:
                s.cache = None

        del merged_cache
        return step_outputs

    def release(self, state: SequenceState) -> None:
        state.cache = None
