from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend


def trim_generated_ids(
    ids_list: list[int],
    max_tokens: int,
    eos_id: int | None,
    pad_id: int | None,
) -> tuple[list[int], bool]:
    """Trim generated token IDs up to max_tokens, first EOS, or trailing pad token.

    Returns (trimmed_ids, hit_eos).
    Standard HF/vLLM/OpenAI convention counts tokens up to and including the first EOS token.
    Never counts padding tokens emitted after EOS or by a shorter sequence in a batch.
    """
    sliced = ids_list[:max_tokens]
    for pos, tok_id in enumerate(sliced):
        if eos_id is not None and tok_id == eos_id:
            return sliced[: pos + 1], True
        if pad_id is not None and pad_id != eos_id and tok_id == pad_id:
            return sliced[:pos], False
    return sliced, False


class TransformersBackend(InferenceBackend):
    """Real PyTorch/HuggingFace backend supporting CPU/GPU, optional LoRA, 4-bit NF4, and streaming.

    Supports static batching via left padding, proper attention masks, EOS trimming,
    model-derived KV geometry, and cooperative token-level streaming cancellation.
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

        self._model_id = model_id if not adapter_path else f"{model_id}+{adapter_path}"
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs: dict = {"trust_remote_code": trust_remote_code}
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
        self._load_in_4bit = load_in_4bit

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_mock(self) -> bool:
        return False

    @property
    def supports_streaming(self) -> bool:
        return True

    def derive_kv_config(self) -> dict[str, int]:
        """Derive transformer KV-cache dimensions from the loaded model config."""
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

    def get_kv_config(self) -> dict[str, int] | None:
        return self.derive_kv_config()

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

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        if not requests:
            return []

        prompts = [r.prompt for r in requests]
        max_new_tokens = max(r.max_tokens for r in requests)
        temperature = requests[0].temperature

        t0 = time.perf_counter()
        encoded = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self._input_device())
        prompt_padded_len = encoded["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with self._torch.no_grad():
            outputs = self._model.generate(**encoded, **gen_kwargs)

        batch_ms = (time.perf_counter() - t0) * 1000.0
        results: list[GenerationResult] = []
        eos_id = self._tokenizer.eos_token_id
        pad_id = self._tokenizer.pad_token_id

        for idx, req in enumerate(requests):
            raw_ids = outputs[idx][prompt_padded_len:].tolist()
            trimmed, hit_eos = trim_generated_ids(raw_ids, req.max_tokens, eos_id, pad_id)
            text = self._tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            p_tok = int(encoded["attention_mask"][idx].sum().item())
            c_tok = len(trimmed)
            finish = "stop" if hit_eos else ("length" if c_tok >= req.max_tokens else "stop")
            results.append(
                GenerationResult(
                    request_id=req.request_id,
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
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        class _CancelCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return bool(cancel_event is not None and cancel_event.is_set())

        encoded = self._tokenizer(
            request.prompt,
            return_tensors="pt",
            truncation=True,
        ).to(self._input_device())

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs = {
            **encoded,
            "streamer": streamer,
            "max_new_tokens": request.max_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "do_sample": request.temperature > 0.0,
            "stopping_criteria": StoppingCriteriaList([_CancelCriteria()]),
        }
        if request.temperature > 0.0:
            gen_kwargs["temperature"] = request.temperature

        exc_holder: list[BaseException] = []

        def _run() -> None:
            try:
                with self._torch.no_grad():
                    self._model.generate(**gen_kwargs)
            except BaseException as exc:
                exc_holder.append(exc)
                streamer.end()

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        try:
            for chunk in streamer:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if chunk:
                    yield chunk
        finally:
            if cancel_event is not None and not thread.is_alive():
                pass
            thread.join()
        if exc_holder:
            raise exc_holder[0]
