from __future__ import annotations

import time
from dataclasses import dataclass

from inferenceforge.backends.base import GenerationRequest, GenerationResult, InferenceBackend


class TransformersBackend(InferenceBackend):
    """Real PyTorch/HuggingFace backend supporting CPU/GPU and optional LoRA adapters.

    Supports static batching via left padding, proper attention masks, EOS handling,
    and index-aligned demultiplexing.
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

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_mock(self) -> bool:
        return False

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer(text, add_special_tokens=True)["input_ids"])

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
        ).to(self._model.device)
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

        for idx, req in enumerate(requests):
            gen_ids = outputs[idx][prompt_padded_len:][: req.max_tokens]
            pad_id = self._tokenizer.pad_token_id
            hit_eos = False
            # Count generated tokens only up to the first EOS or trailing pad token
            cut = int(gen_ids.numel())
            ids_list = gen_ids.tolist()
            for pos, tok_id in enumerate(ids_list):
                if eos_id is not None and tok_id == eos_id:
                    hit_eos = True
                    cut = pos + 1
                    break
                if pad_id is not None and tok_id == pad_id and pos > 0:
                    cut = pos
                    break
            gen_ids = gen_ids[:cut]
            text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            p_tok = int(encoded["attention_mask"][idx].sum().item())
            c_tok = int(gen_ids.numel())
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
