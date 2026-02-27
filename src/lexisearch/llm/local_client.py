from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    raise RuntimeError(
        "transformers and torch are required for local Qwen inference. "
        "Install with: pip install transformers torch"
    ) from exc

from lexisearch.llm.base import LLMClient, LLMResponse


@dataclass(frozen=True)
class LocalModelConfig:
    model_path: str
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True


class LocalModelClient(LLMClient):
    """Local chat client backed by Hugging Face transformers."""

    def __init__(self, config: LocalModelConfig) -> None:
        self.config = config
        model_ref = Path(config.model_path)
        model_dir = model_ref if model_ref.is_dir() else model_ref.parent

        if not (model_dir / "config.json").exists():
            raise RuntimeError(
                "Local model folder is incomplete.\n"
                f"Folder: {model_dir}\n"
                "Expected at least config.json and tokenizer files from a full HF model export."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model = self.model.to("cpu")

    def generate(self, *, system: str, user: str) -> LLMResponse:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self.tokenizer([prompt], return_tensors="pt")
        if torch.cuda.is_available():
            model_inputs = model_inputs.to(self.model.device)

        with torch.no_grad():
            generated = self.model.generate(
                **model_inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        input_len = model_inputs.input_ids.shape[1]
        completion_ids = generated[0][input_len:]
        text = self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        return LLMResponse(text=text)
