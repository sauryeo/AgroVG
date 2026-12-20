from __future__ import annotations

import os
from pathlib import Path

import torch

try:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
except ImportError as exc:  # pragma: no cover - only hit in incomplete runtime envs
    raise ImportError(
        "Qwen3-VL requires a recent Hugging Face transformers build. "
        "Install it with: pip install transformers>=4.57 accelerate pillow"
    ) from exc


def _resolve_model_name(model_name: str) -> str:
    path = Path(model_name).expanduser()
    if path.exists():
        return str(path)
    return model_name


def _resolve_processor_source(model_name: str) -> str:
    override = os.environ.get("AGROVG_QWEN3_VL_PROCESSOR")
    if override:
        return override

    name = Path(model_name).name.lower()
    if "32b" in name:
        return "Qwen/Qwen3-VL-32B-Instruct"
    return "Qwen/Qwen3-VL-8B-Instruct"


class Qwen3VLClient:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        prompt: str | None = None,
        max_new_tokens: int = 256,
    ) -> None:
        model_name = _resolve_model_name(model_name)
        processor_source = _resolve_processor_source(model_name)
        self.max_new_tokens = max_new_tokens

        self.processor = AutoProcessor.from_pretrained(processor_source, trust_remote_code=True)

        model_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        try:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                attn_implementation="flash_attention_2",
                **model_kwargs,
            ).eval()
        except Exception:
            # Fall back when flash-attn is unavailable on the target server.
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                **model_kwargs,
            ).eval()

        self.prompt = prompt
        self.contents = ""
        self.image_path: str | None = None
        self.clear_contents()

    def add_image(self, image_path: str) -> None:
        self.image_path = image_path

    def add_message(self, message: str) -> None:
        if not self.contents:
            self.contents = message
        else:
            self.contents = f"{self.contents} {message}"

    def clear_contents(self) -> None:
        self.image_path = None
        self.contents = self.prompt or ""

    def change_prompt(self, new_prompt: str) -> None:
        self.prompt = new_prompt
        self.clear_contents()

    def get_response(self) -> str:
        if not self.contents:
            raise ValueError("Prompt text is not set, please use the add_message method to add it.")
        if not self.image_path:
            raise ValueError("Image not added, please use the add_image method to add an image.")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": self.image_path},
                    {"type": "text", "text": self.contents},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = {
            key: value.to(self.model.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return output_text.strip()
