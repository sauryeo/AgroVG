from __future__ import annotations

from pathlib import Path

try:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
except ImportError as exc:  # pragma: no cover - depends on the runtime image
    raise ImportError(
        "InternVL3.5 requires torch and Hugging Face transformers with InternVL support. "
        "Install them with: pip install torch 'transformers>=4.52.1' accelerate pillow"
    ) from exc


def _resolve_model_name(model_name: str) -> str:
    path = Path(model_name).expanduser()
    if path.exists():
        if path.is_file():
            return str(path.parent)
        return str(path)
    return model_name


def _get_model_device(model: torch.nn.Module) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    return next(model.parameters()).device


class InternVL35Client:
    def __init__(
        self,
        model_name: str = "OpenGVLab/InternVL3_5-8B-HF",
        prompt: str | None = None,
        max_new_tokens: int = 256,
    ) -> None:
        model_name = _resolve_model_name(model_name)
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt
        self.contents = ""
        self.image_path: str | None = None

        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        model_kwargs = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        self.model = None
        load_attempts = [
            {"use_flash_attn": True},
            {"attn_implementation": "flash_attention_2"},
            {},
        ]
        last_error: Exception | None = None
        for extra_kwargs in load_attempts:
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(
                    model_name,
                    **extra_kwargs,
                    **model_kwargs,
                ).eval()
                break
            except Exception as exc:
                last_error = exc
        if self.model is None:
            raise RuntimeError(f"Failed to load InternVL3.5 from {model_name}") from last_error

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
                    {"type": "image", "path": self.image_path},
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
        model_device = _get_model_device(self.model)
        inputs = {
            key: value.to(model_device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        tokenizer = getattr(self.processor, "tokenizer", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "eos_token_id", None)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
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
