"""Load the official PixelLM model from a cleaned external runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional


def parse_cuda_index(device: str) -> int:
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    raise ValueError("PixelLM runner only supports CUDA devices, e.g. --device cuda:0")


def register_pixellm_repo(pixellm_repo: Optional[Path]) -> Path:
    if pixellm_repo is None:
        raise ValueError("Missing --pixellm-repo. Point it to a local clone of the official PixelLM repository.")
    repo = pixellm_repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"PixelLM repo does not exist: {repo}")
    if not (repo / "chat.py").exists() or not (repo / "model" / "PixelLM.py").exists():
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official PixelLM repo."
        )
    sys.path.insert(0, str(repo))
    return repo


def import_pixellm_modules(pixellm_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_pixellm_repo(pixellm_repo)
    try:
        import cv2
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizer

        from model.PixelLM import PixelLMForCausalLM
        from model.llava import conversation as conversation_lib
        from model.llava.mm_utils import tokenizer_image_token
        from model.segment_anything.utils.transforms import ResizeLongestSide
        from utils.utils import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            IMAGE_TOKEN_INDEX,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import PixelLM runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --pixellm-repo and install the official PixelLM runtime dependencies, "
            "for example `pip install -r <PIXELLM_REPO>/requirements.txt`."
        ) from exc

    return {
        "repo": repo,
        "cv2": cv2,
        "torch": torch,
        "F": F,
        "AutoTokenizer": AutoTokenizer,
        "LlamaTokenizer": LlamaTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "CLIPImageProcessor": CLIPImageProcessor,
        "PixelLMForCausalLM": PixelLMForCausalLM,
        "conversation_lib": conversation_lib,
        "tokenizer_image_token": tokenizer_image_token,
        "ResizeLongestSide": ResizeLongestSide,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
        "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
    }


def load_pixellm(
    pixellm_repo: Optional[Path],
    model_path: Path,
    device: str,
    precision: str,
    load_in_8bit: bool,
    load_in_4bit: bool,
    image_size: int,
    model_max_length: int,
    vision_tower_name: str,
    preprocessor_config: Optional[Path],
    conv_type: str,
    seg_token_num: int,
    image_feature_scale_num: int,
    pad_train_clip_images: bool,
    resize_vision_tower: bool,
    resize_vision_tower_size: int,
    vision_tower_for_mask: bool,
    separate_mm_projector: bool,
) -> Dict[str, Any]:
    if model_path is None:
        raise ValueError("Missing --model-path. Point it to PixelLM hf_model.")
    if load_in_8bit and load_in_4bit:
        raise ValueError("Use only one of --load-in-8bit or --load-in-4bit.")

    modules = import_pixellm_modules(pixellm_repo)
    torch = modules["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this PixelLM runner.")
    cuda_index = parse_cuda_index(device)
    torch.cuda.set_device(cuda_index)
    cuda_device = torch.device(f"cuda:{cuda_index}")

    resolved_model_path = model_path.resolve() if model_path.exists() else model_path
    tokenizer_model = resolved_model_path / "tokenizer.model"
    if not tokenizer_model.exists():
        raise FileNotFoundError(
            "PixelLM tokenizer.model is missing. The checkpoint directory must contain "
            f"{tokenizer_model}. Download hf_model/tokenizer.model and other tokenizer "
            "sidecar files before running PixelLM."
        )
    tokenizer_kwargs = {
        "cache_dir": None,
        "model_max_length": model_max_length,
        "padding_side": "right",
        "use_fast": False,
    }
    try:
        tokenizer = modules["AutoTokenizer"].from_pretrained(
            str(resolved_model_path),
            **tokenizer_kwargs,
        )
    except KeyError as exc:
        if "LlavaConfig" not in repr(exc):
            raise
        tokenizer = modules["LlamaTokenizer"].from_pretrained(
            str(resolved_model_path),
            **tokenizer_kwargs,
        )
    tokenizer.pad_token = tokenizer.unk_token

    total_seg_tokens = seg_token_num * image_feature_scale_num
    if total_seg_tokens == 1:
        tokenizer.add_tokens("[SEG]")
        seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    else:
        new_tokens = [f"[SEG{i}]" for i in range(total_seg_tokens)]
        tokenizer.add_tokens(new_tokens)
        seg_token_idx = [
            tokenizer(token, add_special_tokens=False).input_ids[0]
            for token in new_tokens
        ]

    if precision == "bf16":
        torch_dtype = torch.bfloat16
    elif precision == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "seg_token_num": seg_token_num,
        "image_feature_scale_num": image_feature_scale_num,
        "pad_train_clip_images": pad_train_clip_images,
        "resize_vision_tower": resize_vision_tower,
        "resize_vision_tower_size": resize_vision_tower_size,
        "vision_tower_for_mask": vision_tower_for_mask,
        "separate_mm_projector": separate_mm_projector,
    }
    if load_in_4bit:
        model_kwargs.update(
            {
                "torch_dtype": torch.float16,
                "load_in_4bit": True,
                "quantization_config": modules["BitsAndBytesConfig"](
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_skip_modules=["visual_model"],
                ),
            }
        )
    elif load_in_8bit:
        model_kwargs.update(
            {
                "torch_dtype": torch.float16,
                "quantization_config": modules["BitsAndBytesConfig"](
                    llm_int8_skip_modules=["visual_model"],
                    load_in_8bit=True,
                ),
            }
        )

    model = modules["PixelLMForCausalLM"].from_pretrained(
        str(resolved_model_path),
        low_cpu_mem_usage=True,
        vision_tower=vision_tower_name,
        seg_token_idx=seg_token_idx,
        **model_kwargs,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype)

    if precision == "bf16":
        model = model.bfloat16().cuda()
    elif precision == "fp16" and not load_in_4bit and not load_in_8bit:
        model = model.half().cuda()
    elif precision == "fp32":
        model = model.float().cuda()

    model.get_model().get_vision_tower().to(device=cuda_device)

    if preprocessor_config is not None:
        processor_source = str(preprocessor_config.resolve())
    else:
        processor_source = model.config.vision_tower
    clip_image_processor = modules["CLIPImageProcessor"].from_pretrained(processor_source)
    transform = modules["ResizeLongestSide"](image_size)
    transform_clip = None
    if pad_train_clip_images:
        transform_clip = modules["ResizeLongestSide"](clip_image_processor.size["shortest_edge"])
    model.eval()

    return {
        **modules,
        "model": model,
        "tokenizer": tokenizer,
        "clip_image_processor": clip_image_processor,
        "transform": transform,
        "transform_clip": transform_clip,
        "torch_dtype": torch_dtype,
        "cuda_index": cuda_index,
        "model_path": resolved_model_path,
        "preprocessor_config": preprocessor_config,
        "conv_type": conv_type,
    }
