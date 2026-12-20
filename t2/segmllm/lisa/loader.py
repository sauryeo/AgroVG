"""Load the official LISA model from an external repository and checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional


def parse_cuda_index(device: str) -> int:
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    raise ValueError("LISA runner only supports CUDA devices, e.g. --device cuda:0")


def register_lisa_repo(lisa_repo: Optional[Path]) -> Path:
    if lisa_repo is None:
        raise ValueError("Missing --lisa-repo. Point it to a local clone of the official LISA repository.")
    repo = lisa_repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"LISA repo does not exist: {repo}")
    if not (repo / "chat.py").exists() or not (repo / "model").exists():
        raise FileNotFoundError(
            f"{repo} does not look like the official LISA repo. Expected chat.py and model/."
        )
    sys.path.insert(0, str(repo))
    return repo


def import_lisa_modules(lisa_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_lisa_repo(lisa_repo)
    try:
        import cv2
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor

        from model.LISA import LISAForCausalLM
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
            f"Failed to import LISA runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --lisa-repo and install the official LISA runtime dependencies, "
            "for example `pip install -r <LISA_REPO>/requirements.txt`."
        ) from exc

    return {
        "repo": repo,
        "cv2": cv2,
        "torch": torch,
        "F": F,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "CLIPImageProcessor": CLIPImageProcessor,
        "LISAForCausalLM": LISAForCausalLM,
        "conversation_lib": conversation_lib,
        "tokenizer_image_token": tokenizer_image_token,
        "ResizeLongestSide": ResizeLongestSide,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
        "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
    }


def load_lisa(
    lisa_repo: Optional[Path],
    model_path: Path,
    device: str,
    precision: str,
    load_in_8bit: bool,
    load_in_4bit: bool,
    use_deepspeed: bool,
    image_size: int,
    model_max_length: int,
    vision_tower_name: str,
    vision_pretrained: Optional[Path],
) -> Dict[str, Any]:
    if model_path is None:
        raise ValueError("Missing --model-path. Point it to your local LISA checkpoint directory.")
    if load_in_8bit and load_in_4bit:
        raise ValueError("Use only one of --load-in-8bit or --load-in-4bit.")

    modules = import_lisa_modules(lisa_repo)
    torch = modules["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this LISA runner.")
    cuda_index = parse_cuda_index(device)
    torch.cuda.set_device(cuda_index)
    cuda_device = torch.device(f"cuda:{cuda_index}")

    resolved_model_path = model_path.resolve() if model_path.exists() else model_path
    tokenizer = modules["AutoTokenizer"].from_pretrained(
        str(resolved_model_path),
        cache_dir=None,
        model_max_length=model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    if precision == "bf16":
        torch_dtype = torch.bfloat16
    elif precision == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
    if vision_pretrained is not None:
        model_kwargs["vision_pretrained"] = str(vision_pretrained)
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

    model = modules["LISAForCausalLM"].from_pretrained(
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
        if use_deepspeed:
            model.model.vision_tower = None
            import deepspeed

            model_engine = deepspeed.init_inference(
                model=model,
                dtype=torch.float16,
                replace_with_kernel_inject=True,
                replace_method="auto",
            )
            model = model_engine.module
            model.model.vision_tower = vision_tower.half().cuda()
        else:
            model = model.half().cuda()
    elif precision == "fp32":
        model = model.float().cuda()

    model.get_model().get_vision_tower().to(device=cuda_device)
    clip_image_processor = modules["CLIPImageProcessor"].from_pretrained(model.config.vision_tower)
    transform = modules["ResizeLongestSide"](image_size)
    model.eval()

    return {
        **modules,
        "model": model,
        "tokenizer": tokenizer,
        "clip_image_processor": clip_image_processor,
        "transform": transform,
        "torch_dtype": torch_dtype,
        "cuda_index": cuda_index,
        "model_path": resolved_model_path,
    }
