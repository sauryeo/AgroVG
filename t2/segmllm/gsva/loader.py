"""Load the official GSVA model from a cleaned external runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional


def parse_cuda_index(device: str) -> int:
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    raise ValueError("GSVA runner only supports CUDA devices, e.g. --device cuda:0")


def register_gsva_repo(gsva_repo: Optional[Path]) -> Path:
    if gsva_repo is None:
        raise ValueError("Missing --gsva-repo. Point it to a local clone of the official GSVA repository.")
    repo = gsva_repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"GSVA repo does not exist: {repo}")
    if not (repo / "model" / "modeling_lisa_gsva.py").exists():
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official GSVA repo."
        )
    sys.path.insert(0, str(repo))
    return repo


def import_gsva_modules(gsva_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_gsva_repo(gsva_repo)
    try:
        import cv2
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer, CLIPImageProcessor, LlamaTokenizer

        from model import LisaGSVAForCausalLM, add_task_tokens, init_vision_seg_for_model
        from model.llava import conversation as conversation_lib
        from model.llava.constants import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            IGNORE_INDEX,
            IMAGE_TOKEN_INDEX,
        )
        from model.llava.mm_utils import tokenizer_image_token
        from model.segment_anything import ResizeLongestSide
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import GSVA runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --gsva-repo and install the official GSVA runtime dependencies."
        ) from exc

    return {
        "repo": repo,
        "cv2": cv2,
        "torch": torch,
        "F": F,
        "AutoTokenizer": AutoTokenizer,
        "LlamaTokenizer": LlamaTokenizer,
        "CLIPImageProcessor": CLIPImageProcessor,
        "LisaGSVAForCausalLM": LisaGSVAForCausalLM,
        "add_task_tokens": add_task_tokens,
        "init_vision_seg_for_model": init_vision_seg_for_model,
        "conversation_lib": conversation_lib,
        "tokenizer_image_token": tokenizer_image_token,
        "ResizeLongestSide": ResizeLongestSide,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
        "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
        "IGNORE_INDEX": IGNORE_INDEX,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
    }


def torch_load_state_dict(torch: Any, weight_path: Path) -> Dict[str, Any]:
    try:
        return torch.load(str(weight_path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(weight_path), map_location="cpu")


def load_gsva(
    gsva_repo: Optional[Path],
    mllm_model_path: Path,
    tokenizer_path: Optional[Path],
    weight_path: Path,
    segmentation_model_path: Path,
    device: str,
    precision: str,
    image_size: int,
    model_max_length: int,
    vision_tower_name: str,
    use_mm_start_end: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_target_modules: str,
    ce_loss_weight: float,
    dice_loss_weight: float,
    bce_loss_weight: float,
    out_dim: int,
) -> Dict[str, Any]:
    if mllm_model_path is None:
        raise ValueError("Missing --mllm-model-path for the LLaVA/Llama2 base model.")
    if weight_path is None:
        raise ValueError("Missing --weight for the GSVA .bin checkpoint.")
    if segmentation_model_path is None:
        raise ValueError("Missing --segmentation-model-path for SAM.")
    if not weight_path.exists():
        raise FileNotFoundError(f"GSVA weight does not exist: {weight_path}")
    if not segmentation_model_path.exists():
        raise FileNotFoundError(f"SAM checkpoint does not exist: {segmentation_model_path}")

    modules = import_gsva_modules(gsva_repo)
    torch = modules["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GSVA runner.")
    cuda_index = parse_cuda_index(device)
    torch.cuda.set_device(cuda_index)
    cuda_device = torch.device(f"cuda:{cuda_index}")

    resolved_mllm_path = (
        mllm_model_path.resolve() if mllm_model_path.exists() else mllm_model_path
    )
    tokenizer_kwargs = {
        "cache_dir": None,
        "model_max_length": model_max_length,
        "padding_side": "right",
        "use_fast": False,
    }
    if tokenizer_path is not None:
        resolved_tokenizer_path = tokenizer_path.resolve()
        if not resolved_tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer directory does not exist: {resolved_tokenizer_path}")
        tokenizer_model = resolved_tokenizer_path / "tokenizer.model"
        if not tokenizer_model.exists():
            raise FileNotFoundError(
                "GSVA tokenizer.model is missing. The tokenizer directory must contain "
                f"{tokenizer_model}."
            )
        tokenizer = modules["LlamaTokenizer"].from_pretrained(
            str(resolved_tokenizer_path),
            **tokenizer_kwargs,
        )
    else:
        try:
            tokenizer = modules["AutoTokenizer"].from_pretrained(
                str(resolved_mllm_path),
                **tokenizer_kwargs,
            )
        except KeyError as exc:
            if "LlavaConfig" not in repr(exc):
                raise
            tokenizer = modules["LlamaTokenizer"].from_pretrained(
                str(resolved_mllm_path),
                **tokenizer_kwargs,
            )

    if precision == "bf16":
        torch_dtype = torch.bfloat16
    elif precision == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    gsva_args = SimpleNamespace(
        use_mm_start_end=use_mm_start_end,
        local_rank=cuda_index,
        torch_dtype=torch_dtype,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_target_modules=lora_target_modules,
        eval_only=True,
    )
    tokenizer, gsva_args = modules["add_task_tokens"](tokenizer, gsva_args)

    model = modules["LisaGSVAForCausalLM"].from_pretrained(
        str(resolved_mllm_path),
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
        train_mask_decoder=True,
        out_dim=out_dim,
        ce_loss_weight=ce_loss_weight,
        dice_loss_weight=dice_loss_weight,
        bce_loss_weight=bce_loss_weight,
        seg_token_idx=gsva_args.seg_token_idx,
        rej_token_idx=gsva_args.rej_token_idx,
        segmentation_model_path=str(segmentation_model_path.resolve()),
        vision_tower=vision_tower_name,
        use_mm_start_end=use_mm_start_end,
        tokenizer=tokenizer,
    )
    model = modules["init_vision_seg_for_model"](model, tokenizer, gsva_args)

    state_dict = torch_load_state_dict(torch, weight_path.resolve())
    incompatible = model.load_state_dict(state_dict, strict=False)

    if precision == "bf16":
        model = model.bfloat16().cuda()
    elif precision == "fp16":
        model = model.half().cuda()
    else:
        model = model.float().cuda()
    model.get_model().get_vision_tower().to(device=cuda_device, dtype=torch_dtype)
    model.eval()

    clip_image_processor = modules["CLIPImageProcessor"].from_pretrained(
        model.config.vision_tower
    )
    transform = modules["ResizeLongestSide"](image_size)

    return {
        **modules,
        "model": model,
        "tokenizer": tokenizer,
        "clip_image_processor": clip_image_processor,
        "transform": transform,
        "torch_dtype": torch_dtype,
        "cuda_index": cuda_index,
        "mllm_model_path": resolved_mllm_path,
        "weight_path": weight_path.resolve(),
        "segmentation_model_path": segmentation_model_path.resolve(),
        "seg_token_idx": gsva_args.seg_token_idx,
        "rej_token_idx": gsva_args.rej_token_idx,
        "missing_keys": list(getattr(incompatible, "missing_keys", [])),
        "unexpected_keys": list(getattr(incompatible, "unexpected_keys", [])),
    }
