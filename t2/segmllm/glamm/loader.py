"""Load the official GLaMM RefSeg model from a cleaned external runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional


def parse_cuda_index(device: str) -> int:
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    raise ValueError("GLaMM runner only supports CUDA devices, e.g. --device cuda:0")


def register_glamm_repo(glamm_repo: Optional[Path]) -> Path:
    if glamm_repo is None:
        raise ValueError("Missing --glamm-repo. Point it to a local clone of the official GLaMM repository.")
    repo = glamm_repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"GLaMM repo does not exist: {repo}")
    if not (repo / "model" / "GLaMM.py").exists():
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official GLaMM repo."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def import_glamm_modules(glamm_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_glamm_repo(glamm_repo)
    try:
        import cv2
        import torch
        import torch.nn.functional as F
        from transformers import CLIPImageProcessor, AutoTokenizer, LlamaTokenizer

        from model.GLaMM import GLaMMForCausalLM
        from model.SAM.utils.transforms import ResizeLongestSide
        from model.llava import conversation as conversation_lib
        from model.llava.mm_utils import tokenizer_image_token
        from tools.utils import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            IMAGE_TOKEN_INDEX,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import GLaMM runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --glamm-repo and install the official GLaMM runtime dependencies."
        ) from exc

    return {
        "repo": repo,
        "cv2": cv2,
        "torch": torch,
        "F": F,
        "AutoTokenizer": AutoTokenizer,
        "LlamaTokenizer": LlamaTokenizer,
        "CLIPImageProcessor": CLIPImageProcessor,
        "GLaMMForCausalLM": GLaMMForCausalLM,
        "ResizeLongestSide": ResizeLongestSide,
        "conversation_lib": conversation_lib,
        "tokenizer_image_token": tokenizer_image_token,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
        "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
    }


def token_id_or_add(tokenizer: Any, token: str) -> int:
    vocab = tokenizer.get_vocab()
    if token in vocab:
        return int(vocab[token])
    tokenizer.add_tokens([token], special_tokens=True)
    return int(tokenizer(token, add_special_tokens=False).input_ids[0])


def load_glamm(
    glamm_repo: Optional[Path],
    model_path: Path,
    device: str,
    precision: str,
    image_size: int,
    model_max_length: int,
    vision_tower_name: str,
    vision_pretrained: Optional[Path],
    conv_type: str,
    use_mm_start_end: bool,
    mm_vision_select_layer: int,
    mm_vision_select_feature: str,
    pretrain_mm_mlp_adapter: Optional[Path],
) -> Dict[str, Any]:
    if model_path is None:
        raise ValueError("Missing --model-path. Point it to your local GLaMM-RefSeg directory.")

    modules = import_glamm_modules(glamm_repo)
    torch = modules["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GLaMM runner.")
    cuda_index = parse_cuda_index(device)
    torch.cuda.set_device(cuda_index)
    cuda_device = torch.device(f"cuda:{cuda_index}")

    resolved_model_path = model_path.resolve() if model_path.exists() else model_path
    tokenizer_kwargs = {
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

    bbox_token_idx = token_id_or_add(tokenizer, "<bbox>")
    seg_token_idx = token_id_or_add(tokenizer, "[SEG]")
    bop_token_idx = token_id_or_add(tokenizer, "<p>")
    eop_token_idx = token_id_or_add(tokenizer, "</p>")

    if precision == "bf16":
        torch_dtype = torch.bfloat16
    elif precision == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        "seg_token_idx": seg_token_idx,
        "bbox_token_idx": bbox_token_idx,
        "eop_token_idx": eop_token_idx,
        "bop_token_idx": bop_token_idx,
        "use_mm_start_end": use_mm_start_end,
        "mm_vision_tower": vision_tower_name,
        "mm_vision_module": vision_tower_name,
        "vision_tower": vision_tower_name,
        "vision_module": vision_tower_name,
    }
    if vision_pretrained is not None:
        if not vision_pretrained.exists():
            raise FileNotFoundError(f"SAM vision checkpoint does not exist: {vision_pretrained}")
        model_kwargs["vision_pretrained"] = str(vision_pretrained.resolve())

    model = modules["GLaMMForCausalLM"].from_pretrained(
        str(resolved_model_path),
        **model_kwargs,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    cfg = model.get_model().config
    cfg.vision_tower = vision_tower_name
    cfg.mm_vision_tower = vision_tower_name
    cfg.mm_vision_select_layer = mm_vision_select_layer
    cfg.mm_vision_select_feature = mm_vision_select_feature
    cfg.pretrain_mm_mlp_adapter = (
        str(pretrain_mm_mlp_adapter.resolve())
        if pretrain_mm_mlp_adapter is not None and pretrain_mm_mlp_adapter.exists()
        else None
    )
    cfg.with_region = True
    cfg.use_mm_start_end = use_mm_start_end
    cfg.mm_use_im_start_end = use_mm_start_end

    model.get_model().initialize_vision_modules(cfg)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=cuda_device)

    if precision == "bf16":
        model = model.bfloat16().cuda()
    elif precision == "fp16":
        model = model.half().cuda()
    else:
        model = model.float().cuda()

    model.eval()
    clip_image_processor = modules["CLIPImageProcessor"].from_pretrained(vision_tower_name)
    transform = modules["ResizeLongestSide"](image_size)
    modules["conversation_lib"].default_conversation = modules["conversation_lib"].conv_templates[conv_type]

    return {
        **modules,
        "model": model,
        "tokenizer": tokenizer,
        "clip_image_processor": clip_image_processor,
        "transform": transform,
        "torch_dtype": torch_dtype,
        "cuda_index": cuda_index,
        "model_path": resolved_model_path,
        "vision_tower": vision_tower_name,
        "vision_pretrained": vision_pretrained,
        "conv_type": conv_type,
        "use_mm_start_end": use_mm_start_end,
    }
