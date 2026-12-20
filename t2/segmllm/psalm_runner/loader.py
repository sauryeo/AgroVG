"""Load the official PSALM model from a cleaned external runtime."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass
class PsalmModelArgs:
    model_map_name: str = "psalm"
    seg_task: str = "referring"


def register_psalm_repo(psalm_repo: Optional[Path]) -> Path:
    if psalm_repo is None:
        raise ValueError("Missing --psalm-repo. Point it to a local clone of the official PSALM repository.")
    repo = psalm_repo.expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"PSALM repo does not exist: {repo}")
    required = [
        repo / "psalm" / "model" / "builder.py",
        repo / "psalm" / "model" / "language_model" / "llava_phi.py",
        repo / "psalm" / "mask_config",
        repo / "psalm" / "train" / "train_datasets.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official PSALM repo. Missing: {missing}"
        )

    loaded = sys.modules.get("psalm")
    if loaded is not None:
        loaded_file = Path(str(getattr(loaded, "__file__", ""))).resolve()
        if repo not in loaded_file.parents:
            raise RuntimeError(
                "A different 'psalm' package is already imported. Start a fresh Python process "
                f"or put {repo} first on PYTHONPATH."
            )

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def import_psalm_modules(psalm_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_psalm_repo(psalm_repo)
    try:
        import numpy as np
        import torch
        from PIL import Image

        from psalm import conversation as conversation_lib
        from psalm.constants import (
            CLS_TOKEN_INDEX,
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_REGION_TOKEN,
            DEFAULT_SEG_TOKEN,
            IGNORE_INDEX,
            IMAGE_TOKEN_INDEX,
            REFER_TOKEN_INDEX,
            REGION_TOKEN_INDEX,
            SEG_TOKEN_INDEX,
        )
        from psalm.mm_utils import get_model_name_from_path
        from psalm.model.builder import load_pretrained_model
        from psalm.train.train_datasets import DataCollatorForCOCODatasetV2
        from psalm.utils import disable_torch_init
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import PSALM runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --psalm-repo and install the official PSALM runtime dependencies."
        ) from exc

    return {
        "repo": repo,
        "np": np,
        "torch": torch,
        "Image": Image,
        "conversation_lib": conversation_lib,
        "DataCollatorForCOCODatasetV2": DataCollatorForCOCODatasetV2,
        "disable_torch_init": disable_torch_init,
        "get_model_name_from_path": get_model_name_from_path,
        "load_pretrained_model": load_pretrained_model,
        "IGNORE_INDEX": IGNORE_INDEX,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
        "SEG_TOKEN_INDEX": SEG_TOKEN_INDEX,
        "CLS_TOKEN_INDEX": CLS_TOKEN_INDEX,
        "REGION_TOKEN_INDEX": REGION_TOKEN_INDEX,
        "REFER_TOKEN_INDEX": REFER_TOKEN_INDEX,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "DEFAULT_SEG_TOKEN": DEFAULT_SEG_TOKEN,
        "DEFAULT_REGION_TOKEN": DEFAULT_REGION_TOKEN,
    }


def parse_device(torch: Any, device: str) -> Tuple[Any, Optional[int]]:
    if device == "cpu":
        return torch.device("cpu"), None
    if device == "cuda":
        cuda_index = 0
    elif device.startswith("cuda:"):
        cuda_index = int(device.split(":", 1)[1])
    else:
        raise ValueError("PSALM device must be cpu, cuda, or cuda:N.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for PSALM but torch.cuda is unavailable.")
    torch.cuda.set_device(cuda_index)
    return torch.device(f"cuda:{cuda_index}"), cuda_index


def resolve_mask_config_path(repo: Path, mask_config: Path) -> Path:
    cfg = mask_config.expanduser()
    if not cfg.is_absolute():
        cfg = repo / cfg
    cfg = cfg.resolve()
    if not cfg.exists():
        raise FileNotFoundError(f"PSALM mask config does not exist: {cfg}")
    return cfg


def resolve_model_path(model_path: Path) -> Path:
    model = model_path.expanduser().resolve()
    if not model.exists():
        raise FileNotFoundError(f"PSALM model path does not exist: {model}")
    return model


def resolve_dtype(torch: Any, precision: str) -> Any:
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    raise ValueError("PSALM precision must be fp32, fp16, or bf16.")


def configure_tokenizer(tokenizer: Any, context_len: int) -> None:
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise RuntimeError("PSALM tokenizer has no pad/eos/unk token.")
    if getattr(tokenizer, "model_max_length", None) is None or tokenizer.model_max_length > 100000:
        tokenizer.model_max_length = context_len


def load_psalm(
    psalm_repo: Optional[Path],
    model_path: Path,
    mask_config: Path,
    device: str,
    precision: str,
    model_map_name: str,
    version: str,
) -> Dict[str, Any]:
    modules = import_psalm_modules(psalm_repo)
    torch = modules["torch"]
    repo = modules["repo"]
    cuda_device, cuda_index = parse_device(torch, device)
    dtype = resolve_dtype(torch, precision)
    model_dir = resolve_model_path(model_path)
    cfg = resolve_mask_config_path(repo, mask_config)

    modules["disable_torch_init"]()
    model_name = modules["get_model_name_from_path"](str(model_dir))
    tokenizer, model, image_processor, context_len = modules["load_pretrained_model"](
        str(model_dir),
        None,
        model_name,
        model_args=PsalmModelArgs(model_map_name=model_map_name, seg_task="referring"),
        mask_config=str(cfg),
        device=str(cuda_device),
    )
    configure_tokenizer(tokenizer, context_len)
    model = model.to(device=cuda_device, dtype=dtype).eval()

    conversation_lib = modules["conversation_lib"]
    if version not in conversation_lib.conv_templates:
        raise KeyError(f"Unknown PSALM conversation template '{version}'.")
    conversation_lib.default_conversation = conversation_lib.conv_templates[version]

    data_collator = modules["DataCollatorForCOCODatasetV2"](tokenizer=tokenizer)

    return {
        **modules,
        "model": model,
        "tokenizer": tokenizer,
        "image_processor": image_processor,
        "data_collator": data_collator,
        "device": cuda_device,
        "cuda_index": cuda_index,
        "dtype": dtype,
        "precision": precision,
        "model_path": model_dir,
        "mask_config": cfg,
        "model_map_name": model_map_name,
        "model_name": model_name,
        "version": version,
        "context_len": context_len,
    }
