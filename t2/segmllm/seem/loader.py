"""Load the official SEEM model from a cleaned external runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def register_seem_repo(seem_repo: Optional[Path]) -> Path:
    if seem_repo is None:
        raise ValueError("Missing --seem-repo. Point it to a local clone of the official SEEM repository.")
    repo = seem_repo.expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"SEEM repo does not exist: {repo}")
    required = [
        repo / "modeling" / "BaseModel.py",
        repo / "modeling" / "architectures" / "seem_model_v1.py",
        repo / "utils" / "arguments.py",
        repo / "configs" / "seem",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official SEEM repo. Missing: {missing}"
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def import_seem_modules(seem_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_seem_repo(seem_repo)
    try:
        import numpy as np
        import torch
        from PIL import Image
        from torchvision import transforms

        from modeling import build_model
        from modeling.BaseModel import BaseModel
        from utils.arguments import load_opt_from_config_files
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import SEEM runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --seem-repo and install the official SEEM runtime dependencies."
        ) from exc

    return {
        "repo": repo,
        "np": np,
        "torch": torch,
        "Image": Image,
        "transforms": transforms,
        "BaseModel": BaseModel,
        "build_model": build_model,
        "load_opt_from_config_files": load_opt_from_config_files,
    }


def parse_device(torch: Any, device: str) -> Tuple[Any, Optional[int]]:
    if device == "cpu":
        return torch.device("cpu"), None
    if device == "cuda":
        cuda_index = 0
    elif device.startswith("cuda:"):
        cuda_index = int(device.split(":", 1)[1])
    else:
        raise ValueError("SEEM device must be cpu, cuda, or cuda:N.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for SEEM but torch.cuda is unavailable.")
    torch.cuda.set_device(cuda_index)
    return torch.device(f"cuda:{cuda_index}"), cuda_index


def resolve_config_path(repo: Path, config_file: Path) -> Path:
    cfg = config_file.expanduser()
    if not cfg.is_absolute():
        cfg = repo / cfg
    cfg = cfg.resolve()
    if not cfg.exists():
        raise FileNotFoundError(f"SEEM config file does not exist: {cfg}")
    return cfg


def resolve_checkpoint_path(checkpoint_path: Path) -> Path:
    ckpt = checkpoint_path.expanduser().resolve()
    if ckpt.is_dir():
        candidates = sorted(ckpt.glob("seem*.pt")) + sorted(ckpt.glob("*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No SEEM .pt checkpoint found under: {ckpt}")
        return candidates[0]
    if not ckpt.exists():
        raise FileNotFoundError(f"SEEM checkpoint does not exist: {ckpt}")
    return ckpt


def set_nested(opt: Dict[str, Any], keys: Tuple[str, ...], value: Any) -> None:
    cur = opt
    for key in keys[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[keys[-1]] = value


def load_seem(
    seem_repo: Optional[Path],
    checkpoint_path: Path,
    config_file: Path,
    device: str,
    tokenizer_path: Optional[Path],
    resize_short_side: int,
) -> Dict[str, Any]:
    modules = import_seem_modules(seem_repo)
    torch = modules["torch"]
    repo = modules["repo"]
    cuda_device, cuda_index = parse_device(torch, device)
    ckpt = resolve_checkpoint_path(checkpoint_path)
    cfg = resolve_config_path(repo, config_file)

    opt = modules["load_opt_from_config_files"]([str(cfg)])
    opt["RESUME_FROM"] = str(ckpt)
    opt["base_path"] = str(repo)
    opt["device"] = cuda_device
    if tokenizer_path is not None:
        tokenizer = tokenizer_path.expanduser().resolve()
        if not tokenizer.exists():
            raise FileNotFoundError(f"SEEM tokenizer path does not exist: {tokenizer}")
        set_nested(opt, ("MODEL", "TEXT", "PRETRAINED_TOKENIZER"), str(tokenizer))

    model = modules["BaseModel"](opt, modules["build_model"](opt)).from_pretrained(str(ckpt))
    model = model.to(cuda_device).eval()

    try:
        model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
            ["background", "background"],
            is_eval=False,
        )
    except Exception:
        pass

    transform = modules["transforms"].Compose(
        [
            modules["transforms"].Resize(
                resize_short_side,
                interpolation=modules["Image"].BICUBIC,
            )
        ]
    )

    return {
        **modules,
        "model": model,
        "opt": opt,
        "device": cuda_device,
        "cuda_index": cuda_index,
        "checkpoint_path": ckpt,
        "config_file": cfg,
        "tokenizer_path": tokenizer_path.expanduser().resolve() if tokenizer_path else None,
        "resize_short_side": resize_short_side,
        "transform": transform,
    }
