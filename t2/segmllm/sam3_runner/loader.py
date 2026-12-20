"""Load the official SAM3 image model from a cleaned external runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def register_sam3_repo(sam3_repo: Optional[Path]) -> Path:
    if sam3_repo is None:
        raise ValueError("Missing --sam3-repo. Point it to a local clone of the official SAM3 repository.")
    repo = sam3_repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"SAM3 repo does not exist: {repo}")
    if not (repo / "sam3" / "model_builder.py").exists():
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official SAM3 repo."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def import_sam3_modules(sam3_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_sam3_repo(sam3_repo)
    try:
        import torch

        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import SAM3 runtime modules from {repo}. Original error: {repr(exc)}\n"
            "Check --sam3-repo and install the official SAM3 runtime dependencies, "
            "for example `pip install -e <SAM3_REPO>`."
        ) from exc

    return {
        "repo": repo,
        "torch": torch,
        "Sam3Processor": Sam3Processor,
        "build_sam3_image_model": build_sam3_image_model,
    }


def parse_device(torch: Any, device: str) -> Tuple[str, Optional[int]]:
    if device == "cpu":
        return "cpu", None
    if device == "cuda":
        cuda_index = 0
    elif device.startswith("cuda:"):
        cuda_index = int(device.split(":", 1)[1])
    else:
        raise ValueError("SAM3 device must be cpu, cuda, or cuda:N.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for SAM3 but torch.cuda is unavailable.")
    torch.cuda.set_device(cuda_index)
    # SAM3's official builder only moves the model when device == "cuda".
    return "cuda", cuda_index


def find_checkpoint(checkpoint_path: Optional[Path]) -> Optional[Path]:
    if checkpoint_path is None:
        return None
    ckpt = checkpoint_path.expanduser().resolve()
    if ckpt.is_dir():
        preferred_names = ("sam3.pt", "sam3.pth")
        for name in preferred_names:
            preferred = ckpt / name
            if preferred.exists():
                return preferred
        candidates = sorted(
            {*ckpt.glob("sam3*.pt"), *ckpt.glob("*.pt"), *ckpt.glob("*.pth")}
        )
        if not candidates:
            raise FileNotFoundError(
                f"No SAM3 checkpoint file found under directory: {ckpt}"
            )
        return candidates[0]
    if not ckpt.exists():
        raise FileNotFoundError(f"SAM3 checkpoint does not exist: {ckpt}")
    return ckpt


def load_sam3(
    sam3_repo: Optional[Path],
    checkpoint_path: Optional[Path],
    device: str,
    confidence_threshold: float,
    resolution: int,
    compile_model: bool,
    allow_hf_download: bool,
) -> Dict[str, Any]:
    modules = import_sam3_modules(sam3_repo)
    torch = modules["torch"]
    sam3_device, cuda_index = parse_device(torch, device)
    ckpt = find_checkpoint(checkpoint_path)
    if ckpt is None and not allow_hf_download:
        raise ValueError(
            "Missing --checkpoint-path. Pass a local SAM3 checkpoint file or directory, "
            "or add --allow-hf-download to let the official builder download from Hugging Face."
        )

    model = modules["build_sam3_image_model"](
        device=sam3_device,
        eval_mode=True,
        checkpoint_path=str(ckpt) if ckpt is not None else None,
        load_from_HF=bool(allow_hf_download and ckpt is None),
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=compile_model,
    )
    processor = modules["Sam3Processor"](
        model=model,
        resolution=resolution,
        device=sam3_device,
        confidence_threshold=confidence_threshold,
    )

    return {
        **modules,
        "model": model,
        "processor": processor,
        "device": sam3_device,
        "cuda_index": cuda_index,
        "checkpoint_path": ckpt,
        "confidence_threshold": confidence_threshold,
        "resolution": resolution,
        "compile_model": compile_model,
    }
