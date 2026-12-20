"""Load OWLv2 and SAM for two-stage AgroVG T2 mask evaluation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def parse_device(torch: Any, device: str) -> Tuple[Any, Optional[int]]:
    if device == "cpu":
        return torch.device("cpu"), None
    if device == "cuda":
        cuda_index = 0
    elif device.startswith("cuda:"):
        cuda_index = int(device.split(":", 1)[1])
    else:
        raise ValueError("OWLv2+SAM device must be cpu, cuda, or cuda:N.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for OWLv2+SAM but torch.cuda is unavailable.")
    torch.cuda.set_device(cuda_index)
    return torch.device(f"cuda:{cuda_index}"), cuda_index


def resolve_dtype(torch: Any, precision: str) -> Any:
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    raise ValueError("OWLv2+SAM precision must be fp32, fp16, or bf16.")


def resolve_local_model_path(model_path: Path) -> Path:
    model = model_path.expanduser().resolve()
    if not model.exists():
        raise FileNotFoundError(f"OWLv2 model path does not exist: {model}")
    return model


def register_sam_repo(sam_repo: Optional[Path]) -> Path:
    if sam_repo is None:
        raise ValueError(
            "Missing --sam-repo. Point it to a Segment Anything repo root, for example "
            "<SEGMENT_ANYTHING_REPO>."
        )
    repo = sam_repo.expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"SAM repo does not exist: {repo}")

    if (repo / "segment_anything" / "__init__.py").exists():
        package_root = repo
    elif (repo / "segment_anything" / "segment_anything" / "__init__.py").exists():
        package_root = repo / "segment_anything"
    else:
        raise FileNotFoundError(
            f"{repo} does not look like a Segment Anything runtime. "
            "Expected segment_anything/__init__.py."
        )

    package_root_str = str(package_root)
    if package_root_str in sys.path:
        sys.path.remove(package_root_str)
    sys.path.insert(0, package_root_str)
    return repo


def import_owlv2_sam_modules(sam_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_sam_repo(sam_repo)
    try:
        import numpy as np
        import torch
        from PIL import Image
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        from segment_anything import SamPredictor, sam_hq_model_registry, sam_model_registry
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import OWLv2+SAM runtime modules. Original error: {repr(exc)}\n"
            "Install dependencies in the active environment, for example:\n"
            "  pip install transformers Pillow numpy\n"
            "and pass --sam-repo to a local Segment Anything runtime."
        ) from exc

    return {
        "np": np,
        "torch": torch,
        "Image": Image,
        "Owlv2Processor": Owlv2Processor,
        "Owlv2ForObjectDetection": Owlv2ForObjectDetection,
        "SamPredictor": SamPredictor,
        "sam_model_registry": sam_model_registry,
        "sam_hq_model_registry": sam_hq_model_registry,
        "sam_repo": repo,
    }


def find_checkpoint(checkpoint_path: Path, preferred_names: Tuple[str, ...]) -> Path:
    ckpt = checkpoint_path.expanduser().resolve()
    if ckpt.is_dir():
        for name in preferred_names:
            preferred = ckpt / name
            if preferred.exists():
                return preferred
        candidates = sorted({*ckpt.glob("*.pth"), *ckpt.glob("*.pt")})
        if not candidates:
            raise FileNotFoundError(f"No .pth/.pt checkpoint found under directory: {ckpt}")
        return candidates[0]
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {ckpt}")
    return ckpt


def load_sam(
    modules: Dict[str, Any],
    checkpoint_path: Path,
    sam_version: str,
    use_sam_hq: bool,
    device: Any,
) -> Any:
    registry = modules["sam_hq_model_registry"] if use_sam_hq else modules["sam_model_registry"]
    if sam_version not in registry:
        raise KeyError(
            f"Unknown SAM version '{sam_version}'. Available versions: {sorted(registry.keys())}"
        )
    sam = registry[sam_version](checkpoint=str(checkpoint_path)).to(device).eval()
    return modules["SamPredictor"](sam)


def load_owlv2_sam(
    owlv2_model_path: Path,
    sam_repo: Optional[Path],
    sam_checkpoint_path: Path,
    sam_version: str,
    use_sam_hq: bool,
    device: str,
    precision: str,
) -> Dict[str, Any]:
    modules = import_owlv2_sam_modules(sam_repo)
    torch = modules["torch"]
    torch_device, cuda_index = parse_device(torch, device)
    dtype = resolve_dtype(torch, precision)

    model_dir = resolve_local_model_path(owlv2_model_path)
    offline = bool(os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE"))
    processor = modules["Owlv2Processor"].from_pretrained(
        str(model_dir),
        local_files_only=offline,
    )
    model = modules["Owlv2ForObjectDetection"].from_pretrained(
        str(model_dir),
        local_files_only=offline,
    )
    model = model.to(device=torch_device, dtype=dtype).eval()

    sam_ckpt = find_checkpoint(
        sam_checkpoint_path,
        preferred_names=(
            f"sam_{sam_version}_4b8939.pth",
            "sam_vit_h_4b8939.pth",
            "sam_vit_l_0b3195.pth",
            "sam_vit_b_01ec64.pth",
        ),
    )
    sam_predictor = load_sam(
        modules=modules,
        checkpoint_path=sam_ckpt,
        sam_version=sam_version,
        use_sam_hq=use_sam_hq,
        device=torch_device,
    )

    return {
        **modules,
        "device": torch_device,
        "cuda_index": cuda_index,
        "dtype": dtype,
        "precision": precision,
        "owlv2_model_path": model_dir,
        "processor": processor,
        "model": model,
        "sam_predictor": sam_predictor,
        "sam_checkpoint_path": sam_ckpt,
        "sam_version": sam_version,
        "use_sam_hq": use_sam_hq,
    }
