"""Load GroundingDINO + SAM from a cleaned Grounded-Segment-Anything runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def register_grounded_sam_repo(grounded_sam_repo: Optional[Path]) -> Path:
    if grounded_sam_repo is None:
        raise ValueError(
            "Missing --grounded-sam-repo. Point it to "
            "a local clone of the official Grounded-Segment-Anything repository."
        )
    repo = grounded_sam_repo.expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"Grounded-SAM repo does not exist: {repo}")

    required = [
        repo / "GroundingDINO" / "groundingdino",
        repo / "GroundingDINO" / "setup.py",
        repo / "segment_anything" / "segment_anything",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{repo} does not look like the cleaned official Grounded-SAM repo. "
            f"Missing: {missing}"
        )

    paths = [repo / "GroundingDINO", repo / "segment_anything", repo]
    for path in reversed(paths):
        path_str = str(path)
        if path_str in sys.path:
            sys.path.remove(path_str)
        sys.path.insert(0, path_str)
    return repo


def import_grounded_sam_modules(grounded_sam_repo: Optional[Path]) -> Dict[str, Any]:
    repo = register_grounded_sam_repo(grounded_sam_repo)
    try:
        import numpy as np
        import torch
        from PIL import Image

        import groundingdino.datasets.transforms as dino_transforms
        from groundingdino.models import build_model
        from groundingdino.util.misc import clean_state_dict
        from groundingdino.util.slconfig import SLConfig
        from groundingdino.util.utils import get_phrases_from_posmap
        from segment_anything import SamPredictor, sam_hq_model_registry, sam_model_registry
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import Grounded-SAM runtime modules from {repo}. "
            f"Original error: {repr(exc)}\n"
            "Check --grounded-sam-repo and install the official runtime dependencies, "
            "for example `pip install -e <GROUNDED_SAM_REPO>/GroundingDINO`."
        ) from exc

    has_dino_ops = True
    try:
        import groundingdino._C  # noqa: F401
    except Exception:
        has_dino_ops = False

    return {
        "repo": repo,
        "np": np,
        "torch": torch,
        "Image": Image,
        "dino_transforms": dino_transforms,
        "build_model": build_model,
        "clean_state_dict": clean_state_dict,
        "SLConfig": SLConfig,
        "get_phrases_from_posmap": get_phrases_from_posmap,
        "SamPredictor": SamPredictor,
        "sam_model_registry": sam_model_registry,
        "sam_hq_model_registry": sam_hq_model_registry,
        "has_dino_ops": has_dino_ops,
    }


def parse_device(torch: Any, device: str) -> Tuple[Any, Optional[int]]:
    if device == "cpu":
        return torch.device("cpu"), None
    if device == "cuda":
        cuda_index = 0
    elif device.startswith("cuda:"):
        cuda_index = int(device.split(":", 1)[1])
    else:
        raise ValueError("Grounded-SAM device must be cpu, cuda, or cuda:N.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for Grounded-SAM but torch.cuda is unavailable.")
    torch.cuda.set_device(cuda_index)
    return torch.device(f"cuda:{cuda_index}"), cuda_index


def resolve_relative_path(repo: Path, path: Path, extra_roots: Tuple[Path, ...] = ()) -> Path:
    candidate = path.expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Path does not exist: {resolved}")
        return resolved

    roots = (repo, *extra_roots)
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(f"Could not resolve {path} under {[str(r) for r in roots]}")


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


def load_grounding_dino(
    modules: Dict[str, Any],
    config_file: Path,
    checkpoint_path: Path,
    bert_base_uncased_path: Optional[Path],
    device: Any,
) -> Any:
    torch = modules["torch"]
    args = modules["SLConfig"].fromfile(str(config_file))
    args.device = str(device)
    if bert_base_uncased_path is not None:
        args.bert_base_uncased_path = str(bert_base_uncased_path)

    model = modules["build_model"](args)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    load_result = model.load_state_dict(modules["clean_state_dict"](state), strict=False)
    print(load_result)
    model = model.to(device).eval()
    return model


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


def load_grounded_sam(
    grounded_sam_repo: Optional[Path],
    grounding_config_file: Path,
    grounding_checkpoint_path: Path,
    sam_checkpoint_path: Path,
    sam_version: str,
    use_sam_hq: bool,
    bert_base_uncased_path: Optional[Path],
    device: str,
) -> Dict[str, Any]:
    modules = import_grounded_sam_modules(grounded_sam_repo)
    torch = modules["torch"]
    repo = modules["repo"]
    torch_device, cuda_index = parse_device(torch, device)
    if torch_device.type == "cuda" and not modules["has_dino_ops"]:
        raise RuntimeError(
            "GroundingDINO CUDA extension is not available. Compile it first:\n"
            f"  cd {repo / 'GroundingDINO'}\n"
            "  pip install -e .\n"
            "If CUDA/GCC mismatches occur, use the same CUDA toolkit and GCC workaround "
            "as the PSALM/MSDeformAttn build."
        )

    grounding_cfg = resolve_relative_path(
        repo,
        grounding_config_file,
        extra_roots=(repo / "GroundingDINO",),
    )
    grounding_ckpt = find_checkpoint(
        grounding_checkpoint_path,
        preferred_names=(
            "groundingdino_swint_ogc.pth",
            "groundingdino_swinb_cogcoor.pth",
            "groundingdino.pth",
        ),
    )
    sam_ckpt = find_checkpoint(
        sam_checkpoint_path,
        preferred_names=(
            f"sam_{sam_version}_4b8939.pth",
            "sam_vit_h_4b8939.pth",
            "sam_vit_l_0b3195.pth",
            "sam_vit_b_01ec64.pth",
        ),
    )
    bert_path = (
        bert_base_uncased_path.expanduser().resolve()
        if bert_base_uncased_path is not None
        else None
    )
    if bert_path is not None and not bert_path.exists():
        raise FileNotFoundError(f"bert-base-uncased path does not exist: {bert_path}")

    grounding_model = load_grounding_dino(
        modules=modules,
        config_file=grounding_cfg,
        checkpoint_path=grounding_ckpt,
        bert_base_uncased_path=bert_path,
        device=torch_device,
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
        "grounding_model": grounding_model,
        "sam_predictor": sam_predictor,
        "grounding_config_file": grounding_cfg,
        "grounding_checkpoint_path": grounding_ckpt,
        "sam_checkpoint_path": sam_ckpt,
        "sam_version": sam_version,
        "use_sam_hq": use_sam_hq,
        "bert_base_uncased_path": bert_path,
    }
