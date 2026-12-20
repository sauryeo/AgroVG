"""Single-query X-Decoder grounding-mask inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def normalize_grounding_mask(value: Any, mask_threshold: float, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    if value is None:
        return np.zeros((h, w), dtype=bool)
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    arr = np.asarray(value)
    if arr.size == 0:
        return np.zeros((h, w), dtype=bool)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Unexpected X-Decoder grounding mask shape: {arr.shape}")
    return np.any(arr > mask_threshold, axis=0)


def count_grounding_masks(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    arr = np.asarray(value)
    if arr.size == 0:
        return 0
    if arr.ndim == 2:
        return 1
    if arr.ndim == 4 and arr.shape[1] == 1:
        return int(arr.shape[0])
    if arr.ndim == 3:
        return int(arr.shape[0])
    return 0


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
    mask_threshold: float,
) -> Dict[str, Any]:
    torch = bundle["torch"]
    model = bundle["model"]
    transform = bundle["transform"]
    device = bundle["device"]
    prompt = prompt_template.format(query=query)

    image_ori = Image.open(image_path).convert("RGB")
    width, height = image_ori.size
    image = transform(image_ori)
    image_arr = np.asarray(image)
    image_tensor = torch.from_numpy(image_arr.copy()).permute(2, 0, 1).to(device)

    batch_inputs = [
        {
            "image": image_tensor,
            "height": height,
            "width": width,
            "groundings": {"texts": [[prompt]]},
        }
    ]

    with torch.inference_mode():
        outputs = model.model.evaluate_grounding(batch_inputs, None)

    raw_mask = outputs[0].get("grounding_mask") if outputs else None
    union = normalize_grounding_mask(raw_mask, mask_threshold=mask_threshold, shape_hw=(height, width))
    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")

    return {
        "mask": mask,
        "num_masks": count_grounding_masks(raw_mask),
        "prompt": prompt,
        "image_size": (width, height),
    }
