"""Single-query SAM3 inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def tensor_to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def normalize_masks(masks: Any, shape_hw: tuple[int, int]) -> np.ndarray:
    arr = tensor_to_numpy(masks)
    h, w = shape_hw
    if arr is None or arr.size == 0:
        return np.zeros((0, h, w), dtype=bool)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Unexpected SAM3 mask shape: {arr.shape}")
    return arr > 0


def select_indices(
    num_masks: int,
    scores: Optional[np.ndarray],
    max_masks: int,
) -> List[int]:
    if num_masks == 0:
        return []
    indices = list(range(num_masks))
    if scores is not None and scores.size >= num_masks:
        indices = [int(i) for i in np.argsort(-scores[:num_masks])]
    if max_masks > 0:
        indices = indices[:max_masks]
    return indices


def autocast_context(torch: Any, device: str, autocast_dtype: str):
    if device != "cuda" or autocast_dtype == "none":
        return nullcontext()
    dtype = torch.bfloat16 if autocast_dtype == "bf16" else torch.float16
    try:
        return torch.autocast(device_type="cuda", dtype=dtype)
    except TypeError:
        return torch.cuda.amp.autocast(dtype=dtype)


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
    max_masks: int,
    autocast_dtype: str,
) -> Dict[str, Any]:
    processor = bundle["processor"]
    torch = bundle["torch"]
    prompt = prompt_template.format(query=query)

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    with torch.inference_mode(), autocast_context(
        torch=torch,
        device=str(bundle.get("device", "cuda")),
        autocast_dtype=autocast_dtype,
    ):
        state = processor.set_image(image)
        state = processor.set_text_prompt(prompt=prompt, state=state)

    masks = normalize_masks(state.get("masks"), (height, width))
    scores = tensor_to_numpy(state.get("scores"))
    boxes = tensor_to_numpy(state.get("boxes"))
    indices = select_indices(len(masks), scores=scores, max_masks=max_masks)

    union = np.zeros((height, width), dtype=bool)
    for idx in indices:
        union |= masks[idx]

    selected_scores = []
    if scores is not None and scores.size > 0:
        selected_scores = [float(scores[idx]) for idx in indices if idx < len(scores)]

    selected_boxes = []
    if boxes is not None and boxes.size > 0:
        for idx in indices:
            if idx < len(boxes):
                selected_boxes.append([float(x) for x in boxes[idx].tolist()])

    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return {
        "mask": mask,
        "num_masks": int(len(indices)),
        "num_candidates": int(len(masks)),
        "scores": selected_scores,
        "boxes": selected_boxes,
        "prompt": prompt,
        "image_size": (width, height),
    }
