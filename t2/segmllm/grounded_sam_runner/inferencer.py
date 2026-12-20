"""Single-query Grounded-SAM inference adapter."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def preprocess_caption(caption: str) -> str:
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption += "."
    return caption


def build_grounding_transform(dino_transforms: Any) -> Any:
    return dino_transforms.Compose(
        [
            dino_transforms.RandomResize([800], max_size=1333),
            dino_transforms.ToTensor(),
            dino_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def cxcywh_to_xyxy_pixels(boxes: Any, width: int, height: int, torch: Any) -> Any:
    scale = torch.tensor([width, height, width, height], dtype=boxes.dtype, device=boxes.device)
    scaled = boxes * scale
    xyxy = torch.empty_like(scaled)
    xyxy[:, 0] = scaled[:, 0] - scaled[:, 2] / 2.0
    xyxy[:, 1] = scaled[:, 1] - scaled[:, 3] / 2.0
    xyxy[:, 2] = scaled[:, 0] + scaled[:, 2] / 2.0
    xyxy[:, 3] = scaled[:, 1] + scaled[:, 3] / 2.0
    xyxy[:, 0::2].clamp_(0, width)
    xyxy[:, 1::2].clamp_(0, height)
    return xyxy


def autocast_context(torch: Any, device: Any, autocast_dtype: str):
    if getattr(device, "type", str(device)) != "cuda" or autocast_dtype == "none":
        return nullcontext()
    dtype = torch.bfloat16 if autocast_dtype == "bf16" else torch.float16
    try:
        return torch.autocast(device_type="cuda", dtype=dtype)
    except TypeError:
        return torch.cuda.amp.autocast(dtype=dtype)


def select_indices(scores: Any, max_boxes: int, torch: Any) -> List[int]:
    if scores.numel() == 0:
        return []
    order = torch.argsort(scores, descending=True).tolist()
    if max_boxes > 0:
        order = order[:max_boxes]
    return [int(idx) for idx in order]


def choose_sam_masks(masks: Any, iou_predictions: Any, multimask_output: bool, torch: Any) -> Any:
    if masks.ndim == 3:
        return masks
    if masks.ndim != 4:
        raise ValueError(f"Unexpected SAM mask shape: {tuple(masks.shape)}")
    if masks.shape[1] == 1:
        return masks[:, 0]
    if not multimask_output:
        return masks[:, 0]

    best = torch.argmax(iou_predictions, dim=1)
    batch = torch.arange(masks.shape[0], device=masks.device)
    return masks[batch, best]


def run_grounding_dino(
    bundle: Dict[str, Any],
    image_tensor: Any,
    caption: str,
    box_threshold: float,
    text_threshold: float,
    max_boxes: int,
) -> Dict[str, Any]:
    torch = bundle["torch"]
    model = bundle["grounding_model"]
    device = bundle["device"]
    caption = preprocess_caption(caption)

    image_tensor = image_tensor.to(device)
    with torch.inference_mode():
        outputs = model(image_tensor[None], captions=[caption])

    logits = outputs["pred_logits"].detach().cpu().sigmoid()[0]
    boxes = outputs["pred_boxes"].detach().cpu()[0]

    keep = logits.max(dim=1)[0] > box_threshold
    kept_logits = logits[keep]
    kept_boxes = boxes[keep]
    scores = kept_logits.max(dim=1)[0] if kept_logits.numel() else torch.empty(0)

    tokenized = model.tokenizer(caption)
    phrases = [
        bundle["get_phrases_from_posmap"](logit > text_threshold, tokenized, model.tokenizer).replace(".", "")
        for logit in kept_logits
    ]

    selected = select_indices(scores=scores, max_boxes=max_boxes, torch=torch)
    if selected:
        kept_boxes = kept_boxes[selected]
        scores = scores[selected]
        phrases = [phrases[idx] for idx in selected]
    else:
        kept_boxes = kept_boxes[:0]
        scores = scores[:0]
        phrases = []

    return {
        "boxes_cxcywh": kept_boxes,
        "scores": scores,
        "phrases": phrases,
        "num_candidates": int(keep.sum().item()),
        "caption": caption,
    }


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
    box_threshold: float,
    text_threshold: float,
    max_boxes: int,
    multimask_output: bool,
    autocast_dtype: str,
) -> Dict[str, Any]:
    torch = bundle["torch"]
    prompt = prompt_template.format(query=query)

    image_pil = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image_pil)
    width, height = image_pil.size
    transform = build_grounding_transform(bundle["dino_transforms"])
    image_tensor, _ = transform(image_pil, None)

    with autocast_context(torch=torch, device=bundle["device"], autocast_dtype=autocast_dtype):
        grounding = run_grounding_dino(
            bundle=bundle,
            image_tensor=image_tensor,
            caption=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            max_boxes=max_boxes,
        )

    boxes_cxcywh = grounding["boxes_cxcywh"]
    union = np.zeros((height, width), dtype=bool)
    selected_boxes: List[List[float]] = []
    selected_scores: List[float] = []
    selected_phrases: List[str] = list(grounding["phrases"])

    if boxes_cxcywh.numel() > 0:
        boxes_xyxy = cxcywh_to_xyxy_pixels(boxes_cxcywh, width, height, torch=torch)
        predictor = bundle["sam_predictor"]
        predictor.set_image(image_np)
        transformed_boxes = predictor.transform.apply_boxes_torch(
            boxes_xyxy.to(bundle["device"]),
            image_np.shape[:2],
        )
        with torch.inference_mode():
            masks, iou_predictions, _ = predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=multimask_output,
            )
        masks = choose_sam_masks(
            masks=masks,
            iou_predictions=iou_predictions,
            multimask_output=multimask_output,
            torch=torch,
        )
        masks_np = masks.detach().cpu().numpy().astype(bool)
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]
        for mask in masks_np:
            union |= mask
        selected_boxes = [[float(x) for x in box.tolist()] for box in boxes_xyxy.cpu()]
        selected_scores = [float(x) for x in grounding["scores"].tolist()]

    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return {
        "mask": mask,
        "num_masks": int(len(selected_boxes)),
        "num_candidates": int(grounding["num_candidates"]),
        "scores": selected_scores,
        "boxes": selected_boxes,
        "phrases": selected_phrases,
        "prompt": prompt,
        "caption": grounding["caption"],
        "image_size": (width, height),
    }
