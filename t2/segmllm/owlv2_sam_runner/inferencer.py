"""Single-query OWLv2 + SAM inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def move_inputs_to_device(inputs: Any, device: Any) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def post_process_detections(
    processor: Any,
    outputs: Any,
    target_sizes: Any,
    threshold: float,
) -> Dict[str, Any]:
    if hasattr(processor, "post_process_object_detection"):
        result = processor.post_process_object_detection(
            outputs=outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )[0]
        return result

    if hasattr(processor, "post_process_grounded_object_detection"):
        result = processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )[0]
        return result

    raise AttributeError("OWLv2 processor has no supported detection post-process method.")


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


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
    box_threshold: float,
    max_boxes: int,
    multimask_output: bool,
) -> Dict[str, Any]:
    torch = bundle["torch"]
    processor = bundle["processor"]
    model = bundle["model"]
    device = bundle["device"]
    prompt = prompt_template.format(query=query)

    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image)
    width, height = image.size

    inputs = processor(text=[[prompt]], images=image, return_tensors="pt")
    inputs = move_inputs_to_device(inputs, device)
    with torch.inference_mode():
        outputs = model(**inputs)

    target_sizes = torch.tensor([[height, width]], device=device)
    result = post_process_detections(
        processor=processor,
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=box_threshold,
    )

    boxes = result.get("boxes")
    scores = result.get("scores")
    labels = result.get("labels")
    if boxes is None or scores is None or boxes.numel() == 0:
        boxes = torch.empty((0, 4), dtype=torch.float32)
        scores = torch.empty((0,), dtype=torch.float32)
        labels = torch.empty((0,), dtype=torch.long)

    boxes = boxes.detach().float().cpu()
    scores = scores.detach().float().cpu()
    labels = labels.detach().cpu() if hasattr(labels, "detach") else labels

    selected = select_indices(scores=scores, max_boxes=max_boxes, torch=torch)
    if selected:
        boxes = boxes[selected]
        scores = scores[selected]
        labels = labels[selected] if hasattr(labels, "__getitem__") else labels
    else:
        boxes = boxes[:0]
        scores = scores[:0]

    union = np.zeros((height, width), dtype=bool)
    if boxes.numel() > 0:
        predictor = bundle["sam_predictor"]
        predictor.set_image(image_np)
        transformed_boxes = predictor.transform.apply_boxes_torch(
            boxes.to(device),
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

    selected_boxes = [[float(x) for x in box.tolist()] for box in boxes]
    selected_scores = [float(x) for x in scores.tolist()]
    selected_labels = [int(x) for x in labels.tolist()] if hasattr(labels, "tolist") else []

    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return {
        "mask": mask,
        "num_masks": int(len(selected_boxes)),
        "num_candidates": int(len(result.get("boxes", []))),
        "scores": selected_scores,
        "boxes": selected_boxes,
        "labels": selected_labels,
        "prompt": prompt,
        "image_size": (width, height),
    }
