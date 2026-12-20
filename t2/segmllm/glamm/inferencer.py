"""Single-query GLaMM RefSeg inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


def preprocess_grounding_image(x: Any, torch: Any, F: Any, img_size: int) -> Any:
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    return F.pad(x, (0, img_size - w, 0, img_size - h))


def cast_image_tensor(tensor: Any, precision: str) -> Any:
    if precision == "bf16":
        return tensor.bfloat16()
    if precision == "fp16":
        return tensor.half()
    return tensor.float()


def build_glamm_prompt(
    bundle: Dict[str, Any],
    query: str,
    prompt_template: str,
    conv_type: str,
    use_mm_start_end: bool,
) -> str:
    prompt_text = prompt_template.format(query=query)
    prompt = (
        f"The {bundle['DEFAULT_IMAGE_TOKEN']} provides an overview of the picture."
        + "\n"
        + prompt_text
    )
    if use_mm_start_end:
        replace_token = (
            bundle["DEFAULT_IM_START_TOKEN"]
            + bundle["DEFAULT_IMAGE_TOKEN"]
            + bundle["DEFAULT_IM_END_TOKEN"]
        )
        prompt = prompt.replace(bundle["DEFAULT_IMAGE_TOKEN"], replace_token)

    conv = bundle["conversation_lib"].conv_templates[conv_type].copy()
    conv.messages = []
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], "")
    return conv.get_prompt()


def glamm_masks_to_pil(
    pred_masks: List[Any],
    raw_text: str,
    shape_hw: Tuple[int, int],
) -> Tuple[Image.Image, int]:
    h, w = shape_hw
    union = np.zeros((h, w), dtype=bool)
    flat_masks: List[np.ndarray] = []

    for pred_mask in pred_masks:
        if pred_mask is None or getattr(pred_mask, "shape", [0])[0] == 0:
            continue
        arr = pred_mask.detach().float().cpu().numpy()
        if arr.ndim == 2:
            arr = arr[None, ...]
        for mask in arr:
            if mask.shape[-2:] != (h, w):
                pil_mask = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
                pil_mask = pil_mask.resize((w, h), resample=Image.Resampling.NEAREST)
                flat_masks.append(np.array(pil_mask) > 0)
            else:
                flat_masks.append(mask > 0)

    seg_count = raw_text.count("[SEG]")
    if seg_count > 0 and len(flat_masks) >= seg_count:
        selected = flat_masks[-seg_count:]
    else:
        selected = flat_masks

    for mask in selected:
        union |= mask

    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return mask, len(selected)


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
    conv_type: str,
    use_mm_start_end: bool,
    precision: str,
    image_size: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    cv2 = bundle["cv2"]
    torch = bundle["torch"]
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]

    image_np = cv2.imread(str(image_path))
    if image_np is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    original_shape = tuple(image_np.shape[:2])
    original_size_list = [original_shape]

    global_enc_image = bundle["clip_image_processor"].preprocess(
        image_np,
        return_tensors="pt",
    )["pixel_values"][0].unsqueeze(0).cuda()
    global_enc_image = cast_image_tensor(global_enc_image, precision)

    image_resized = bundle["transform"].apply_image(image_np)
    resize_list = [image_resized.shape[:2]]
    grounding_enc_image = torch.from_numpy(image_resized).permute(2, 0, 1).contiguous()
    grounding_enc_image = preprocess_grounding_image(
        grounding_enc_image,
        torch,
        bundle["F"],
        image_size,
    ).unsqueeze(0).cuda()
    grounding_enc_image = cast_image_tensor(grounding_enc_image, precision)

    prompt = build_glamm_prompt(
        bundle=bundle,
        query=query,
        prompt_template=prompt_template,
        conv_type=conv_type,
        use_mm_start_end=use_mm_start_end,
    )
    input_ids = bundle["tokenizer_image_token"](prompt, tokenizer, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).cuda()

    with torch.inference_mode():
        output_ids, pred_masks = model.evaluate(
            global_enc_image,
            grounding_enc_image,
            input_ids,
            resize_list,
            original_size_list,
            max_tokens_new=max_new_tokens,
            bboxes=None,
        )

    output_ids_0 = output_ids[0][output_ids[0] != bundle["IMAGE_TOKEN_INDEX"]]
    raw_text = tokenizer.decode(output_ids_0, skip_special_tokens=False)
    raw_text = raw_text.replace("\n", " ").replace("  ", " ").strip()
    if "ASSISTANT: " in raw_text:
        raw_text = raw_text.split("ASSISTANT: ")[-1].strip()

    mask, num_masks = glamm_masks_to_pil(pred_masks, raw_text, original_shape)
    return {
        "mask": mask,
        "num_masks": num_masks,
        "raw_text": raw_text,
        "prompt": prompt,
        "image_size": (original_shape[1], original_shape[0]),
    }
