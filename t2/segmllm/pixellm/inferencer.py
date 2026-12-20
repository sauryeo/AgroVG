"""Single-query PixelLM inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


def preprocess_clip_or_sam_image(x: Any, torch: Any, F: Any, img_size: int) -> Any:
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    return F.pad(x, (0, padw, 0, padh))


def build_pixellm_prompt(
    bundle: Dict[str, Any],
    query: str,
    prompt_template: str,
    conv_type: str,
    use_mm_start_end: bool,
) -> str:
    prompt_text = prompt_template.format(query=query)
    prompt = bundle["DEFAULT_IMAGE_TOKEN"] + "\n" + prompt_text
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


def cast_image_tensor(tensor: Any, precision: str) -> Any:
    if precision == "bf16":
        return tensor.bfloat16()
    if precision == "fp16":
        return tensor.half()
    return tensor.float()


def pixellm_masks_to_pil(pred_masks: List[Any], shape_hw: Tuple[int, int]) -> Tuple[Image.Image, int]:
    h, w = shape_hw
    union = np.zeros((h, w), dtype=bool)
    num_masks = 0
    for pred_mask in pred_masks:
        if pred_mask is None or getattr(pred_mask, "shape", [0])[0] == 0:
            continue
        arr = pred_mask.detach().float().cpu().numpy()
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.shape[-2:] != (h, w):
            pil_stack = []
            for mask in arr:
                pil_mask = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
                pil_mask = pil_mask.resize((w, h), resample=Image.Resampling.NEAREST)
                pil_stack.append(np.array(pil_mask) > 0)
            arr_bool = np.stack(pil_stack, axis=0) if pil_stack else np.zeros((0, h, w), dtype=bool)
        else:
            arr_bool = arr > 0
        if arr_bool.size:
            union |= np.any(arr_bool, axis=0)
            num_masks += int(arr_bool.shape[0])
    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return mask, num_masks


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
    pad_train_clip_images: bool,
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

    if pad_train_clip_images:
        image_clip_np = bundle["transform_clip"].apply_image(image_np)
        clip_resize = image_clip_np.shape[:2]
        image_clip = torch.from_numpy(image_clip_np).permute(2, 0, 1).contiguous()
        clip_img_size = bundle["clip_image_processor"].size["shortest_edge"]
        image_clip = preprocess_clip_or_sam_image(
            image_clip,
            torch,
            bundle["F"],
            img_size=clip_img_size,
        ).unsqueeze(0).cuda()
    else:
        image_clip = bundle["clip_image_processor"].preprocess(
            image_np,
            return_tensors="pt",
        )["pixel_values"][0].unsqueeze(0).cuda()
        clip_resize = image_clip.shape[-2:]
    image_clip = cast_image_tensor(image_clip, precision)

    image_resized = bundle["transform"].apply_image(image_np)
    resize_list = [image_resized.shape[:2]]
    clip_resize_list = [clip_resize]
    image = torch.from_numpy(image_resized).permute(2, 0, 1).contiguous()
    image = preprocess_clip_or_sam_image(image, torch, bundle["F"], image_size).unsqueeze(0).cuda()
    image = cast_image_tensor(image, precision)

    prompt = build_pixellm_prompt(
        bundle=bundle,
        query=query,
        prompt_template=prompt_template,
        conv_type=conv_type,
        use_mm_start_end=use_mm_start_end,
    )
    input_ids = bundle["tokenizer_image_token"](prompt, tokenizer, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).cuda()

    with torch.inference_mode():
        output_ids, pred_masks, _, mask_scores = model.evaluate(
            image_clip,
            image,
            input_ids,
            resize_list,
            clip_resize_list=clip_resize_list,
            original_size_list=original_size_list,
            max_new_tokens=max_new_tokens,
            tokenizer=tokenizer,
        )

    output_ids_0 = output_ids[0][output_ids[0] != bundle["IMAGE_TOKEN_INDEX"]]
    raw_text = tokenizer.decode(output_ids_0, skip_special_tokens=False)
    raw_text = raw_text.replace("\n", " ").strip()
    mask, num_masks = pixellm_masks_to_pil(pred_masks, original_shape)
    return {
        "mask": mask,
        "num_masks": num_masks,
        "raw_text": raw_text,
        "prompt": prompt,
        "mask_scores": [
            score.detach().float().cpu().tolist()
            for score in mask_scores
            if hasattr(score, "detach")
        ],
        "image_size": (original_shape[1], original_shape[0]),
    }
