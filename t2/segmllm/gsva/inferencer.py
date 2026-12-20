"""Single-query GSVA inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


def preprocess_sam_image(x: Any, torch: Any, F: Any, img_size: int) -> Any:
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    return F.pad(x, (0, padw, 0, padh))


def cast_image_tensor(tensor: Any, precision: str) -> Any:
    if precision == "bf16":
        return tensor.bfloat16()
    if precision == "fp16":
        return tensor.half()
    return tensor.float()


def build_gsva_prompt(
    bundle: Dict[str, Any],
    query: str,
    prompt_template: str,
    answer_template: str,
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

    answer = answer_template.format(query=query)
    if "[SEG]" not in answer and "[REJ]" not in answer:
        answer = answer.rstrip() + " [SEG]"

    conv = bundle["conversation_lib"].conv_templates[conv_type].copy()
    conv.messages = []
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], answer)
    return conv.get_prompt()


def selected_gsva_masks_to_pil(
    pred_masks: List[Any],
    output_ids: Any,
    seg_token_idx: int,
    rej_token_idx: int,
    shape_hw: Tuple[int, int],
    force_seg: bool = False,
) -> Tuple[Image.Image, int, bool]:
    h, w = shape_hw
    union = np.zeros((h, w), dtype=bool)

    output_ids = output_ids.detach().cpu()
    slot_mask = (output_ids == seg_token_idx) | (output_ids == rej_token_idx)
    slot_values = output_ids[slot_mask].tolist()
    selected_indices = [idx for idx, token_id in enumerate(slot_values) if token_id == seg_token_idx]
    rejected = len(selected_indices) == 0 and len(slot_values) > 0

    flat_masks: List[Any] = []
    for pred_mask in pred_masks:
        if pred_mask is None or getattr(pred_mask, "shape", [0])[0] == 0:
            continue
        arr = pred_mask.detach().float().cpu().numpy()
        if arr.ndim == 2:
            arr = arr[None, ...]
        for mask in arr:
            flat_masks.append(mask)

    if force_seg and not selected_indices:
        selected_indices = list(range(len(flat_masks)))

    for idx in selected_indices:
        if idx >= len(flat_masks):
            continue
        mask = flat_masks[idx]
        if mask.shape[-2:] != (h, w):
            pil_mask = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
            pil_mask = pil_mask.resize((w, h), resample=Image.Resampling.NEAREST)
            mask_bool = np.array(pil_mask) > 0
        else:
            mask_bool = mask > 0
        union |= mask_bool

    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return mask, int(len(selected_indices)), bool(rejected)


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
    answer_template: str,
    conv_type: str,
    use_mm_start_end: bool,
    precision: str,
    image_size: int,
    reeval: bool,
    force_seg: bool,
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

    image_clip = bundle["clip_image_processor"].preprocess(image_np, return_tensors="pt")[
        "pixel_values"
    ][0].unsqueeze(0).cuda()
    image_clip = cast_image_tensor(image_clip, precision)

    image_resized = bundle["transform"].apply_image(image_np)
    resize_list = [image_resized.shape[:2]]
    image = torch.from_numpy(image_resized).permute(2, 0, 1).contiguous()
    image = preprocess_sam_image(image, torch, bundle["F"], image_size).unsqueeze(0).cuda()
    image = cast_image_tensor(image, precision)

    prompt = build_gsva_prompt(
        bundle=bundle,
        query=query,
        prompt_template=prompt_template,
        answer_template=answer_template,
        conv_type=conv_type,
        use_mm_start_end=use_mm_start_end,
    )
    input_ids = bundle["tokenizer_image_token"](prompt, tokenizer, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).cuda()
    attention_masks = input_ids.ne(tokenizer.pad_token_id)
    labels = torch.full_like(input_ids, bundle["IGNORE_INDEX"])
    offset = torch.LongTensor([0, 1]).cuda()
    dummy_mask = torch.zeros(original_shape, dtype=torch.float32).unsqueeze(0)
    dummy_label = torch.ones(original_shape, dtype=torch.float32)

    with torch.inference_mode():
        output_dict = model(
            images=image,
            images_clip=image_clip,
            input_ids=input_ids,
            labels=labels,
            attention_masks=attention_masks,
            offset=offset,
            masks_list=[dummy_mask],
            label_list=[dummy_label],
            resize_list=resize_list,
            do_segs=[True],
            inference=True,
            reeval=reeval,
        )

    output_ids = output_dict["output_ids"][0]
    pred_masks = output_dict["pred_masks"]
    mask, num_masks, rejected = selected_gsva_masks_to_pil(
        pred_masks=pred_masks,
        output_ids=output_ids,
        seg_token_idx=int(bundle["seg_token_idx"]),
        rej_token_idx=int(bundle["rej_token_idx"]),
        shape_hw=original_shape,
        force_seg=force_seg,
    )

    decode_ids = output_ids[output_ids != bundle["IMAGE_TOKEN_INDEX"]]
    raw_text = tokenizer.decode(decode_ids, skip_special_tokens=False)
    raw_text = raw_text.replace("\n", " ").strip()
    return {
        "mask": mask,
        "num_masks": num_masks,
        "rejected": rejected,
        "force_seg": force_seg,
        "raw_text": raw_text,
        "prompt": prompt,
        "image_size": (original_shape[1], original_shape[0]),
    }
