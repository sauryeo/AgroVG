"""Single-query PSALM referring-segmentation inference adapter."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _tokenize_special_tokens(
    prompt: str,
    tokenizer: Any,
    image_token_index: int,
    seg_token_index: int,
    cls_token_index: int,
    region_token_index: int,
    refer_token_index: int,
    return_tensors: Optional[str] = None,
) -> Any:
    input_ids: List[int] = []
    special_token_map = {
        "<image>": image_token_index,
        "<seg>": seg_token_index,
        "<cls>": cls_token_index,
        "<region>": region_token_index,
        "<refer>": refer_token_index,
    }
    prompt_chunks = re.split(r"(<image>|<seg>|<cls>|<region>|<refer>)", prompt)
    for chunk in prompt_chunks:
        if chunk in special_token_map:
            input_ids.append(special_token_map[chunk])
        elif chunk:
            input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))
    if return_tensors is None:
        return input_ids
    if return_tensors == "pt":
        return torch.tensor(input_ids, dtype=torch.long).squeeze()
    raise ValueError(f"Unsupported tensor type: {return_tensors}")


def _preprocess_llama2(bundle: Dict[str, Any], sources: Sequence[Sequence[Dict[str, str]]]) -> Dict[str, torch.Tensor]:
    tokenizer = bundle["tokenizer"]
    conversation_lib = bundle["conversation_lib"]
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            source = source[1:]
        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    input_ids = torch.stack(
        [
            _tokenize_special_tokens(
                prompt,
                tokenizer,
                image_token_index=bundle["IMAGE_TOKEN_INDEX"],
                seg_token_index=bundle["SEG_TOKEN_INDEX"],
                cls_token_index=bundle["CLS_TOKEN_INDEX"],
                region_token_index=bundle["REGION_TOKEN_INDEX"],
                refer_token_index=bundle["REFER_TOKEN_INDEX"],
                return_tensors="pt",
            )
            for prompt in conversations
        ],
        dim=0,
    )
    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_2
    sep = "[/INST] "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = bundle["IGNORE_INDEX"]
        for rou in rounds:
            if rou == "":
                break
            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep
            round_len = len(
                _tokenize_special_tokens(
                    rou,
                    tokenizer,
                    image_token_index=bundle["IMAGE_TOKEN_INDEX"],
                    seg_token_index=bundle["SEG_TOKEN_INDEX"],
                    cls_token_index=bundle["CLS_TOKEN_INDEX"],
                    region_token_index=bundle["REGION_TOKEN_INDEX"],
                    refer_token_index=bundle["REFER_TOKEN_INDEX"],
                )
            )
            instruction_len = (
                len(
                    _tokenize_special_tokens(
                        parts[0],
                        tokenizer,
                        image_token_index=bundle["IMAGE_TOKEN_INDEX"],
                        seg_token_index=bundle["SEG_TOKEN_INDEX"],
                        cls_token_index=bundle["CLS_TOKEN_INDEX"],
                        region_token_index=bundle["REGION_TOKEN_INDEX"],
                        refer_token_index=bundle["REFER_TOKEN_INDEX"],
                    )
                )
                - 2
            )
            target[cur_len : cur_len + instruction_len] = bundle["IGNORE_INDEX"]
            cur_len += round_len
        target[cur_len:] = bundle["IGNORE_INDEX"]
        if cur_len < tokenizer.model_max_length and cur_len != total_len:
            target[:] = bundle["IGNORE_INDEX"]

    return {"input_ids": input_ids, "labels": targets}


def _preprocess_referring_instruction(bundle: Dict[str, Any], instruction: str) -> torch.Tensor:
    tokenizer = bundle["tokenizer"]
    seg_token_ids = tokenizer.encode("[SEG]", add_special_tokens=False)
    if not seg_token_ids:
        raise RuntimeError("PSALM tokenizer cannot encode [SEG]. Check the model checkpoint tokenizer files.")
    tokenized = tokenizer.encode(instruction, add_special_tokens=False)
    tokenized = tokenized + [seg_token_ids[0]]
    return torch.tensor(tokenized, dtype=torch.long)


def _select_processor(image_processor: Any) -> Any:
    if isinstance(image_processor, dict):
        return image_processor["instance"]
    return image_processor


def _make_example(bundle: Dict[str, Any], image_path: Path, query: str, prompt: str) -> Dict[str, Any]:
    with Image.open(image_path) as image:
        width, height = image.convert("RGB").size

    data_dict: Dict[str, Any] = {
        "file_name": str(image_path),
        "height": height,
        "width": width,
        "image_id": str(image_path),
    }
    processor = _select_processor(bundle["image_processor"])
    data_dict = processor.preprocess(data_dict, mask_format="polygon")

    prefix_inst = (
        "This is an image <image>, Please doing Referring Segmentation "
        "according to the following instruction:"
    )
    sources = [
        [
            {"from": "human", "value": prefix_inst + "\n<refer>"},
            {"from": "gpt", "value": "\nSure, the segmentation result is <seg>"},
        ]
    ]

    text_dict = _preprocess_llama2(bundle, sources)
    input_ids = text_dict["input_ids"][0]
    instruction = f" {prompt}."
    token_refer_id = _preprocess_referring_instruction(bundle, instruction)
    refer_embedding_indices = torch.zeros_like(input_ids)
    refer_embedding_indices[input_ids == bundle["REFER_TOKEN_INDEX"]] = 1

    data_dict["input_ids"] = input_ids
    data_dict["labels"] = text_dict["labels"][0]
    data_dict["dataset_type"] = "referring_coco"
    data_dict["token_refer_id"] = token_refer_id
    data_dict["refer_embedding_indices"] = refer_embedding_indices
    data_dict["query"] = query
    return data_dict


def _move_batch_to_device(bundle: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, Any]:
    torch_mod = bundle["torch"]
    device = bundle["device"]
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch_mod.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    moved["token_refer_id"] = [ids.to(device) for ids in moved["token_refer_id"]]
    return moved


def _extract_top_mask(bundle: Dict[str, Any], outputs: Any, shape_hw: tuple[int, int]) -> tuple[np.ndarray, int]:
    h, w = shape_hw
    if not outputs:
        return np.zeros((h, w), dtype=bool), 0
    instances = outputs[0].get("instances")
    if instances is None or len(instances) == 0 or not hasattr(instances, "pred_masks"):
        return np.zeros((h, w), dtype=bool), 0

    pred_masks = instances.pred_masks
    num_masks = int(len(pred_masks))
    if num_masks == 0:
        return np.zeros((h, w), dtype=bool), 0

    if hasattr(instances, "scores") and len(instances.scores) == num_masks:
        idx = int(instances.scores.detach().float().cpu().argmax().item())
    else:
        idx = 0
    mask = pred_masks[idx].detach().cpu().numpy()
    if mask.shape != (h, w):
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize((w, h), resample=Image.NEAREST))
        return mask > 0, num_masks
    return mask.astype(bool), num_masks


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    prompt_template: str,
) -> Dict[str, Any]:
    torch_mod = bundle["torch"]
    model = bundle["model"]
    data_collator = bundle["data_collator"]
    prompt = prompt_template.format(query=query)

    with Image.open(image_path) as image:
        width, height = image.convert("RGB").size

    example = _make_example(bundle, image_path=image_path, query=query, prompt=prompt)
    batch = data_collator([example])
    batch = _move_batch_to_device(bundle, batch)

    images = batch["images"].to(device=bundle["device"], dtype=bundle["dtype"])
    with torch_mod.inference_mode():
        outputs = model.eval_seg(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            images=images,
            seg_info=batch["seg_info"],
            token_refer_id=batch["token_refer_id"],
            refer_embedding_indices=batch["refer_embedding_indices"],
            labels=batch["labels"],
        )

    union, num_masks = _extract_top_mask(bundle, outputs, shape_hw=(height, width))
    mask = Image.fromarray(union.astype(np.uint8) * 255, mode="L")
    return {
        "mask": mask,
        "num_masks": num_masks,
        "prompt": prompt,
        "image_size": (width, height),
    }
