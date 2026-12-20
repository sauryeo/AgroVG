from __future__ import annotations

import json
import random
import re
from typing import Any, Dict


def get_answer(args, item: Dict[str, Any], model: Any):
    query_id = item.get("query_id") or item.get("qid") or item.get("id")
    if query_id is None or "query" not in item:
        raise ValueError("AgroVG eval expects query-level records with at least `query_id` and `query`.")
    item.setdefault("query_id", str(query_id))
    item.setdefault("qid", str(query_id))
    if args.model in ["Random"]:
        return random_grounding_query(item)
    return grounding_query(item, model, model_name=args.model)


def _is_deepseek_model(model: Any) -> bool:
    model_name = getattr(getattr(model, "__class__", None), "__name__", "")
    return "DeepseekVL2Client" in model_name


def _is_qwen3_vl_model(model: Any) -> bool:
    model_name = getattr(getattr(model, "__class__", None), "__name__", "")
    return "Qwen3VLClient" in model_name


def _is_internvl35_model(model: Any) -> bool:
    model_name = getattr(getattr(model, "__class__", None), "__name__", "")
    return "InternVL35Client" in model_name


def _is_bai_claude_model(model: Any) -> bool:
    model_name = getattr(getattr(model, "__class__", None), "__name__", "")
    return "BAIClaudeClient" in model_name


def resolve_agrovg_image_path(item: Dict[str, Any]) -> str:
    image_path = item.get("resolved_image_path") or item.get("rgb_relpath") or item.get("image_path")
    if not image_path:
        raise KeyError(f"Missing image path for query {item.get('qid', '<unknown>')}")
    return str(image_path)


def _build_deepseek_grounding_prompt(question: str) -> str:
    # DeepSeek-VL2's official grounding usage wraps the referring expression in
    # <|ref|> ... <|/ref|>, and the model replies with <|det|>[[...]]<|/det|>.
    return f"<|ref|>{question}<|/ref|>."


def _extract_deepseek_boxes(response: str) -> list[list[float]]:
    det_chunks = re.findall(r"<\|det\|>(.*?)<\|/det\|>", response, flags=re.DOTALL)
    if not det_chunks:
        return []

    boxes: list[list[float]] = []
    box_pattern = re.compile(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    )
    for chunk in det_chunks:
        for match in box_pattern.findall(chunk):
            x1, y1, x2, y2 = (float(v) for v in match)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
    return boxes


def _deepseek_response_to_eval_json(response: str) -> str:
    boxes_1000 = _extract_deepseek_boxes(response)
    boxes_norm1 = []
    for x1, y1, x2, y2 in boxes_1000:
        # Official DeepSeek-VL2 grounding examples use coordinates in [0, 999].
        norm_box = [
            round(min(max(x1 / 1000.0, 0.0), 1.0), 6),
            round(min(max(y1 / 1000.0, 0.0), 1.0), 6),
            round(min(max(x2 / 1000.0, 0.0), 1.0), 6),
            round(min(max(y2 / 1000.0, 0.0), 1.0), 6),
        ]
        if norm_box[2] <= norm_box[0] or norm_box[3] <= norm_box[1]:
            continue
        boxes_norm1.append(norm_box)
    return json.dumps({"boxes": boxes_norm1}, ensure_ascii=False)


def _parse_box_list_like(val: Any) -> list[list[float]] | None:
    if isinstance(val, list):
        if len(val) == 4 and all(isinstance(x, (int, float)) for x in val):
            return [[float(x) for x in val]]
        out: list[list[float]] = []
        for item in val:
            if isinstance(item, list) and len(item) == 4 and all(isinstance(x, (int, float)) for x in item):
                out.append([float(x) for x in item])
            elif isinstance(item, dict) and all(k in item for k in ["x1", "y1", "x2", "y2"]):
                try:
                    out.append([float(item["x1"]), float(item["y1"]), float(item["x2"]), float(item["y2"])])
                except Exception:
                    return None
            else:
                return None
        return out

    if isinstance(val, dict):
        for key in ["boxes", "bboxes", "bbox", "pred_boxes"]:
            if key in val:
                boxes = _parse_box_list_like(val[key])
                if boxes is not None:
                    return boxes
        if all(k in val for k in ["x1", "y1", "x2", "y2"]):
            try:
                return [[float(val["x1"]), float(val["y1"]), float(val["x2"]), float(val["y2"])]]
            except Exception:
                return None
    return None


def _extract_box_json_like_boxes(response: str) -> list[list[float]]:
    text = str(response).strip()
    if not text:
        return []

    for parser in (json.loads,):
        try:
            parsed = parser(text)
            boxes = _parse_box_list_like(parsed)
            if boxes is not None:
                return boxes
        except Exception:
            pass

    boxed_text = re.search(r"\{[\s\S]*\}", text)
    if boxed_text:
        try:
            parsed = json.loads(boxed_text.group(0))
            boxes = _parse_box_list_like(parsed)
            if boxes is not None:
                return boxes
        except Exception:
            pass

    box_pattern = re.compile(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    )
    out: list[list[float]] = []
    for match in box_pattern.findall(text):
        x1, y1, x2, y2 = (float(v) for v in match)
        out.append([x1, y1, x2, y2])
    return out


def _infer_coord_system_for_boxes(boxes: list[list[float]], width: int, height: int) -> str:
    if not boxes:
        return "pixel"
    vals = [abs(v) for b in boxes for v in b]
    maxv = max(vals) if vals else 0.0
    if maxv <= 1.5:
        return "norm1"
    if maxv <= 1000.5:
        if maxv > max(width, height) + 1:
            return "norm1000"
        if max(width, height) <= 900:
            return "norm1000"
        return "pixel"
    return "pixel"


def _boxes_to_norm1(boxes: list[list[float]], coord_system: str, width: int, height: int) -> list[list[float]]:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size for bbox normalization: width={width}, height={height}")

    norm_boxes: list[list[float]] = []
    for x1, y1, x2, y2 in boxes:
        if coord_system == "norm1":
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        elif coord_system == "norm1000":
            nx1, ny1, nx2, ny2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        elif coord_system == "pixel":
            nx1, ny1, nx2, ny2 = x1 / width, y1 / height, x2 / width, y2 / height
        else:
            continue

        clipped = [
            round(min(max(nx1, 0.0), 1.0), 6),
            round(min(max(ny1, 0.0), 1.0), 6),
            round(min(max(nx2, 0.0), 1.0), 6),
            round(min(max(ny2, 0.0), 1.0), 6),
        ]
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            continue
        norm_boxes.append(clipped)
    return norm_boxes


def _box_response_to_eval_json(response: str, item: Dict[str, Any], coord_system: str) -> Dict[str, Any]:
    boxes_raw = _extract_box_json_like_boxes(response)
    width = int(item.get("width", 0) or 0)
    height = int(item.get("height", 0) or 0)
    boxes_norm1 = _boxes_to_norm1(boxes_raw, coord_system, width, height) if boxes_raw else []
    return {
        "response": json.dumps({"boxes": boxes_norm1}, ensure_ascii=False),
        "raw_response": response,
        "coord_system": "norm1",
        "box_format": "xyxy",
        "raw_coord_system": coord_system,
    }


def _qwen_response_to_eval_json(response: str, item: Dict[str, Any]) -> Dict[str, Any]:
    boxes_raw = _extract_box_json_like_boxes(response)
    width = int(item.get("width", 0) or 0)
    height = int(item.get("height", 0) or 0)
    coord_system = _infer_coord_system_for_boxes(boxes_raw, width, height) if boxes_raw else "norm1"
    return _box_response_to_eval_json(response, item, coord_system)


def _internvl35_response_to_eval_json(
    response: str, item: Dict[str, Any], model_name: str = "InternVL3.5-8B"
) -> Dict[str, Any]:
    # The 38B reference run passed raw text to the evaluator with automatic
    # coordinate inference. Do not pre-scale it using the 8B adapter.
    if model_name in ("InternVL3.5-38B", "InternVL3_5-38B"):
        return {"response": response, "raw_response": response,
                "coord_system": "auto", "box_format": "xyxy"}

    # Preserve the 8B prompt contract for valid fractional [0, 1] responses.
    # Ambiguous integer-only and mixed-scale responses keep the original policy.
    boxes = _extract_box_json_like_boxes(response)
    values = [v for box in boxes for v in box]
    unit = (all(0 <= v <= 1 for v in values) and any(0 < v < 1 for v in values)
            and any(x2 > x1 and y2 > y1 for x1, y1, x2, y2 in boxes))
    return _box_response_to_eval_json(response, item, "norm1" if unit else "norm1000")


def _extract_last_json_object_boxes(response: str) -> list[list[float]] | None:
    text = str(response)
    decoder = json.JSONDecoder()
    candidates: list[list[list[float]]] = []
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[idx:])
        except Exception:
            continue
        boxes = _parse_box_list_like(parsed)
        if boxes is not None:
            candidates.append(boxes)
    return candidates[-1] if candidates else None


def _bai_claude_response_to_eval_json(response: str, item: Dict[str, Any]) -> Dict[str, Any]:
    # Claude sometimes self-corrects, e.g. emits pixel boxes first and then a
    # final normalized JSON. Prefer the last valid JSON object when present.
    boxes_raw = _extract_last_json_object_boxes(response)
    if boxes_raw is None:
        boxes_raw = _extract_box_json_like_boxes(response)
    width = int(item.get("width", 0) or 0)
    height = int(item.get("height", 0) or 0)
    coord_system = _infer_coord_system_for_boxes(boxes_raw, width, height) if boxes_raw else "norm1"
    boxes_norm1 = _boxes_to_norm1(boxes_raw, coord_system, width, height) if boxes_raw else []
    return {
        "response": json.dumps({"boxes": boxes_norm1}, ensure_ascii=False),
        "raw_response": response,
        "coord_system": "norm1",
        "box_format": "xyxy",
        "raw_coord_system": coord_system,
    }


def grounding_query(item: Dict[str, Any], model: Any, model_name: str = ""):
    question = str(item.get("query", "")).strip()
    image_path = resolve_agrovg_image_path(item)
    custom_prompt = str(item.get("prompt") or "").strip()

    prompt = custom_prompt or f"""You are solving an agricultural visual grounding task.

Given an image and a natural-language query, return all bounding boxes for objects that match the query.

Query: {question}

Rules:
- Return JSON only, with no explanation.
- Use the exact format: {{"boxes": [[xmin, ymin, xmax, ymax], ...]}}
- Coordinates must be normalized to [0,1].
- Box format must be xyxy.
- If no object matches the query, return: {{"boxes": []}}
- Include every matching object and only matching objects.
"""
    model.add_image(image_path)
    if _is_deepseek_model(model) and not custom_prompt:
        model.add_message(_build_deepseek_grounding_prompt(question))
    else:
        model.add_message(prompt)
    raw_response = model.get_response()
    model.clear_contents()
    if _is_deepseek_model(model):
        return {
            "response": _deepseek_response_to_eval_json(raw_response),
            "raw_response": raw_response,
        }
    if _is_qwen3_vl_model(model):
        return _qwen_response_to_eval_json(raw_response, item)
    if _is_internvl35_model(model):
        return _internvl35_response_to_eval_json(raw_response, item, model_name)
    if _is_bai_claude_model(model):
        return _bai_claude_response_to_eval_json(raw_response, item)
    return raw_response


def random_grounding_query(item: Dict[str, Any]) -> str:
    if bool(item.get("is_empty", False)):
        return json.dumps({"boxes": []}, ensure_ascii=False)
    x1 = random.uniform(0.0, 0.8)
    y1 = random.uniform(0.0, 0.8)
    x2 = random.uniform(x1 + 0.01, 1.0)
    y2 = random.uniform(y1 + 0.01, 1.0)
    return json.dumps(
        {"boxes": [[round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]]},
        ensure_ascii=False,
    )
