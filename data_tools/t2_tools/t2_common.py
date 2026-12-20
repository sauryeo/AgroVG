#!/usr/bin/env python3
"""
Shared helpers for the T2 benchmark construction scripts.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_TARGET_FAMILIES = ["crop", "weed", "fruit", "disease"]

PROVENANCE_PRIORITY = {
    "native_instance_map": 0,
    "native_polygon_rasterized": 1,
    "polygon_rasterized_with_binary_fallback": 2,
    "binary_segmentation_seeded_by_circle_annotations": 3,
    "pseudo_from_semantic_and_bbox": 4,
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL in {path} at line {line_idx}: {exc}") from exc
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_jsonl_by_image_id(path: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for rec in read_jsonl(path):
        image_id = str(rec.get("image_id", "")).strip()
        if not image_id:
            raise ValueError(f"Missing image_id in {path}")
        if image_id in out:
            raise ValueError(f"Duplicate image_id={image_id!r} in {path}")
        out[image_id] = rec
    return out


def materialize_file(src: Path, dst: Path, mode: str, overwrite: bool = False) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        if overwrite:
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        else:
            return

    if mode == "copy":
        shutil.copy2(src, dst)
        return

    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            shutil.copy2(src, dst)
            return

    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t", "keep"}


def parse_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return default


def parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except Exception:
        return default


def sanitize_token(text: str) -> str:
    out = []
    for ch in str(text):
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        else:
            out.append("_")
    value = "".join(out).strip("_")
    while "__" in value:
        value = value.replace("__", "_")
    return value or "unknown"


def density_bucket(n: int) -> str:
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    if 2 <= n <= 5:
        return "2-5"
    if 6 <= n <= 20:
        return "6-20"
    if 21 <= n <= 50:
        return "21-50"
    if 51 <= n <= 100:
        return "51-100"
    return ">100"


def counter_to_sorted_dict(counter: Counter) -> Dict[str, int]:
    return {str(k): int(counter[k]) for k in sorted(counter)}


def most_common_or_none(counter: Counter) -> Optional[str]:
    if not counter:
        return None
    return str(counter.most_common(1)[0][0])


def join_sorted(items: Iterable[str]) -> str:
    return "|".join(sorted({str(x) for x in items if str(x) != ""}))


def provenance_priority(value: Optional[str]) -> int:
    if not value:
        return 99
    return int(PROVENANCE_PRIORITY.get(str(value), 50))


def safe_instance_bbox(inst: Dict[str, Any]) -> Optional[List[float]]:
    bbox = inst.get("mask_bbox_xyxy") or inst.get("bbox_xyxy") or inst.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def bbox_area_ratio(bbox_xyxy: Sequence[float], width: int, height: int) -> Optional[float]:
    if bbox_xyxy is None or len(bbox_xyxy) != 4 or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    if w <= 0 or h <= 0:
        return None
    return (w * h) / float(width * height)


def compute_mask_fill_ratio(inst: Dict[str, Any]) -> Optional[float]:
    value = inst.get("mask_fill_ratio")
    if value is not None:
        return parse_float(value, default=0.0)
    bbox = safe_instance_bbox(inst)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    denom = max(0.0, (x2 - x1) * (y2 - y1))
    if denom <= 0:
        return None
    area = parse_float(inst.get("mask_area"), default=0.0)
    return area / denom if denom > 0 else None


def summarize_values(values: Sequence[float]) -> Tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    xs = [float(v) for v in values]
    return float(sum(xs) / len(xs)), float(median(xs)), float(min(xs)), float(max(xs))


def largest_remainder_allocation(total: int, weights: Dict[str, int]) -> Dict[str, int]:
    keys = list(weights.keys())
    if total <= 0 or not keys:
        return {k: 0 for k in keys}
    positive = {k: max(0, int(v)) for k, v in weights.items()}
    total_weight = sum(positive.values())
    if total_weight <= 0:
        base = total // len(keys)
        rem = total % len(keys)
        out = {k: base for k in keys}
        for key in sorted(keys)[:rem]:
            out[key] += 1
        return out
    raw = {k: total * positive[k] / total_weight for k in keys}
    floor = {k: int(math.floor(v)) for k, v in raw.items()}
    remainder = total - sum(floor.values())
    order = sorted(keys, key=lambda k: (raw[k] - floor[k], positive[k], k), reverse=True)
    out = dict(floor)
    for key in order[:remainder]:
        out[key] += 1
    return out


def shuffle_copy(items: Sequence[Any], rng: random.Random) -> List[Any]:
    out = list(items)
    rng.shuffle(out)
    return out


def group_aware_sample(rows: Sequence[Dict[str, Any]], k: int, rng: random.Random, group_key: str = "group_id") -> List[Dict[str, Any]]:
    if k <= 0 or not rows:
        return []
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[str(row.get(group_key, row.get("image_id", "")))].append(row)

    groups = list(by_group.keys())
    rng.shuffle(groups)
    for group_id in groups:
        rng.shuffle(by_group[group_id])

    selected: List[Dict[str, Any]] = []
    active = [g for g in groups if by_group[g]]
    while len(selected) < k and active:
        rng.shuffle(active)
        next_active: List[str] = []
        for group_id in active:
            if len(selected) >= k:
                break
            pool = by_group[group_id]
            if not pool:
                continue
            selected.append(pool.pop())
            if pool:
                next_active.append(group_id)
        active = next_active
    return selected


def choose_balanced_from_buckets(
    rows: Sequence[Dict[str, Any]],
    target: int,
    preferred_buckets: Sequence[str],
    fallback_buckets: Sequence[str],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    if target <= 0 or not rows:
        return []

    by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        bucket = str(row.get("density_bucket", "0"))
        by_bucket[bucket].append(row)

    selected: List[Dict[str, Any]] = []
    selected_ids = set()

    def take_from(bucket_names: Sequence[str], remaining: int) -> int:
        available = [bucket for bucket in bucket_names if by_bucket.get(bucket)]
        if remaining <= 0 or not available:
            return remaining
        per_bucket = largest_remainder_allocation(remaining, {bucket: len(by_bucket[bucket]) for bucket in available})
        for bucket in available:
            bucket_rows = sorted(
                by_bucket[bucket],
                key=lambda r: (
                    parse_int(r.get("provenance_priority", 99)),
                    -parse_int(r.get("num_queryable_instances", 0)),
                    str(r.get("image_id", "")),
                ),
            )
            chosen = group_aware_sample(bucket_rows, min(len(bucket_rows), per_bucket.get(bucket, 0)), rng)
            for row in chosen:
                image_id = str(row.get("image_id", ""))
                if image_id in selected_ids:
                    continue
                selected.append(row)
                selected_ids.add(image_id)
        return max(0, target - len(selected))

    remaining = take_from(preferred_buckets, target)
    if remaining > 0:
        remaining = take_from(fallback_buckets, remaining)

    if remaining > 0:
        leftovers = [row for row in rows if str(row.get("image_id", "")) not in selected_ids]
        leftovers = sorted(
            leftovers,
            key=lambda r: (
                parse_int(r.get("provenance_priority", 99)),
                -parse_int(r.get("num_queryable_instances", 0)),
                str(r.get("image_id", "")),
            ),
        )
        chosen = group_aware_sample(leftovers, remaining, rng)
        for row in chosen:
            image_id = str(row.get("image_id", ""))
            if image_id in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(image_id)

    rng.shuffle(selected)
    return selected[:target]
