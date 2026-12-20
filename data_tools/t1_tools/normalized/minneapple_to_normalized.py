#!/usr/bin/env python3
"""
Minimal MinneApple -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple.
It does NOT export instance masks in the release format because this converter is
for T1 only. (You can derive T2 later from the same raw masks if needed.)

Expected raw inputs
-------------------
<raw_root>/
  train/
    images/
    masks/
  test_data/
    segmentation/
      images/
      masks/
    detection/
      images/
    counting/
      images/

This converter uses only the labeled subsets:
  - train/images + train/masks
  - test_data/segmentation/images + test_data/segmentation/masks

The challenge-only image subsets under test_data/detection and test_data/counting
are intentionally ignored here because they do not provide masks needed to derive
instance boxes in this layout.

MinneApple mask assumption
--------------------------
The official MinneApple loader treats each mask as a single-channel image where:
  - 0 = background
  - each non-zero integer value corresponds to one apple instance
and then extracts bounding boxes directly from those instance ids.
This converter follows the same assumption.

Output
------
<out_root>/
  images/
  annotations.jsonl
  stats.json

Each line in annotations.jsonl is one image record with all bbox instances.

Task alignment
--------------
This converter is designed for:
  T1 = Generalized Instance Grounding (bbox)

Label policy
------------
MinneApple contains only apple instances, so we map each valid instance to:
  - class_family_global = fruit
  - class_coarse        = fruit
  - class_fine          = apple

Usage
-----
python minneapple_t1_normalized_minimal.py \
  --raw-root /path/to/MinneApple/dataset \
  --out-root /path/to/normalized/minneapple_t1 \
  --transfer symlink \
  --image-format png
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VALID_MASK_SUFFIXES = {".png", ".tif", ".tiff"}


@dataclass
class Config:
    raw_root: Path
    out_root: Path
    transfer: str
    image_format: str
    overwrite: bool
    strict: bool
    max_images: Optional[int]
    min_box_area: int
    min_box_side: int


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize MinneApple into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/MinneApple"),
        help="Path to MinneApple dataset root containing train/ and test_data/",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/minneapple"),
        help="Output directory, e.g. normalized/minneapple_t1",
    )
    parser.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="symlink",
        help="How to materialize images into the normalized images/ directory.",
    )
    parser.add_argument(
        "--image-format",
        choices=["png", "preserve"],
        default="png",
        help="If 'png', all normalized images are written as PNG.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs if present.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if required image / mask files are missing or duplicated.",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument(
        "--min-box-area",
        type=int,
        default=4,
        help="Skip instances whose bbox area is smaller than this threshold.",
    )
    parser.add_argument(
        "--min-box-side",
        type=int,
        default=2,
        help="Skip instances whose bbox width or height is smaller than this threshold.",
    )
    args = parser.parse_args()
    return Config(
        raw_root=args.raw_root,
        out_root=args.out_root,
        transfer=args.transfer,
        image_format=args.image_format,
        overwrite=args.overwrite,
        strict=args.strict,
        max_images=args.max_images,
        min_box_area=args.min_box_area,
        min_box_side=args.min_box_side,
    )


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def materialize_file(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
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


def materialize_or_convert_image(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        if overwrite:
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        else:
            return

    if src.suffix.lower() == ".png":
        materialize_file(src, dst, mode, overwrite=True)
        return

    with Image.open(src) as img:
        img.convert("RGB").save(dst)


def clip_bbox_xyxy(bbox: List[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def infer_group_id(split_source: str, stem: str) -> str:
    """
    MinneApple public layout does not expose a reliable official sequence/group id
    in the folder structure. We therefore use a conservative grouping heuristic:
      1) prefix before first '_' or '-'
      2) else fall back to split_source
    """
    token = re.split(r"[_-]", stem)[0].strip()
    if token:
        return f"ma_{split_source}_{token}"
    return f"ma_{split_source}"


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def paired_items_from_dir(images_dir: Path, masks_dir: Path, split_source: str, strict: bool) -> List[Tuple[str, Path, Path, str]]:
    if not images_dir.exists():
        if strict:
            raise FileNotFoundError(f"Missing images dir: {images_dir}")
        return []
    if not masks_dir.exists():
        if strict:
            raise FileNotFoundError(f"Missing masks dir: {masks_dir}")
        return []

    image_index: Dict[str, Path] = {}
    mask_index: Dict[str, Path] = {}

    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VALID_IMAGE_SUFFIXES:
            continue
        image_index[path.stem] = path

    for path in sorted(masks_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VALID_MASK_SUFFIXES:
            continue
        mask_index[path.stem] = path

    stems = sorted(set(image_index.keys()) & set(mask_index.keys()))
    if strict:
        missing_images = sorted(set(mask_index.keys()) - set(image_index.keys()))
        missing_masks = sorted(set(image_index.keys()) - set(mask_index.keys()))
        if missing_images:
            raise RuntimeError(f"{split_source}: mask-without-image stems found: {missing_images[:10]}")
        if missing_masks:
            raise RuntimeError(f"{split_source}: image-without-mask stems found: {missing_masks[:10]}")

    return [(stem, image_index[stem], mask_index[stem], split_source) for stem in stems]


def discover_labeled_pairs(raw_root: Path, strict: bool) -> List[Tuple[str, Path, Path, str]]:
    train_pairs = paired_items_from_dir(
        raw_root / "train" / "images",
        raw_root / "train" / "masks",
        split_source="train",
        strict=strict,
    )
    seg_test_pairs = paired_items_from_dir(
        raw_root / "test_data" / "segmentation" / "images",
        raw_root / "test_data" / "segmentation" / "masks",
        split_source="test_segmentation",
        strict=strict,
    )
    return train_pairs + seg_test_pairs


# -----------------------------------------------------------------------------
# Mask parsing
# -----------------------------------------------------------------------------

def read_mask_preserve(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img)


def connected_components_binary(mask: np.ndarray) -> List[np.ndarray]:
    """Simple 4-connected components for fallback binary masks."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components: List[np.ndarray] = []

    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        pixels: List[Tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        comp = np.zeros((h, w), dtype=bool)
        for y, x in pixels:
            comp[y, x] = True
        components.append(comp)
    return components


def extract_instance_masks(mask_arr: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """
    Return a list of (raw_instance_id, binary_mask).

    Primary path: single-channel instance ids where 0=background and each non-zero
    value corresponds to one instance (the official MinneApple loader behavior).

    Fallbacks:
      - RGB/3-channel masks: each unique non-black color is treated as one instance.
      - binary masks: run connected-components to split instances.
    """
    instances: List[Tuple[int, np.ndarray]] = []

    # Case 1: grayscale / indexed mask
    if mask_arr.ndim == 2:
        obj_ids = np.unique(mask_arr)
        obj_ids = [int(x) for x in obj_ids.tolist() if int(x) != 0]
        if len(obj_ids) == 1:
            # Could be a binary mask with a single value (e.g. 255) for all apples.
            binary = mask_arr != 0
            comps = connected_components_binary(binary)
            for i, comp in enumerate(comps, start=1):
                instances.append((i, comp))
            return instances

        for obj_id in obj_ids:
            comp = mask_arr == obj_id
            if comp.any():
                instances.append((obj_id, comp))
        return instances

    # Case 2: RGB / multi-channel color mask
    if mask_arr.ndim == 3:
        flat = mask_arr.reshape(-1, mask_arr.shape[-1])
        uniq = np.unique(flat, axis=0)
        non_bg = [u for u in uniq.tolist() if any(int(v) != 0 for v in u)]
        if len(non_bg) == 1:
            color = np.array(non_bg[0], dtype=mask_arr.dtype)
            binary = np.all(mask_arr == color[None, None, :], axis=-1)
            comps = connected_components_binary(binary)
            for i, comp in enumerate(comps, start=1):
                instances.append((i, comp))
            return instances

        for idx, color_list in enumerate(non_bg, start=1):
            color = np.array(color_list, dtype=mask_arr.dtype)
            comp = np.all(mask_arr == color[None, None, :], axis=-1)
            if comp.any():
                instances.append((idx, comp))
        return instances

    raise ValueError(f"Unsupported mask shape: {mask_arr.shape}")


def bbox_from_mask(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def centroid_from_mask(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.mean()), float(ys.mean())]


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    for p in [images_dir, annotations_path.parent]:
        ensure_dir(p)

    if annotations_path.exists() and not cfg.overwrite:
        raise FileExistsError(f"Output already exists: {annotations_path}. Pass --overwrite to rebuild.")

    print("[1/4] Discovering labeled MinneApple subsets...", file=sys.stderr)
    pairs = discover_labeled_pairs(cfg.raw_root, strict=cfg.strict)
    if cfg.max_images is not None:
        pairs = pairs[: cfg.max_images]
    print(f"  found {len(pairs)} labeled image/mask pairs", file=sys.stderr)

    annotations: List[dict] = []
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()

    print("[2/4] Normalizing images and masks -> bbox instances...", file=sys.stderr)
    for idx, (stem, image_path, mask_path, split_source) in enumerate(pairs, start=1):
        image_id = f"ma_{split_source}_{stem}"
        group_id = infer_group_id(split_source, stem)

        out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{image_path.suffix.lower()}"
        out_image_path = images_dir / out_image_name
        if cfg.image_format == "png":
            materialize_or_convert_image(image_path, out_image_path, cfg.transfer, cfg.overwrite)
        else:
            materialize_file(image_path, out_image_path, cfg.transfer, cfg.overwrite)

        with Image.open(out_image_path) as img:
            width, height = img.size

        mask_arr = read_mask_preserve(mask_path)
        instance_masks = extract_instance_masks(mask_arr)

        instances: List[dict] = []
        for local_idx, (raw_instance_id, bin_mask) in enumerate(instance_masks, start=1):
            bbox_xyxy = bbox_from_mask(bin_mask)
            if bbox_xyxy is None:
                dropped_invalid_boxes += 1
                continue
            bbox_xyxy = clip_bbox_xyxy(bbox_xyxy, width, height)
            if bbox_xyxy is None:
                dropped_invalid_boxes += 1
                continue

            bw = bbox_xyxy[2] - bbox_xyxy[0]
            bh = bbox_xyxy[3] - bbox_xyxy[1]
            area = bw * bh
            if bw < cfg.min_box_side or bh < cfg.min_box_side or area < cfg.min_box_area:
                dropped_small_boxes += 1
                continue

            instance = {
                "object_id": f"{image_id}_obj_{local_idx:04d}",
                "class_family_global": "fruit",
                "class_coarse": "fruit",
                "class_fine": "apple",
                "bbox_xyxy": bbox_xyxy,
                "ignore_for_query_generation": False,
                "stem_xy": centroid_from_mask(bin_mask),
                "raw_label_id": int(raw_instance_id),
            }
            instances.append(instance)
            coarse_counter["fruit"] += 1
            fine_counter["apple"] += 1

        num_instances = len(instances)
        num_queryable = num_instances
        split_counter[split_source] += 1

        annotation_record = {
            "image_id": image_id,
            "source": "minneapple",
            "sensor_type": "ground",
            "scene_family": "fruit",
            "task_candidates": ["T1"],
            "annotation_type": "bbox",
            "rgb_relpath": f"images/{out_image_name}",
            "width": width,
            "height": height,
            "group_id": group_id,
            "split_source": split_source,
            "meta": {
                "raw_stem": stem,
                "num_instances": num_instances,
                "num_queryable_instances": num_queryable,
                "queryable_families": ["fruit"] if num_queryable > 0 else [],
                "query_capabilities": {
                    "can_single": num_queryable >= 1,
                    "can_multi": num_queryable >= 2,
                    "can_empty": True,
                },
            },
            "instances": instances,
        }
        annotations.append(annotation_record)

        if idx % 200 == 0:
            print(f"  processed {idx}/{len(pairs)} images", file=sys.stderr)

    print("[3/4] Writing manifests...", file=sys.stderr)
    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "MinneApple",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "All valid instances mapped to fruit/apple",
        "mask_policy": "Boxes derived from official instance masks; unlabeled detection/counting subsets ignored",
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_small_boxes_dropped": dropped_small_boxes,
        "split_hist": dict(sorted(split_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
    }
    ensure_dir(stats_path.parent)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {sum(len(x['instances']) for x in annotations)} objects", file=sys.stderr)
    print(f"  output:         {cfg.out_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
