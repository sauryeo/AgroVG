#!/usr/bin/env python3
"""
Minimal PhenoBench -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple.
It does NOT export semantic maps, instance maps, or visibility maps.
Those raw files remain useful for future T2/T3 work, but are not required for a
bbox-based T1 benchmark release.

Expected raw inputs
-------------------
Official public labeled splits only:

<raw_root>/train/
    images/
    semantics/
    plant_instances/
    plant_visibility/
<raw_root>/val/
    images/
    semantics/
    plant_instances/
    plant_visibility/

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
PhenoBench is mapped to two evaluation-level coarse classes:
  - crop
  - weed

Plant instances whose pixels are dominated by partial labels or whose mean
visibility is too low are retained as objects but marked
`ignore_for_query_generation=True`.

Small-object filtering
----------------------
Instances whose final bbox width or height is smaller than `--min-box-side`
are dropped from the output labels before later queryability checks. The
default is 36 so tiny objects do not enter later audit / sampling stages by
default.

Usage
-----
python phenobench_t1_normalized_minimal.py \
  --raw-root /path/to/phenobench \
  --out-root /path/to/normalized/phenobench_t1 \
  --transfer symlink \
  --min-box-side 36
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

# Official semantics:
#   0 background
#   1 crop
#   2 weed
#   3 partial crop
#   4 partial weed
RAW_SEM_TO_COARSE_NAME: Dict[int, str] = {
    1: "crop",
    2: "weed",
    3: "crop",  # partial crop -> crop family, but ignored for query generation
    4: "weed",  # partial weed -> weed family, but ignored for query generation
}
VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Config:
    raw_root: Path
    out_root: Path
    splits: List[str]
    transfer: str
    image_format: str
    visibility_threshold: float
    partial_fraction_threshold: float
    min_box_side: int
    overwrite: bool


@dataclass
class PathsForImage:
    split: str
    stem: str
    image: Path
    semantics: Path
    plant_instances: Path
    plant_visibility: Path


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize PhenoBench into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/PhenoBench"),
        help="Path to extracted official PhenoBench dataset root.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/phenobench"),
        help="Output directory, e.g. normalized/phenobench_t1",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Public labeled splits to process. Defaults to train val.",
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
    parser.add_argument(
        "--visibility-threshold",
        type=float,
        default=0.50,
        help="Instances with mean normalized visibility below this threshold are ignored for query generation.",
    )
    parser.add_argument(
        "--partial-fraction-threshold",
        type=float,
        default=0.50,
        help="Instances with a partial-pixel fraction above this threshold are ignored for query generation.",
    )
    parser.add_argument(
        "--min-box-side",
        type=int,
        default=36,
        help="Drop instances whose final bbox width or height is smaller than this threshold.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs if present.")
    args = parser.parse_args()
    return Config(
        raw_root=args.raw_root,
        out_root=args.out_root,
        splits=list(args.splits),
        transfer=args.transfer,
        image_format=args.image_format,
        visibility_threshold=args.visibility_threshold,
        partial_fraction_threshold=args.partial_fraction_threshold,
        min_box_side=args.min_box_side,
        overwrite=args.overwrite,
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


def read_png(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img)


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
        img.save(dst)


def xyxy_exclusive_from_mask(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def clip_bbox_xyxy(bbox: List[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def date_prefix_from_stem(stem: str) -> str:
    return stem.split("_")[0] if "_" in stem else "unknown"


def canonical_image_id(split: str, stem: str) -> str:
    return f"pb_{split}_{stem}"


def group_id_from_split_and_stem(split: str, stem: str) -> str:
    return f"pb_{split}_{date_prefix_from_stem(stem)}"


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def validate_split_layout(raw_root: Path, split: str) -> None:
    split_root = raw_root / split
    required = [
        split_root / "images",
        split_root / "semantics",
        split_root / "plant_instances",
        split_root / "plant_visibility",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required folders for split='{split}': {missing}\n"
            f"Expected root layout like {raw_root}/train/images, semantics, plant_instances, plant_visibility"
        )


def iter_split_items(raw_root: Path, split: str) -> Iterable[PathsForImage]:
    split_root = raw_root / split
    image_dir = split_root / "images"
    sem_dir = split_root / "semantics"
    inst_dir = split_root / "plant_instances"
    vis_dir = split_root / "plant_visibility"

    image_files = sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_SUFFIXES])
    for image_path in image_files:
        stem = image_path.stem
        sem_path = sem_dir / f"{stem}.png"
        inst_path = inst_dir / f"{stem}.png"
        vis_path = vis_dir / f"{stem}.png"
        if not sem_path.exists() or not inst_path.exists() or not vis_path.exists():
            raise FileNotFoundError(
                f"Missing paired annotation for stem='{stem}' in split='{split}'.\n"
                f"Expected:\n  {sem_path}\n  {inst_path}\n  {vis_path}"
            )
        yield PathsForImage(
            split=split,
            stem=stem,
            image=image_path,
            semantics=sem_path,
            plant_instances=inst_path,
            plant_visibility=vis_path,
        )


# -----------------------------------------------------------------------------
# Label / object helpers
# -----------------------------------------------------------------------------

def dominant_object_class(raw_sem_values: np.ndarray) -> Tuple[Optional[str], Optional[int], Dict[int, int], bool]:
    """
    Returns:
      class_name or None,
      dominant_raw_id or None,
      histogram dict over raw semantic ids present,
      partial_only flag
    """
    if raw_sem_values.size == 0:
        return None, None, {}, True

    unique, counts = np.unique(raw_sem_values, return_counts=True)
    hist = {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())}

    valid_counts = {k: hist.get(k, 0) for k in (1, 2)}
    if valid_counts[1] > 0 or valid_counts[2] > 0:
        dominant_raw_id = 1 if valid_counts[1] >= valid_counts[2] else 2
        return RAW_SEM_TO_COARSE_NAME[dominant_raw_id], dominant_raw_id, hist, False

    partial_counts = {k: hist.get(k, 0) for k in (3, 4)}
    if partial_counts[3] > 0 or partial_counts[4] > 0:
        dominant_raw_id = 3 if partial_counts[3] >= partial_counts[4] else 4
        return RAW_SEM_TO_COARSE_NAME[dominant_raw_id], dominant_raw_id, hist, True

    return None, None, hist, True


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    ensure_dir(images_dir)

    annotations: List[dict] = []
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    ignored_count = 0
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    skipped_instances_no_class = 0

    print("[1/3] Normalizing public labeled PhenoBench splits...", file=sys.stderr)
    for split in cfg.splits:
        validate_split_layout(cfg.raw_root, split)
        print(f"  processing split: {split}", file=sys.stderr)
        for idx, item in enumerate(iter_split_items(cfg.raw_root, split), start=1):
            image_id = canonical_image_id(item.split, item.stem)
            group_id = group_id_from_split_and_stem(item.split, item.stem)
            date_prefix = date_prefix_from_stem(item.stem)

            out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{item.image.suffix.lower()}"
            out_image_path = images_dir / out_image_name
            if cfg.image_format == "png":
                materialize_or_convert_image(item.image, out_image_path, cfg.transfer, cfg.overwrite)
            else:
                materialize_file(item.image, out_image_path, cfg.transfer, cfg.overwrite)

            with Image.open(out_image_path) as img:
                width, height = img.size

            raw_sem = read_png(item.semantics)
            inst_map = read_png(item.plant_instances)
            vis_map = read_png(item.plant_visibility)
            if raw_sem.shape != inst_map.shape or raw_sem.shape != vis_map.shape:
                raise ValueError(
                    f"Shape mismatch for {item.stem}: semantics={raw_sem.shape}, instances={inst_map.shape}, visibility={vis_map.shape}"
                )

            instances: List[dict] = []
            queryable_families: Counter[str] = Counter()
            instance_ids = np.unique(inst_map)
            instance_ids = instance_ids[instance_ids > 0]

            for local_idx, inst_id in enumerate(instance_ids.tolist(), start=1):
                mask = inst_map == inst_id
                if not mask.any():
                    continue

                bbox = xyxy_exclusive_from_mask(mask)
                if bbox is None:
                    dropped_invalid_boxes += 1
                    continue
                bbox = clip_bbox_xyxy(bbox, width, height)
                if bbox is None:
                    dropped_invalid_boxes += 1
                    continue
                bbox_w = bbox[2] - bbox[0]
                bbox_h = bbox[3] - bbox[1]
                if bbox_w < cfg.min_box_side or bbox_h < cfg.min_box_side:
                    dropped_small_boxes += 1
                    continue

                raw_sem_values = raw_sem[mask]
                class_name, dominant_raw_id, raw_sem_hist, partial_only = dominant_object_class(raw_sem_values)
                if class_name is None:
                    skipped_instances_no_class += 1
                    continue

                area_px = int(mask.sum())
                mean_visibility = float(vis_map[mask].mean() / 255.0) if mask.any() else 0.0
                partial_pixels = raw_sem_hist.get(3, 0) + raw_sem_hist.get(4, 0)
                partial_fraction = float(partial_pixels / area_px) if area_px > 0 else 1.0
                ignore_for_query = bool(
                    partial_only
                    or partial_fraction >= cfg.partial_fraction_threshold
                    or mean_visibility < cfg.visibility_threshold
                )

                instance = {
                    "object_id": f"{image_id}_obj_{local_idx:04d}",
                    "class_family_global": class_name,
                    "class_coarse": class_name,
                    "class_fine": f"{class_name}_unspecified",
                    "bbox_xyxy": bbox,
                    "ignore_for_query_generation": ignore_for_query,
                    "stem_xy": None,
                    "raw_label_id": int(dominant_raw_id) if dominant_raw_id is not None else None,
                }
                instances.append(instance)
                coarse_counter[class_name] += 1
                fine_counter[f"{class_name}_unspecified"] += 1
                if ignore_for_query:
                    ignored_count += 1
                else:
                    queryable_families[class_name] += 1

            num_instances = len(instances)
            num_queryable = sum(1 for x in instances if not x["ignore_for_query_generation"])
            split_counter[split] += 1

            annotation_record = {
                "image_id": image_id,
                "source": "phenobench",
                "sensor_type": "uav",
                "scene_family": "crop_weed",
                "task_candidates": ["T1"],
                "annotation_type": "bbox",
                "rgb_relpath": f"images/{out_image_name}",
                "width": width,
                "height": height,
                "group_id": group_id,
                "split_source": split,
                "meta": {
                    "raw_stem": item.stem,
                    "date_prefix": date_prefix,
                    "num_instances": num_instances,
                    "num_queryable_instances": num_queryable,
                    "queryable_families": sorted(queryable_families.keys()),
                    "query_capabilities": {
                        "can_single": num_queryable >= 1,
                        "can_multi": num_queryable >= 2,
                        "can_empty": True,
                    },
                },
                "instances": instances,
            }
            annotations.append(annotation_record)

            if idx % 250 == 0:
                print(f"    processed {idx} images in split {split}", file=sys.stderr)

    annotations.sort(key=lambda x: x["image_id"])

    print("[2/3] Writing annotations...", file=sys.stderr)
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "PhenoBench",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "Official semantics collapsed to crop/weed; partial labels retained but ignored for query generation when needed",
        "visibility_threshold": cfg.visibility_threshold,
        "partial_fraction_threshold": cfg.partial_fraction_threshold,
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_ignored_instances": ignored_count,
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_small_boxes_dropped": dropped_small_boxes,
        "num_instances_skipped_no_class": skipped_instances_no_class,
        "box_filter": {
            "min_box_side": cfg.min_box_side,
        },
        "split_hist": dict(sorted(split_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
    }
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[3/3] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {sum(len(x['instances']) for x in annotations)} objects", file=sys.stderr)
    if dropped_invalid_boxes:
        print(f"  [WARN] invalid boxes dropped: {dropped_invalid_boxes}", file=sys.stderr)
    if dropped_small_boxes:
        print(f"  [INFO] small boxes dropped: {dropped_small_boxes} (min_box_side={cfg.min_box_side})", file=sys.stderr)
    if skipped_instances_no_class:
        print(f"  [WARN] instances skipped for missing dominant class: {skipped_instances_no_class}", file=sys.stderr)


if __name__ == "__main__":
    main()
