#!/usr/bin/env python3
"""
Minimal MageFruits -> T2 normalized converter.

Goal
----
Produce only the information needed for the T2 benchmark:
  - normalized RGB images
  - one normalized uint16 local-instance map per image
  - one clean annotation manifest with per-instance metadata
  - one dataset-level stats file

This script uses the native YOLO polygon annotations provided by MageFruits.
It does NOT derive masks from boxes or weak labels.

Subset policy
-------------
The raw subsets `Mega_Bluberry` and `Mega_Peach` share the same polygon format,
so they are processed by one converter script. However, they are NOT collapsed
into one undifferentiated source:
  - `Mega_Bluberry` is exported as source `magefruits_blueberry`
  - `Mega_Peach` is exported as source `magefruits_peach`

This keeps downstream audit/sampling flexible while still using one unified
normalization entry point.

Expected raw inputs
-------------------
<raw_root>/Mega_Bluberry/
    images/{train,val,test}/*.png
    labels/{train,val,test}/*.txt
<raw_root>/Mega_Peach/
    images/{train,val,test}/*.png
    labels/{train,val,test}/*.txt

Output
------
<out_root>/
  images/
  instance_maps/
  annotations.jsonl
  stats.json

Each line in annotations.jsonl is one image record with all mask instances.
The saved instance map is uint16:
  - 0 = background
  - 1..N = local contiguous instance ids for that image

Task alignment
--------------
This converter is designed for:
  T2 = Generalized Instance Grounding (mask)

Usage
-----
python magefruits_to_normalized.py \
  --raw-root data/raw/MageFruits \
  --out-root data/normalized/t2/magefruits \
  --subsets Mega_Bluberry Mega_Peach \
  --transfer hardlink \
  --image-format preserve
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class SubsetSpec:
    raw_name: str
    subset_key: str
    source_name: str
    scene_family: str
    coarse_name: str


SUBSET_SPECS: Dict[str, SubsetSpec] = {
    "Mega_Bluberry": SubsetSpec(
        raw_name="Mega_Bluberry",
        subset_key="blueberry",
        source_name="magefruits_blueberry",
        scene_family="fruit_blueberry",
        coarse_name="blueberry",
    ),
    "Mega_Peach": SubsetSpec(
        raw_name="Mega_Peach",
        subset_key="peach",
        source_name="magefruits_peach",
        scene_family="fruit_peach",
        coarse_name="peach",
    ),
    "Mega_Strawberry": SubsetSpec(
        raw_name="Mega_Strawberry",
        subset_key="strawberry",
        source_name="magefruits_strawberry",
        scene_family="fruit_strawberry",
        coarse_name="strawberry",
    ),
}


@dataclass
class Config:
    raw_root: Path
    out_root: Path
    subsets: List[str]
    splits: List[str]
    transfer: str
    image_format: str
    min_mask_area: int
    min_mask_box_side: int
    overwrite: bool
    max_images_per_split: Optional[int]


@dataclass
class PathsForImage:
    subset: str
    split: str
    stem: str
    image: Path
    label: Path


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize MageFruits polygon annotations into a minimal T2 instance-mask format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/MageFruits"),
        help="Path to MageFruits dataset root.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t2/magefruits"),
        help="Output directory for the normalized T2 source.",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["Mega_Bluberry", "Mega_Peach"],
        choices=sorted(SUBSET_SPECS.keys()),
        help="Raw subsets to process. Defaults to Mega_Bluberry Mega_Peach.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to process. Defaults to train val test.",
    )
    parser.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="hardlink",
        help="How to materialize images into the normalized images/ directory.",
    )
    parser.add_argument(
        "--image-format",
        choices=["png", "preserve"],
        default="preserve",
        help="If 'png', all normalized RGB images are written as PNG. 'preserve' keeps original suffixes.",
    )
    parser.add_argument(
        "--min-mask-area",
        type=int,
        default=16,
        help="Drop instances whose rasterized mask area is smaller than this threshold.",
    )
    parser.add_argument(
        "--min-mask-box-side",
        type=int,
        default=4,
        help="Drop instances whose mask bbox width or height is smaller than this threshold.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs if present.")
    parser.add_argument("--max-images-per-split", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()
    return Config(
        raw_root=args.raw_root,
        out_root=args.out_root,
        subsets=list(args.subsets),
        splits=list(args.splits),
        transfer=args.transfer,
        image_format=args.image_format,
        min_mask_area=args.min_mask_area,
        min_mask_box_side=args.min_mask_box_side,
        overwrite=args.overwrite,
        max_images_per_split=args.max_images_per_split,
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_uint16_png(path: Path, array: np.ndarray, overwrite: bool) -> None:
    ensure_dir(path.parent)
    if (path.exists() or path.is_symlink()) and not overwrite:
        return
    if path.exists() or path.is_symlink():
        path.unlink()
    Image.fromarray(array.astype(np.uint16), mode="I;16").save(path)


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


def canonical_image_id(spec: SubsetSpec, split: str, stem: str) -> str:
    return f"mf_{spec.subset_key}_{split}_{stem}"


def raw_label_name(spec: SubsetSpec, raw_label_id: int) -> str:
    return f"{spec.subset_key}_raw_{raw_label_id}"


def validate_subset_layout(raw_root: Path, subset: str, split: str) -> None:
    subset_root = raw_root / subset
    image_dir = subset_root / "images" / split
    label_dir = subset_root / "labels" / split
    if not subset_root.is_dir():
        raise FileNotFoundError(f"Subset not found: {subset_root}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image split directory not found: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label split directory not found: {label_dir}")


def iter_subset_items(raw_root: Path, subset: str, split: str) -> Iterable[PathsForImage]:
    subset_root = raw_root / subset
    image_dir = subset_root / "images" / split
    label_dir = subset_root / "labels" / split
    for image_path in sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_SUFFIXES):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for image: {image_path}")
        yield PathsForImage(
            subset=subset,
            split=split,
            stem=image_path.stem,
            image=image_path,
            label=label_path,
        )


def parse_yolo_polygon_line(line: str) -> Tuple[int, List[Tuple[float, float]]]:
    parts = line.strip().split()
    if len(parts) < 7:
        raise ValueError(f"Polygon row has fewer than 3 points: {line!r}")
    if len(parts) % 2 == 0:
        raise ValueError(f"Polygon row has malformed xy pairs: {line!r}")

    raw_label_id = int(parts[0])
    coords = [float(x) for x in parts[1:]]
    points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    return raw_label_id, points


def denormalize_points(points: Sequence[Tuple[float, float]], width: int, height: int) -> List[Tuple[float, float]]:
    denorm: List[Tuple[float, float]] = []
    for x, y in points:
        px = min(max(x * width, 0.0), float(max(width - 1, 0)))
        py = min(max(y * height, 0.0), float(max(height - 1, 0)))
        denorm.append((px, py))
    return denorm


def rasterize_polygon_patch(points_xy: Sequence[Tuple[float, float]], width: int, height: int) -> Tuple[Optional[np.ndarray], Optional[List[int]]]:
    if len(points_xy) < 3:
        return None, None

    xs = [p[0] for p in points_xy]
    ys = [p[1] for p in points_xy]
    x1 = max(0, int(math.floor(min(xs))))
    y1 = max(0, int(math.floor(min(ys))))
    x2 = min(width, int(math.floor(max(xs))) + 1)
    y2 = min(height, int(math.floor(max(ys))) + 1)
    if x2 <= x1 or y2 <= y1:
        return None, None

    patch_w = x2 - x1
    patch_h = y2 - y1
    patch = Image.new("L", (patch_w, patch_h), 0)
    draw = ImageDraw.Draw(patch)
    shifted_points = [(x - x1, y - y1) for x, y in points_xy]
    draw.polygon(shifted_points, outline=1, fill=1)
    mask_patch = np.array(patch, dtype=np.uint8) > 0
    bbox_patch = xyxy_exclusive_from_mask(mask_patch)
    if bbox_patch is None:
        return None, None

    mask_patch = mask_patch[bbox_patch[1] : bbox_patch[3], bbox_patch[0] : bbox_patch[2]]
    bbox_xyxy = [x1 + bbox_patch[0], y1 + bbox_patch[1], x1 + bbox_patch[2], y1 + bbox_patch[3]]
    bbox_xyxy = clip_bbox_xyxy(bbox_xyxy, width, height)
    if bbox_xyxy is None:
        return None, None
    return mask_patch, bbox_xyxy


def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    instance_maps_dir = cfg.out_root / "instance_maps"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    ensure_dir(images_dir)
    ensure_dir(instance_maps_dir)

    annotations: List[dict] = []
    split_counter: Counter[str] = Counter()
    subset_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    raw_label_counter: Counter[str] = Counter()
    stats_counter: Counter[str] = Counter()

    print("[1/3] Normalizing MageFruits splits for T2...", file=sys.stderr)
    for subset in cfg.subsets:
        spec = SUBSET_SPECS[subset]
        print(f"  subset: {subset}", file=sys.stderr)
        for split in cfg.splits:
            validate_subset_layout(cfg.raw_root, subset, split)
            items = list(iter_subset_items(cfg.raw_root, subset, split))
            if cfg.max_images_per_split is not None:
                items = items[: cfg.max_images_per_split]
            print(f"    split: {split} ({len(items)} images)", file=sys.stderr)

            for idx, item in enumerate(items, start=1):
                image_id = canonical_image_id(spec, item.split, item.stem)
                group_id = image_id

                out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{item.image.suffix.lower()}"
                out_image_path = images_dir / out_image_name
                if cfg.image_format == "png":
                    materialize_or_convert_image(item.image, out_image_path, cfg.transfer, cfg.overwrite)
                else:
                    materialize_file(item.image, out_image_path, cfg.transfer, cfg.overwrite)

                with Image.open(item.image) as img:
                    width, height = img.size

                local_instance_map = np.zeros((height, width), dtype=np.uint16)
                raw_lines = item.label.read_text(encoding="utf-8-sig").splitlines()
                emitted_instances: List[dict] = []
                queryable_families: Counter[str] = Counter()
                raw_class_ids_present: Counter[int] = Counter()
                overlap_pixels_total = 0

                for line_idx, raw_line in enumerate(raw_lines, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue

                    try:
                        raw_label_id, points_norm = parse_yolo_polygon_line(line)
                    except ValueError:
                        stats_counter["invalid_polygon_rows"] += 1
                        continue

                    raw_class_ids_present[raw_label_id] += 1
                    points_xy = denormalize_points(points_norm, width, height)
                    mask_patch, mask_bbox_xyxy = rasterize_polygon_patch(points_xy, width, height)
                    if mask_patch is None or mask_bbox_xyxy is None:
                        stats_counter["dropped_invalid_masks"] += 1
                        continue

                    mask_area = int(mask_patch.sum())
                    bbox_w = mask_bbox_xyxy[2] - mask_bbox_xyxy[0]
                    bbox_h = mask_bbox_xyxy[3] - mask_bbox_xyxy[1]
                    if mask_area < cfg.min_mask_area or bbox_w < cfg.min_mask_box_side or bbox_h < cfg.min_mask_box_side:
                        stats_counter["dropped_small_masks"] += 1
                        continue

                    y1, y2 = mask_bbox_xyxy[1], mask_bbox_xyxy[3]
                    x1, x2 = mask_bbox_xyxy[0], mask_bbox_xyxy[2]
                    patch_view = local_instance_map[y1:y2, x1:x2]
                    overlap_pixels = int(np.count_nonzero(mask_patch & (patch_view > 0)))
                    if overlap_pixels > 0:
                        stats_counter["instances_with_overlap"] += 1
                        stats_counter["overlap_pixels"] += overlap_pixels
                        overlap_pixels_total += overlap_pixels

                    local_instance_id = len(emitted_instances) + 1
                    if local_instance_id > np.iinfo(np.uint16).max:
                        raise ValueError(f"Too many instances in image {image_id}: {local_instance_id}")

                    patch_view[mask_patch] = np.uint16(local_instance_id)

                    coarse_name = spec.coarse_name
                    fine_name = spec.coarse_name
                    local_mask_area = mask_area
                    mask_area_ratio = float(local_mask_area / float(width * height)) if width > 0 and height > 0 else 0.0
                    raw_label_key = raw_label_name(spec, raw_label_id)
                    instance = {
                        "object_id": f"{image_id}_obj_{local_instance_id:04d}",
                        "instance_local_id": local_instance_id,
                        "source_instance_id": line_idx,
                        "class_family_global": "fruit",
                        "class_coarse": coarse_name,
                        "class_fine": fine_name,
                        "bbox_xyxy": mask_bbox_xyxy,
                        "mask_bbox_xyxy": mask_bbox_xyxy,
                        "mask_area": local_mask_area,
                        "mask_area_ratio": mask_area_ratio,
                        "ignore_for_query_generation": False,
                        "stem_xy": None,
                        "raw_label_id": raw_label_id,
                        "raw_label_name": raw_label_key,
                        "polygon_num_points": len(points_xy),
                        "overlap_pixels_with_previous": overlap_pixels,
                    }
                    emitted_instances.append(instance)
                    coarse_counter[coarse_name] += 1
                    fine_counter[fine_name] += 1
                    raw_label_counter[raw_label_key] += 1
                    queryable_families[coarse_name] += 1
                    stats_counter["queryable_instances"] += 1

                instance_map_path = instance_maps_dir / f"{image_id}.png"
                save_uint16_png(instance_map_path, local_instance_map, overwrite=cfg.overwrite)

                num_instances = len(emitted_instances)
                num_queryable = num_instances
                split_counter[split] += 1
                subset_counter[spec.subset_key] += 1
                source_counter[spec.source_name] += 1
                stats_counter["images"] += 1
                stats_counter["raw_polygon_rows"] += sum(1 for x in raw_lines if x.strip())
                stats_counter["emitted_instances"] += num_instances

                if idx % 250 == 0:
                    print(f"      processed {idx}/{len(items)} images in {subset}/{split}", file=sys.stderr)

                annotations.append(
                    {
                        "image_id": image_id,
                        "source": spec.source_name,
                        "dataset_name": "MageFruits",
                        "sensor_type": "rgb",
                        "scene_family": spec.scene_family,
                        "task_candidates": ["T2"],
                        "annotation_type": "instance_mask",
                        "rgb_relpath": f"images/{out_image_name}",
                        "mask_relpath": f"instance_maps/{image_id}.png",
                        "width": width,
                        "height": height,
                        "group_id": group_id,
                        "split_source": split,
                        "meta": {
                            "raw_subset_name": subset,
                            "subset_name": spec.subset_key,
                            "mask_encoding": "uint16_instance_map",
                            "mask_provenance": "native_polygon_rasterized",
                            "raw_image_path": str(item.image),
                            "raw_label_path": str(item.label),
                            "num_raw_polygon_rows": sum(1 for x in raw_lines if x.strip()),
                            "num_instances": num_instances,
                            "num_queryable_instances": num_queryable,
                            "queryable_families": sorted(queryable_families.keys()),
                            "query_capabilities": {
                                "can_single": num_queryable > 0,
                                "can_multi": any(v >= 2 for v in queryable_families.values()),
                                "can_empty": True,
                            },
                            "raw_class_ids_present": sorted(int(x) for x in raw_class_ids_present.keys()),
                            "overlap_pixels_after_rasterization": overlap_pixels_total,
                            "min_mask_area": cfg.min_mask_area,
                            "min_mask_box_side": cfg.min_mask_box_side,
                        },
                        "instances": emitted_instances,
                    }
                )

    print("[2/3] Writing manifests...", file=sys.stderr)
    write_jsonl(annotations_path, annotations)
    stats = {
        "dataset_name": "MageFruits",
        "normalized_for": "T2 Generalized Instance Grounding (mask)",
        "annotation_type": "instance_mask",
        "mask_source": "native polygon labels",
        "mask_encoding": "uint16_instance_map",
        "mask_provenance": "native_polygon_rasterized",
        "processed_subsets": cfg.subsets,
        "min_mask_area": cfg.min_mask_area,
        "min_mask_box_side": cfg.min_mask_box_side,
        "output_files": {
            "images_dir": "images/",
            "instance_maps_dir": "instance_maps/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": int(stats_counter["images"]),
        "num_raw_polygon_rows": int(stats_counter["raw_polygon_rows"]),
        "num_emitted_instances": int(stats_counter["emitted_instances"]),
        "num_queryable_instances": int(stats_counter["queryable_instances"]),
        "num_invalid_polygon_rows": int(stats_counter["invalid_polygon_rows"]),
        "num_invalid_masks_dropped": int(stats_counter["dropped_invalid_masks"]),
        "num_small_masks_dropped": int(stats_counter["dropped_small_masks"]),
        "num_instances_with_overlap": int(stats_counter["instances_with_overlap"]),
        "num_overlap_pixels": int(stats_counter["overlap_pixels"]),
        "split_hist": dict(split_counter),
        "subset_hist": dict(subset_counter),
        "source_hist": dict(source_counter),
        "coarse_class_hist": dict(coarse_counter),
        "fine_class_hist": dict(fine_counter),
        "raw_label_hist": dict(raw_label_counter),
    }
    ensure_dir(stats_path.parent)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[3/3] Done.", file=sys.stderr)
    print(f"  images written: {stats['num_images']}", file=sys.stderr)
    print(f"  emitted instances: {stats['num_emitted_instances']}", file=sys.stderr)
    if stats["num_small_masks_dropped"] > 0:
        print(
            f"  [INFO] small masks dropped: {stats['num_small_masks_dropped']} "
            f"(min_mask_area={cfg.min_mask_area}, min_mask_box_side={cfg.min_mask_box_side})",
            file=sys.stderr,
        )
    if stats["num_instances_with_overlap"] > 0:
        print(
            f"  [INFO] overlap resolved by later-polygon overwrite: "
            f"{stats['num_instances_with_overlap']} instances, {stats['num_overlap_pixels']} pixels",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
