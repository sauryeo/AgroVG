#!/usr/bin/env python3
"""
Minimal Dumortier -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This converter is intentionally aligned with the minimal normalized schema used
by the other bbox datasets in this workspace.

Expected raw inputs
-------------------
<raw_root>/
  annotations.csv
  README.txt                # optional
  images/
    *.png

The current script is designed for the subset:
  dataset/Dumortier/jelled_annotations_finetuning_DF

CSV format
----------
The annotation CSV is expected to contain at least:
  image_path,xmin,ymin,xmax,ymax,label,width,height

Output
------
<out_root>/
  images/
  annotations.jsonl
  stats.json

By default the normalized source name is "dumortier". If you need this subset
to temporarily fall under an existing source bucket in an older sampling policy,
you can override it with --source-name, for example --source-name oam_tcd.

Task alignment
--------------
This converter is designed for:
  T1 = Generalized Instance Grounding (bbox)

Label policy
------------
All valid boxes are mapped to one single tree label:
  - class_family_global = tree
  - class_coarse        = tree
  - class_fine          = tree

Usage
-----
python dumortier_to_normalized.py \
  --raw-root data/raw/Dumortier/jelled_annotations_finetuning_DF \
  --out-root data/normalized/t1/dumortier \
  --transfer symlink \
  --image-format preserve \
  --min-box-side 16

If you manually screen images using the generated visualized/ directory, you can
store the rejected filenames in excluded_images.txt under the raw subset root.
Those images will then be skipped automatically during normalization.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image


FILENAME_RE = re.compile(
    r"^tile_(?P<tile_x>\d+)_(?P<tile_y>\d+)_lat_(?P<lat>[-+]?\d+(?:\.\d+)?)_lon_(?P<lon>[-+]?\d+(?:\.\d+)?)$"
)


@dataclass(frozen=True)
class Config:
    raw_root: Path
    out_root: Path
    transfer: str
    image_format: str
    source_name: str
    exclude_image_list: Optional[Path]
    overwrite: bool
    strict: bool
    max_images: Optional[int]
    min_box_area: int
    min_box_side: int


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize Dumortier finetuning subset into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/Dumortier/jelled_annotations_finetuning_DF"),
        help="Path to the Dumortier subset root containing annotations.csv and images/.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/dumortier"),
        help="Output directory, e.g. dataset/normalized/dumortier",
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
        default="preserve",
        help="If 'png', all normalized images are written as PNG; otherwise keep the source suffix.",
    )
    parser.add_argument(
        "--source-name",
        default="dumortier",
        help="Normalized source field written into annotations.jsonl.",
    )
    parser.add_argument(
        "--exclude-image-list",
        type=Path,
        default=None,
        help="Optional text file listing rejected image filenames to skip during normalization.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs if present.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if required files are missing or malformed.",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional image limit for debugging.")
    parser.add_argument(
        "--min-box-area",
        type=int,
        default=16,
        help="Drop instances whose final bbox area is smaller than this threshold.",
    )
    parser.add_argument(
        "--min-box-side",
        type=int,
        default=16,
        help="Drop instances whose final bbox width or height is smaller than this threshold.",
    )
    args = parser.parse_args()
    return Config(
        raw_root=args.raw_root,
        out_root=args.out_root,
        transfer=args.transfer,
        image_format=args.image_format,
        source_name=args.source_name,
        exclude_image_list=args.exclude_image_list,
        overwrite=args.overwrite,
        strict=args.strict,
        max_images=args.max_images,
        min_box_area=args.min_box_area,
        min_box_side=args.min_box_side,
    )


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


def parse_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def clip_bbox_xyxy(bbox: List[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def centroid_from_bbox_xyxy(bbox_xyxy: List[int]) -> List[float]:
    x1, y1, x2, y2 = bbox_xyxy
    return [round((x1 + x2) / 2.0, 3), round((y1 + y2) / 2.0, 3)]


def parse_tile_meta(stem: str) -> Dict[str, object]:
    match = FILENAME_RE.match(stem)
    if not match:
        return {}
    tile_x = int(match.group("tile_x"))
    tile_y = int(match.group("tile_y"))
    lat = float(match.group("lat"))
    lon = float(match.group("lon"))
    return {
        "tile_x": tile_x,
        "tile_y": tile_y,
        "lat": lat,
        "lon": lon,
        # Coarse grid group to reduce spatial leakage in later group-aware splits.
        "group_id": f"dumortier_block_{tile_x // 3}_{tile_y // 3}",
    }


def load_grouped_rows(csv_path: Path) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image_path", "xmin", "ymin", "xmax", "ymax"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} missing required columns: {sorted(missing)}")
        for row in reader:
            image_name = str(row["image_path"]).strip()
            if image_name:
                grouped[image_name].append(row)
    return grouped


def load_excluded_names(path: Optional[Path]) -> set[str]:
    if path is None or not path.exists():
        return set()
    excluded: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if not name:
                continue
            excluded.add(name)
    return excluded


def resolve_output_name(image_id: str, src_name: str, image_format: str) -> str:
    src_suffix = Path(src_name).suffix.lower() or ".png"
    if image_format == "png":
        return f"{image_id}.png"
    return f"{image_id}{src_suffix}"


def main() -> None:
    cfg = parse_args()
    ann_csv = cfg.raw_root / "annotations.csv"
    img_root = cfg.raw_root / "images"
    exclude_image_list = cfg.exclude_image_list or (cfg.raw_root / "excluded_images.txt")

    if not ann_csv.exists():
        raise FileNotFoundError(f"Missing annotations.csv: {ann_csv}")
    if not img_root.exists():
        raise FileNotFoundError(f"Missing images directory: {img_root}")

    if cfg.out_root.exists() and cfg.overwrite:
        shutil.rmtree(cfg.out_root)
    elif cfg.out_root.exists() and any(cfg.out_root.iterdir()):
        raise FileExistsError(f"{cfg.out_root} already exists. Pass --overwrite to replace.")

    ensure_dir(cfg.out_root)
    out_img_dir = cfg.out_root / "images"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"

    print("[1/4] Loading annotations...", file=sys.stderr)
    grouped_rows = load_grouped_rows(ann_csv)
    image_names = sorted(grouped_rows.keys())
    raw_num_images_total = len(image_names)
    excluded_names = load_excluded_names(exclude_image_list)
    if excluded_names:
        image_names = [name for name in image_names if name not in excluded_names]
    if cfg.max_images is not None:
        image_names = image_names[: cfg.max_images]

    annotations: List[dict] = []
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    images_written = 0
    missing_images = 0
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    unreadable_images = 0

    print("[2/4] Writing normalized images + manifests...", file=sys.stderr)
    for idx, image_name in enumerate(image_names, start=1):
        src_path = img_root / image_name
        if not src_path.exists():
            missing_images += 1
            if cfg.strict:
                raise FileNotFoundError(f"Missing image for annotation row: {src_path}")
            continue

        stem = Path(image_name).stem
        image_id = f"dumortier_{stem}"
        tile_meta = parse_tile_meta(stem)
        out_name = resolve_output_name(image_id, image_name, cfg.image_format)
        dst_path = out_img_dir / out_name

        try:
            with Image.open(src_path) as img:
                width, height = img.size
                if cfg.image_format == "png":
                    ensure_dir(dst_path.parent)
                    img.convert("RGB").save(dst_path)
                else:
                    materialize_file(src_path, dst_path, cfg.transfer, overwrite=True)
        except Exception:
            unreadable_images += 1
            if cfg.strict:
                raise
            continue

        instances: List[dict] = []
        queryable_families: Counter[str] = Counter()
        rows = grouped_rows[image_name]

        for local_idx, row in enumerate(rows, start=1):
            bbox_xyxy = clip_bbox_xyxy(
                [
                    parse_int(row.get("xmin")),
                    parse_int(row.get("ymin")),
                    parse_int(row.get("xmax")),
                    parse_int(row.get("ymax")),
                ],
                width,
                height,
            )
            if bbox_xyxy is None:
                dropped_invalid_boxes += 1
                continue

            bbox_w = bbox_xyxy[2] - bbox_xyxy[0]
            bbox_h = bbox_xyxy[3] - bbox_xyxy[1]
            bbox_area = bbox_w * bbox_h
            if bbox_w < cfg.min_box_side or bbox_h < cfg.min_box_side or bbox_area < cfg.min_box_area:
                dropped_small_boxes += 1
                continue

            instance = {
                "object_id": f"{image_id}_obj_{local_idx:04d}",
                "class_family_global": "tree",
                "class_coarse": "tree",
                "class_fine": "tree",
                "bbox_xyxy": bbox_xyxy,
                "ignore_for_query_generation": False,
                "stem_xy": centroid_from_bbox_xyxy(bbox_xyxy),
                "raw_label_id": str(row.get("label", "Tree")).strip() or "Tree",
                "raw_label": str(row.get("label", "Tree")).strip() or "Tree",
            }
            instances.append(instance)
            coarse_counter["tree"] += 1
            fine_counter["tree"] += 1
            queryable_families["tree"] += 1

        num_instances = len(instances)
        num_queryable = num_instances

        annotation_record = {
            "image_id": image_id,
            "source": str(cfg.source_name),
            "sensor_type": "aerial",
            "scene_family": "forest_tree_cover",
            "task_candidates": ["T1"],
            "annotation_type": "bbox",
            "rgb_relpath": f"images/{out_name}",
            "width": width,
            "height": height,
            "group_id": str(tile_meta.get("group_id", image_id)),
            "split_source": "finetuning_df",
            "meta": {
                "raw_file_name": image_name,
                "raw_subset": cfg.raw_root.name,
                "tile_x": tile_meta.get("tile_x"),
                "tile_y": tile_meta.get("tile_y"),
                "lat": tile_meta.get("lat"),
                "lon": tile_meta.get("lon"),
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
        images_written += 1

        if idx % 250 == 0:
            print(f"  processed {idx}/{len(image_names)} images", file=sys.stderr)

    annotations.sort(key=lambda x: x["image_id"])

    print("[3/4] Writing normalized manifests...", file=sys.stderr)
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "Dumortier",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "source_name": str(cfg.source_name),
        "subset_used": cfg.raw_root.name,
        "label_mapping": "All valid boxes are mapped to one single 'tree' label for T1.",
        "geometry_policy": "CSV bbox [xmin, ymin, xmax, ymax] clipped to image bounds; tiny boxes are dropped.",
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_empty_images": sum(1 for x in annotations if x["meta"]["num_instances"] == 0),
        "num_missing_images_skipped": missing_images,
        "num_unreadable_images_skipped": unreadable_images,
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_small_boxes_dropped": dropped_small_boxes,
        "box_filter": {
            "min_box_area": cfg.min_box_area,
            "min_box_side": cfg.min_box_side,
        },
        "exclude_image_list": str(exclude_image_list) if exclude_image_list.exists() else None,
        "num_excluded_images": len(excluded_names),
        "raw_num_images": raw_num_images_total,
        "candidate_num_images_after_exclusion": len(image_names),
        "normalized_num_images": images_written,
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
    }
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {sum(len(x['instances']) for x in annotations)} objects", file=sys.stderr)
    print(f"  output:         {cfg.out_root}", file=sys.stderr)
    if missing_images:
        print(f"  [WARN] missing images skipped: {missing_images}", file=sys.stderr)
    if unreadable_images:
        print(f"  [WARN] unreadable images skipped: {unreadable_images}", file=sys.stderr)
    if dropped_invalid_boxes:
        print(f"  [WARN] invalid boxes dropped: {dropped_invalid_boxes}", file=sys.stderr)
    if dropped_small_boxes:
        print(
            f"  [INFO] dropped {dropped_small_boxes} small boxes "
            f"(min_box_area={cfg.min_box_area}, min_box_side={cfg.min_box_side})",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
