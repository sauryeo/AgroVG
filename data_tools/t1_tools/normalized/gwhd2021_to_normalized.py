#!/usr/bin/env python3
"""
Minimal GWHD 2021 -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple.
It does NOT export auxiliary CSV copies or domain metadata files in the release
format. Instead, it parses the official split CSVs and stores the necessary
per-image information directly in annotations.jsonl.

Expected raw inputs
-------------------
<raw_root>/
  images/
    *.png
  competition_train.csv
  competition_val.csv
  competition_test.csv
  Metadata.csv   # optional, used only for light domain sanity checks

Official GWHD 2021 label layout
-------------------------------
According to the official GWHD 2021 release description:
  - all images live in the `images/` folder and have `.png` extension
  - each split CSV contains three core columns:
      `image_name`, `BoxesString`, `domain`
  - `BoxesString` stores all boxes for an image in the format
      [x_min,y_min,x_max,y_max];[x_min,y_min,x_max,y_max]
    and equals `no_box` when no object is present

This converter follows that official layout, while also accepting a few
common column-name variants for robustness.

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
GWHD 2021 is a single-class dataset. Each valid instance is mapped to:
  - class_family_global = wheat_head
  - class_coarse        = wheat_head
  - class_fine          = wheat_head

Usage
-----
python gwhd2021_t1_normalized_minimal.py \
  --raw-root /path/to/gwhd_2021 \
  --out-root /path/to/normalized/gwhd2021_t1 \
  --transfer symlink \
  --image-format png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SPLIT_FILES = ["competition_train.csv", "competition_val.csv", "competition_test.csv"]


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
    split_files: List[str]


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize GWHD 2021 into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/gwhd_2021"),
        help="Path to GWHD 2021 root containing images/ and competition_*.csv",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/gwhd2021"),
        help="Output directory, e.g. normalized/gwhd2021_t1",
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
        help="Fail immediately if required files are missing or malformed.",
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
    parser.add_argument(
        "--split-files",
        nargs="+",
        default=DEFAULT_SPLIT_FILES,
        help="Split CSV files relative to raw_root. Defaults to competition_train/val/test.csv",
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
        split_files=list(args.split_files),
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


def normalized_header(name: str) -> str:
    name = name.strip().lower()
    name = name.replace(" ", "_").replace("-", "_")
    name = re.sub(r"[^a-z0-9_]+", "", name)
    return name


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


def centroid_from_bbox_xyxy(bbox: List[int]) -> List[float]:
    x1, y1, x2, y2 = bbox
    return [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]


def split_name_from_csv_filename(filename: str) -> str:
    stem = Path(filename).stem.lower()
    stem = stem.replace("competition_", "")
    return stem


# -----------------------------------------------------------------------------
# Discovery + parsing
# -----------------------------------------------------------------------------

def validate_layout(raw_root: Path, split_files: Sequence[str], strict: bool) -> Tuple[Path, List[Path], Optional[Path]]:
    img_dir = raw_root / "images"
    if strict and not img_dir.exists():
        raise FileNotFoundError(f"Missing images dir: {img_dir}")

    csv_paths: List[Path] = []
    for rel in split_files:
        p = raw_root / rel
        if p.exists():
            csv_paths.append(p)
        elif strict:
            raise FileNotFoundError(f"Missing split CSV: {p}")

    metadata_path = raw_root / "Metadata.csv"
    if not metadata_path.exists():
        metadata_path = None

    return img_dir, csv_paths, metadata_path


def build_image_index(image_dir: Path, strict: bool) -> Dict[str, Path]:
    if not image_dir.exists():
        if strict:
            raise FileNotFoundError(f"Missing image dir: {image_dir}")
        return {}

    index: Dict[str, List[Path]] = {}
    for path in image_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in VALID_IMAGE_SUFFIXES:
            continue
        index.setdefault(path.stem, []).append(path)

    chosen: Dict[str, Path] = {}
    for stem, paths in index.items():
        uniq = sorted(set(str(p) for p in paths))
        if strict and len(uniq) > 1:
            raise RuntimeError(f"Duplicate image candidates for stem '{stem}': {uniq}")
        chosen[stem] = Path(uniq[0])
    return chosen


def find_column(field_map: Dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    for cand in candidates:
        if cand in field_map:
            return field_map[cand]
    return None


def strip_image_suffix(name: str) -> str:
    name = name.strip()
    suffix = Path(name).suffix.lower()
    if suffix in VALID_IMAGE_SUFFIXES:
        return Path(name).stem
    return name


def parse_boxes_string(boxes_string: str) -> List[List[int]]:
    s = (boxes_string or "").strip()
    if not s or s.lower() in {"no_box", "nan", "none"}:
        return []

    boxes: List[List[int]] = []

    # Official format: [x_min,y_min,x_max,y_max];[...]
    for m in re.finditer(r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]", s):
        x1, y1, x2, y2 = [int(round(float(g))) for g in m.groups()]
        boxes.append([x1, y1, x2, y2])

    if boxes:
        return boxes

    # Fallback: if brackets are missing but numbers are present in groups of four.
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?", s)
    if len(nums) >= 4 and len(nums) % 4 == 0:
        for i in range(0, len(nums), 4):
            x1, y1, x2, y2 = [int(round(float(v))) for v in nums[i:i + 4]]
            boxes.append([x1, y1, x2, y2])
    return boxes


def read_split_csv(csv_path: Path, strict: bool) -> List[dict]:
    rows: List[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            if strict:
                raise RuntimeError(f"CSV has no header: {csv_path}")
            return rows

        field_map = {normalized_header(fn): fn for fn in reader.fieldnames if fn is not None}
        image_col = find_column(field_map, ["image_name", "imagename", "image_id", "image", "filename", "file_name"])
        boxes_col = find_column(field_map, ["boxesstring", "boxstring", "predstring", "boxes", "bboxstring"])
        domain_col = find_column(field_map, ["domain", "source", "domain_name", "dataset"])

        if image_col is None or boxes_col is None:
            if strict:
                raise RuntimeError(
                    f"Could not find required columns in {csv_path}. Found headers: {reader.fieldnames}"
                )
            return rows

        split_source = split_name_from_csv_filename(csv_path.name)
        for row in reader:
            if not row:
                continue
            image_name = row.get(image_col)
            boxes_string = row.get(boxes_col)
            domain = row.get(domain_col) if domain_col is not None else None
            if image_name is None:
                continue
            image_stem = strip_image_suffix(str(image_name))
            rows.append(
                {
                    "image_stem": image_stem,
                    "boxes_string": "" if boxes_string is None else str(boxes_string),
                    "domain": "unknown" if domain is None or str(domain).strip() == "" else str(domain).strip(),
                    "split_source": split_source,
                    "raw_csv": str(csv_path),
                }
            )
    return rows


def load_domain_metadata(metadata_path: Optional[Path]) -> Tuple[Dict[str, dict], List[str]]:
    if metadata_path is None or not metadata_path.exists():
        return {}, []

    domain_to_row: Dict[str, dict] = {}
    columns: List[str] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return {}, []
        columns = [normalized_header(c) for c in reader.fieldnames if c is not None]
        field_map = {normalized_header(fn): fn for fn in reader.fieldnames if fn is not None}
        domain_col = find_column(field_map, ["domain", "domain_name", "source", "dataset"])
        if domain_col is None:
            return {}, columns
        for row in reader:
            if not row:
                continue
            raw_domain = row.get(domain_col)
            if raw_domain is None or str(raw_domain).strip() == "":
                continue
            domain = str(raw_domain).strip()
            normalized_row = {
                normalized_header(k): (None if v is None else str(v).strip())
                for k, v in row.items() if k is not None
            }
            domain_to_row[domain] = normalized_row
    return domain_to_row, columns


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

    image_dir, csv_paths, metadata_path = validate_layout(cfg.raw_root, cfg.split_files, cfg.strict)

    print("[1/4] Indexing GWHD2021 images and split CSVs...", file=sys.stderr)
    image_index = build_image_index(image_dir, strict=cfg.strict)
    domain_metadata, metadata_columns = load_domain_metadata(metadata_path)

    split_rows: List[dict] = []
    for csv_path in csv_paths:
        split_rows.extend(read_split_csv(csv_path, strict=cfg.strict))

    # Keep the first occurrence if a stem appears in multiple split files.
    rows_by_stem: Dict[str, dict] = {}
    duplicate_split_stems = 0
    for row in split_rows:
        stem = row["image_stem"]
        if stem in rows_by_stem:
            duplicate_split_stems += 1
            continue
        rows_by_stem[stem] = row

    stems = sorted(rows_by_stem.keys())
    if cfg.max_images is not None:
        stems = stems[: cfg.max_images]
    print(f"  found {len(stems)} split entries with annotations", file=sys.stderr)

    annotations: List[dict] = []
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    domain_counter: Counter[str] = Counter()
    missing_images = 0
    empty_images = 0

    print("[2/4] Normalizing images and box strings...", file=sys.stderr)
    for idx, stem in enumerate(stems, start=1):
        row = rows_by_stem[stem]
        image_path = image_index.get(stem)
        if image_path is None:
            if cfg.strict:
                raise FileNotFoundError(f"Missing image for stem '{stem}' in images/")
            missing_images += 1
            continue

        split_source = row["split_source"]
        domain = row["domain"]
        image_id = f"gwhd21_{stem}"
        group_id = f"gwhd21_{domain}"

        out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{image_path.suffix.lower()}"
        out_image_path = images_dir / out_image_name
        if cfg.image_format == "png":
            materialize_or_convert_image(image_path, out_image_path, cfg.transfer, cfg.overwrite)
        else:
            materialize_file(image_path, out_image_path, cfg.transfer, cfg.overwrite)

        with Image.open(out_image_path) as img:
            width, height = img.size

        raw_boxes = parse_boxes_string(row["boxes_string"])
        instances: List[dict] = []
        for local_idx, bbox in enumerate(raw_boxes, start=1):
            bbox_xyxy = clip_bbox_xyxy(bbox, width, height)
            if bbox_xyxy is None:
                dropped_invalid_boxes += 1
                continue
            bw = bbox_xyxy[2] - bbox_xyxy[0]
            bh = bbox_xyxy[3] - bbox_xyxy[1]
            area = bw * bh
            if bw < cfg.min_box_side or bh < cfg.min_box_side or area < cfg.min_box_area:
                dropped_small_boxes += 1
                continue

            instances.append(
                {
                    "object_id": f"{image_id}_obj_{local_idx:04d}",
                    "class_family_global": "wheat_head",
                    "class_coarse": "wheat_head",
                    "class_fine": "wheat_head",
                    "bbox_xyxy": bbox_xyxy,
                    "ignore_for_query_generation": False,
                    "stem_xy": centroid_from_bbox_xyxy(bbox_xyxy),
                    "raw_label_id": 1,
                }
            )
            coarse_counter["wheat_head"] += 1
            fine_counter["wheat_head"] += 1

        num_instances = len(instances)
        if num_instances == 0:
            empty_images += 1
        num_queryable = num_instances
        split_counter[split_source] += 1
        domain_counter[domain] += 1

        meta = {
            "raw_stem": stem,
            "domain": domain,
            "num_instances": num_instances,
            "num_queryable_instances": num_queryable,
            "queryable_families": ["wheat_head"] if num_queryable > 0 else [],
            "query_capabilities": {
                "can_single": num_queryable >= 1,
                "can_multi": num_queryable >= 2,
                "can_empty": True,
            },
        }
        if domain in domain_metadata:
            # Keep only a light reference instead of duplicating the entire raw metadata file.
            meta["domain_meta_available"] = True
        else:
            meta["domain_meta_available"] = False

        annotation_record = {
            "image_id": image_id,
            "source": "gwhd2021",
            "sensor_type": "ground_close",
            "scene_family": "wheat_head",
            "task_candidates": ["T1"],
            "annotation_type": "bbox",
            "rgb_relpath": f"images/{out_image_name}",
            "width": width,
            "height": height,
            "group_id": group_id,
            "split_source": split_source,
            "meta": meta,
            "instances": instances,
        }
        annotations.append(annotation_record)

        if idx % 500 == 0:
            print(f"  processed {idx}/{len(stems)} images", file=sys.stderr)

    print("[3/4] Writing manifests...", file=sys.stderr)
    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "GWHD 2021",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "Single-class dataset mapped to wheat_head",
        "geometry_policy": "Boxes parsed from official BoxesString entries in competition split CSVs",
        "input_layout": {
            "images_dir": "images/",
            "split_csvs": [p.name for p in csv_paths],
            "metadata_csv": None if metadata_path is None else metadata_path.name,
        },
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_empty_images": empty_images,
        "num_missing_images_skipped": missing_images,
        "num_duplicate_split_stems_ignored": duplicate_split_stems,
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_small_boxes_dropped": dropped_small_boxes,
        "split_hist": dict(sorted(split_counter.items())),
        "domain_hist": dict(sorted(domain_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
        "metadata_columns": metadata_columns,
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
