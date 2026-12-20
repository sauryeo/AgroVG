#!/usr/bin/env python3
"""
Minimal ACFR Orchard Fruit Dataset -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple.
It does NOT export instance masks or polygon files in the release format because
this converter is for:
  T1 = Generalized Instance Grounding (bbox)

Expected raw inputs
-------------------
<raw_root>/
  apples/
    annotations/
    images/
    labelmap.json
    segmentations/      # ignored in this T1 converter
    sets/
      all.txt
      train.txt
      train_val.txt
      val.txt
      test.txt
  almonds/
    annotations/
    images/
    labelmap.json
    sets/
      ...
  mangoes/            # optional in raw data, but intentionally excluded here
    ...
  readme.txt

Annotation assumptions
----------------------
According to the official ACFR / PychetLabeller annotation format:

- apples: circles
    item, centre-x, centre-y, radius, label id
- almonds / mangoes: rectangles
    item, topleft-x, topleft-y, width, height, label id

This converter supports both headered and headerless CSV files and is tolerant
to minor column-name variations.

Output
------
<out_root>/
  images/
  annotations.jsonl
  stats.json

Each line in annotations.jsonl is one image record with all bbox instances.

Label policy
------------
All valid ACFR instances are mapped to:
  - class_family_global = fruit
  - class_coarse        = fruit
  - class_fine          = apple / almond

Subset policy
-------------
This converter intentionally excludes the ACFR `mangoes/` subset because its
image / annotation quality is not suitable for the current benchmark release.

Usage
-----
python acfr_t1_normalized_minimal.py \
  --raw-root /path/to/acfr-fruit-dataset \
  --out-root /path/to/normalized/acfr_t1 \
  --transfer symlink \
  --image-format png
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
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
VALID_ANN_SUFFIXES = {".csv"}

FRUIT_CONFIG = {
    "apples": {"fine_name": "apple", "ann_mode": "circle"},
    "almonds": {"fine_name": "almond", "ann_mode": "rectangle"},
}

EXCLUDED_SUBSETS = {"mangoes"}

SET_FILES = ["train.txt", "val.txt", "test.txt", "train_val.txt", "all.txt"]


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
    parser = argparse.ArgumentParser(description="Normalize ACFR into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/acfr-fruit-dataset"),
        help="Path to ACFR dataset root containing apples/, almonds/, and optionally mangoes/ (excluded).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/acfr-fruit"),
        help="Output directory, e.g. normalized/acfr_t1",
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
        help="Fail immediately if required image / annotation files are missing or duplicated.",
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


def normalized_header(name: str) -> str:
    name = name.strip().lower()
    name = name.replace(" ", "_").replace("-", "_")
    name = name.replace("/", "_")
    name = re.sub(r"[^a-z0-9_]+", "", name)
    return name


def clip_bbox_xyxy(bbox: List[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(0, min(int(round(x2)), width))
    y2 = max(0, min(int(round(y2)), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def bbox_center_xy(bbox: List[int]) -> List[float]:
    x1, y1, x2, y2 = bbox
    return [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]


def canonical_image_id(fruit_dir: str, split_source: str, stem: str) -> str:
    return f"acfr_{fruit_dir}_{split_source}_{stem}"


def infer_group_id(fruit_dir: str, split_source: str, stem: str) -> str:
    """
    Conservative grouping heuristic:
      - keep fruit subset identity
      - use the prefix before first '_' or '-' as weak orchard/local sequence cue
    """
    token = re.split(r"[_-]", stem)[0].strip()
    if token:
        return f"acfr_{fruit_dir}_{split_source}_{token}"
    return f"acfr_{fruit_dir}_{split_source}"


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def parse_set_file(path: Path) -> List[str]:
    stems: List[str] = []
    if not path.exists():
        return stems
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stems.append(Path(line).stem)
    return stems


def build_split_map(sets_dir: Path) -> Dict[str, str]:
    """
    Priority:
      train / val / test > train_val > all
    """
    split_map: Dict[str, str] = {}
    for name in ["all.txt", "train_val.txt", "train.txt", "val.txt", "test.txt"]:
        stems = parse_set_file(sets_dir / name)
        tag = Path(name).stem
        for stem in stems:
            split_map.setdefault(stem, tag)

    for name in ["train.txt", "val.txt", "test.txt"]:
        stems = parse_set_file(sets_dir / name)
        tag = Path(name).stem
        for stem in stems:
            split_map[stem] = tag
    return split_map


def build_image_index(images_dir: Path, strict: bool) -> Dict[str, Path]:
    if not images_dir.exists():
        if strict:
            raise FileNotFoundError(f"Missing images dir: {images_dir}")
        return {}
    index: Dict[str, Path] = {}
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VALID_IMAGE_SUFFIXES:
            continue
        stem = path.stem
        if stem in index and strict:
            raise RuntimeError(f"Duplicate image stem in {images_dir}: {stem}")
        index[stem] = path
    return index


def build_annotation_index(annotations_dir: Path, strict: bool) -> Dict[str, Path]:
    if not annotations_dir.exists():
        if strict:
            raise FileNotFoundError(f"Missing annotations dir: {annotations_dir}")
        return {}
    index: Dict[str, Path] = {}
    for path in sorted(annotations_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VALID_ANN_SUFFIXES:
            continue
        stem = path.stem
        if stem in index and strict:
            raise RuntimeError(f"Duplicate annotation stem in {annotations_dir}: {stem}")
        index[stem] = path
    return index


def load_labelmap(labelmap_path: Path) -> Dict[int, str]:
    """
    Robustly parse possible labelmap.json structures.

    Supports:
      - {"1": "apple"}
      - {"apple": 1}
      - [{"id": 1, "name": "apple"}]
      - {"labels": [{"id": 1, "name": "apple"}]}
    """
    if not labelmap_path.exists():
        return {}
    data = json.loads(labelmap_path.read_text(encoding="utf-8-sig"))
    id_to_name: Dict[int, str] = {}

    if isinstance(data, dict):
        if "labels" in data and isinstance(data["labels"], list):
            for item in data["labels"]:
                if isinstance(item, dict) and "id" in item:
                    name = item.get("name") or item.get("label") or item.get("class") or f"id_{item['id']}"
                    id_to_name[int(item["id"])] = str(name)
            return id_to_name

        numeric_keys = True
        for k, v in data.items():
            try:
                kid = int(k)
            except Exception:
                numeric_keys = False
                break
            id_to_name[kid] = str(v)
        if numeric_keys and id_to_name:
            return id_to_name

        numeric_values = True
        tmp: Dict[int, str] = {}
        for k, v in data.items():
            try:
                vid = int(v)
            except Exception:
                numeric_values = False
                break
            tmp[vid] = str(k)
        if numeric_values and tmp:
            return tmp

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "id" in item:
                name = item.get("name") or item.get("label") or item.get("class") or f"id_{item['id']}"
                id_to_name[int(item["id"])] = str(name)

    return id_to_name


def discover_pairs_for_subset(
    raw_root: Path,
    subset_dir: str,
    strict: bool,
) -> List[Tuple[str, str, Path, Path, Dict[int, str], str]]:
    subset_root = raw_root / subset_dir
    if not subset_root.exists():
        if strict:
            raise FileNotFoundError(f"Missing subset dir: {subset_root}")
        return []

    images_dir = subset_root / "images"
    annotations_dir = subset_root / "annotations"
    sets_dir = subset_root / "sets"
    labelmap_path = subset_root / "labelmap.json"

    image_index = build_image_index(images_dir, strict=strict)
    ann_index = build_annotation_index(annotations_dir, strict=strict)
    split_map = build_split_map(sets_dir)
    labelmap = load_labelmap(labelmap_path)

    stems = sorted(set(image_index.keys()) & set(ann_index.keys()))
    if strict:
        missing_images = sorted(set(ann_index.keys()) - set(image_index.keys()))
        missing_anns = sorted(set(image_index.keys()) - set(ann_index.keys()))
        if missing_images:
            raise RuntimeError(f"{subset_dir}: annotation-without-image stems found: {missing_images[:10]}")
        if missing_anns:
            raise RuntimeError(f"{subset_dir}: image-without-annotation stems found: {missing_anns[:10]}")

    pairs: List[Tuple[str, str, Path, Path, Dict[int, str], str]] = []
    for stem in stems:
        split_source = split_map.get(stem, "unspecified")
        pairs.append((subset_dir, stem, image_index[stem], ann_index[stem], labelmap, split_source))
    return pairs


# -----------------------------------------------------------------------------
# Annotation parsing
# -----------------------------------------------------------------------------

def parse_csv_with_header(text: str) -> Optional[Tuple[str, List[dict]]]:
    """
    Return (mode, rows) where mode in {"circle", "rectangle"} if header could be parsed.
    """
    try:
        dialect = csv.Sniffer().sniff(text[:1024], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    stream = io.StringIO(text)
    reader = csv.DictReader(stream, dialect=dialect)
    if not reader.fieldnames or not any(fn is not None for fn in reader.fieldnames):
        return None

    field_map = {normalized_header(fn): fn for fn in reader.fieldnames if fn is not None}
    keys = set(field_map.keys())

    circle_keys = [{"centrex", "centrey", "radius"}, {"centerx", "centery", "radius"}, {"centre_x", "centre_y", "radius"}, {"center_x", "center_y", "radius"}]
    rect_keys = [{"topleftx", "toplefty", "width", "height"}, {"top_left_x", "top_left_y", "width", "height"}, {"x", "y", "width", "height"}]

    def get_num(row: dict, candidates: Sequence[str], default: Optional[float] = None) -> Optional[float]:
        for cand in candidates:
            if cand in field_map:
                raw = row.get(field_map[cand])
                if raw is None or str(raw).strip() == "":
                    continue
                return float(str(raw).strip())
        return default

    rows: List[dict] = []
    if any(req.issubset(keys) for req in circle_keys):
        for row in reader:
            if row is None or all((v is None or str(v).strip() == "") for v in row.values()):
                continue
            cx = get_num(row, ["centrex", "centerx", "centre_x", "center_x"])
            cy = get_num(row, ["centrey", "centery", "centre_y", "center_y"])
            r = get_num(row, ["radius", "r"])
            label_id = get_num(row, ["labelid", "label_id", "label", "class", "classid"], default=1)
            item_id = get_num(row, ["item", "id", "objectid"], default=None)
            if None in (cx, cy, r):
                continue
            rows.append(
                {
                    "mode": "circle",
                    "item": int(item_id) if item_id is not None else None,
                    "cx": float(cx),
                    "cy": float(cy),
                    "r": float(r),
                    "label_id": int(round(label_id)),
                }
            )
        return ("circle", rows)

    if any(req.issubset(keys) for req in rect_keys):
        for row in reader:
            if row is None or all((v is None or str(v).strip() == "") for v in row.values()):
                continue
            x = get_num(row, ["topleftx", "top_left_x", "x", "left"])
            y = get_num(row, ["toplefty", "top_left_y", "y", "top"])
            w = get_num(row, ["width", "w"])
            h = get_num(row, ["height", "h"])
            label_id = get_num(row, ["labelid", "label_id", "label", "class", "classid"], default=1)
            item_id = get_num(row, ["item", "id", "objectid"], default=None)
            if None in (x, y, w, h):
                continue
            rows.append(
                {
                    "mode": "rectangle",
                    "item": int(item_id) if item_id is not None else None,
                    "x": float(x),
                    "y": float(y),
                    "w": float(w),
                    "h": float(h),
                    "label_id": int(round(label_id)),
                }
            )
        return ("rectangle", rows)

    return None


def parse_csv_without_header(text: str, ann_mode_hint: str) -> Tuple[str, List[dict]]:
    """
    Parse headerless PychetLabeller CSV.

    circle rows:    item, centre-x, centre-y, radius, label id
    rectangle rows: item, topleft-x, topleft-y, width, height, label id
    """
    try:
        dialect = csv.Sniffer().sniff(text[:1024], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    stream = io.StringIO(text)
    reader = csv.reader(stream, dialect=dialect)
    rows: List[dict] = []

    for row in reader:
        if not row or all(str(v).strip() == "" for v in row):
            continue
        try:
            if ann_mode_hint == "circle":
                if len(row) < 5:
                    continue
                item = int(float(row[0])) if str(row[0]).strip() != "" else None
                cx = float(row[1])
                cy = float(row[2])
                r = float(row[3])
                label_id = int(round(float(row[4])))
                rows.append(
                    {
                        "mode": "circle",
                        "item": item,
                        "cx": cx,
                        "cy": cy,
                        "r": r,
                        "label_id": label_id,
                    }
                )
            else:
                if len(row) < 6:
                    continue
                item = int(float(row[0])) if str(row[0]).strip() != "" else None
                x = float(row[1])
                y = float(row[2])
                w = float(row[3])
                h = float(row[4])
                label_id = int(round(float(row[5])))
                rows.append(
                    {
                        "mode": "rectangle",
                        "item": item,
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "label_id": label_id,
                    }
                )
        except Exception:
            continue

    return ann_mode_hint, rows


def parse_acfr_annotation(path: Path, ann_mode_hint: str) -> Tuple[str, List[dict]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return ann_mode_hint, []

    parsed = parse_csv_with_header(text)
    if parsed is not None:
        return parsed

    return parse_csv_without_header(text, ann_mode_hint)


def bbox_from_circle(cx: float, cy: float, r: float) -> List[int]:
    return [
        int(math.floor(cx - r)),
        int(math.floor(cy - r)),
        int(math.ceil(cx + r)),
        int(math.ceil(cy + r)),
    ]


def bbox_from_rectangle(x: float, y: float, w: float, h: float) -> List[int]:
    return [
        int(math.floor(x)),
        int(math.floor(y)),
        int(math.ceil(x + w)),
        int(math.ceil(y + h)),
    ]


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

    print("[1/4] Discovering ACFR subsets...", file=sys.stderr)
    pairs: List[Tuple[str, str, Path, Path, Dict[int, str], str]] = []
    for subset_dir in sorted(FRUIT_CONFIG.keys()):
        pairs.extend(discover_pairs_for_subset(cfg.raw_root, subset_dir, strict=cfg.strict))
    pairs.sort(key=lambda x: (x[0], x[5], x[1]))
    if cfg.max_images is not None:
        pairs = pairs[: cfg.max_images]
    print(f"  found {len(pairs)} image/annotation pairs", file=sys.stderr)

    annotations: List[dict] = []
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    parse_failures = 0

    subset_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()

    print("[2/4] Normalizing annotations -> bbox instances...", file=sys.stderr)
    for idx, (subset_dir, stem, image_path, ann_path, labelmap, split_source) in enumerate(pairs, start=1):
        subset_cfg = FRUIT_CONFIG[subset_dir]
        fine_name_default = subset_cfg["fine_name"]
        ann_mode_hint = subset_cfg["ann_mode"]

        image_id = canonical_image_id(subset_dir, split_source, stem)
        group_id = infer_group_id(subset_dir, split_source, stem)

        out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{image_path.suffix.lower()}"
        out_image_path = images_dir / out_image_name
        if cfg.image_format == "png":
            materialize_or_convert_image(image_path, out_image_path, cfg.transfer, cfg.overwrite)
        else:
            materialize_file(image_path, out_image_path, cfg.transfer, cfg.overwrite)

        with Image.open(out_image_path) as img:
            width, height = img.size

        try:
            parsed_mode, rows = parse_acfr_annotation(ann_path, ann_mode_hint)
        except Exception as e:
            parse_failures += 1
            if cfg.strict:
                raise
            print(f"  [WARN] failed to parse {ann_path}: {e}", file=sys.stderr)
            rows = []
            parsed_mode = ann_mode_hint

        instances: List[dict] = []
        for local_idx, row in enumerate(rows, start=1):
            raw_label_id = int(row.get("label_id", 1))
            label_name = labelmap.get(raw_label_id, fine_name_default)
            label_name_norm = str(label_name).strip().lower()

            if parsed_mode == "circle":
                bbox_xyxy = bbox_from_circle(row["cx"], row["cy"], row["r"])
                stem_xy = [float(row["cx"]), float(row["cy"])]
            else:
                bbox_xyxy = bbox_from_rectangle(row["x"], row["y"], row["w"], row["h"])
                bbox_xyxy = [int(v) for v in bbox_xyxy]
                stem_xy = bbox_center_xy(bbox_xyxy)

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

            # T1 evaluation-level mapping:
            #   family = fruit
            #   coarse = fruit
            #   fine   = apple/almond
            fine_name = fine_name_default if fine_name_default else (label_name_norm or "fruit")

            instance = {
                "object_id": f"{image_id}_obj_{local_idx:04d}",
                "class_family_global": "fruit",
                "class_coarse": "fruit",
                "class_fine": fine_name,
                "bbox_xyxy": bbox_xyxy,
                "ignore_for_query_generation": False,
                "stem_xy": stem_xy,
                "raw_label_id": raw_label_id,
            }
            instances.append(instance)
            coarse_counter["fruit"] += 1
            fine_counter[fine_name] += 1

        num_instances = len(instances)
        num_queryable = num_instances
        subset_counter[subset_dir] += 1
        split_counter[split_source] += 1

        annotation_record = {
            "image_id": image_id,
            "source": "acfr",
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
                "fruit_subset": subset_dir,
                "annotation_mode": parsed_mode,
                "num_instances": num_instances,
                "num_queryable_instances": num_queryable,
                "queryable_families": ["fruit"] if num_queryable > 0 else [],
                "query_capabilities": {
                    "can_single": num_queryable >= 1,
                    "can_multi": num_queryable >= 2,
                    "can_empty": True,
                },
                "labelmap_size": len(labelmap),
                "has_native_segmentations": subset_dir == "apples" and (cfg.raw_root / "apples" / "segmentations").exists(),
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
        "dataset_name": "ACFR Orchard Fruit Dataset",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "All valid instances mapped to class_family_global=fruit, class_coarse=fruit, class_fine in {apple,almond}",
        "annotation_policy": {
            "apples": "native circle annotations converted to tight boxes",
            "almonds": "native rectangle annotations converted to xyxy boxes",
        },
        "excluded_subsets": sorted(EXCLUDED_SUBSETS),
        "segmentation_policy": "Apple segmentations are available in the raw dataset but intentionally ignored in this T1 converter.",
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
        "num_parse_failures": parse_failures,
        "subset_hist": dict(sorted(subset_counter.items())),
        "split_hist": dict(sorted(split_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
    }
    ensure_dir(stats_path.parent)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  instances:      {sum(len(x['instances']) for x in annotations)}", file=sys.stderr)
    print(f"  output:         {cfg.out_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
