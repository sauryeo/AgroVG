#!/usr/bin/env python3
"""
Minimal CropAndWeed pseudo-instance -> T2 normalized converter.

Goal
----
Produce only the information needed for the T2 benchmark:
  - normalized RGB images
  - one normalized uint16 local-instance map per image
  - one clean annotation manifest with per-instance metadata
  - one dataset-level stats file

This script assumes pseudo instance masks have already been generated from the
raw CropAndWeed semantic masks + bbox + stem annotations.

Expected inputs
---------------
Raw dataset:
  <dataset_root>/
    cropandweed_images1of4/
    cropandweed_images2of4/
    cropandweed_images3of4/
    cropandweed_images4of4/

Pseudo instance source:
  <instance_root>/
    instance_maps/
    annotations.jsonl
    stats.json

Output
------
<out_root>/
  images/
  instance_maps/
  annotations.jsonl
  stats.json

Task alignment
--------------
This converter is designed for:
  T2 = Generalized Instance Grounding (mask)

Label policy
------------
CropAndWeed is mapped to two evaluation-level coarse classes:
  - crop
  - weed

The original fine-grained names are preserved in `class_fine`.
Any raw ids not covered by the official CropOrWeed2 mapping are kept as
`class_coarse='ignore'` and `ignore_for_query_generation=True`.

Usage
-----
python cropandweed_to_normalized.py \
  --dataset-root data/raw/CropAndWeed \
  --instance-root data/work/t2_instance_masks \
  --out-root data/normalized/t2/cropandweed \
  --transfer hardlink \
  --image-format preserve
"""

from __future__ import annotations

import argparse
import csv
import io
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

# -----------------------------------------------------------------------------
# Official CropAndWeed -> CropOrWeed2 mapping from the public repository.
# -----------------------------------------------------------------------------
CROP_FINE_GROUPS: Dict[str, List[int]] = {
    "Maize": [1, 2, 3, 4, 5, 6],
    "Sugar beet": [7, 8, 9, 10, 11, 12],
    "Soy": [94],
    "Sunflower": [24],
    "Potato": [18],
    "Pea": [13],
    "Bean": [26, 27],
    "Pumpkin": [15],
}

WEED_FINE_GROUPS: Dict[str, List[int]] = {
    "Grasses": [31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86],
    "Amaranth": [32],
    "Goosefoot": [29, 33, 37, 49],
    "Knotweed": [30, 44, 66, 87, 89, 91],
    "Corn spurry": [61],
    "Chickweed": [79],
    "Solanales": [34, 41, 52],
    "Potato weed": [35],
    "Chamomile": [36, 78],
    "Thistle": [38, 39, 71, 72, 88],
    "Mercuries": [42],
    "Geranium": [45, 70],
    "Crucifer": [47, 51, 54, 58, 60, 80, 83, 96],
    "Poppy": [22, 63, 85],
    "Plantago": [56, 57, 64, 77],
    "Labiate": [50, 59, 67, 76],
}

RAW_TO_COARSE: Dict[int, str] = {}
RAW_TO_FINE: Dict[int, str] = {}
for name, ids in CROP_FINE_GROUPS.items():
    for _id in ids:
        RAW_TO_COARSE[_id] = "crop"
        RAW_TO_FINE[_id] = name
for name, ids in WEED_FINE_GROUPS.items():
    for _id in ids:
        RAW_TO_COARSE[_id] = "weed"
        RAW_TO_FINE[_id] = name

RAW_SOURCE_FINE_OVERRIDES: Dict[int, str] = {
    0: "Soil",
    14: "Courgette",
    16: "Radish",
    17: "Asparagus",
    19: "Flat leaf parsley",
    20: "Curly leaf parsley",
    21: "Cowslip",
    23: "Hemp",
    25: "Sage",
    28: "Clover",
    40: "Purslane",
    43: "Spurge",
    44: "Pale persicaria",
    46: "Cleavers",
    53: "Common mugwort",
    55: "Groundsel",
    73: "Creeping crowfoot",
    82: "Wild pansy",
    92: "Chives",
    93: "Garlic",
    95: "Wild carrot",
    97: "Giant fennel",
    98: "Common horsetail",
    99: "Common dandelion",
    255: "Vegetation",
}
RAW_SOURCE_FINE: Dict[int, str] = dict(RAW_TO_FINE)
RAW_SOURCE_FINE.update(RAW_SOURCE_FINE_OVERRIDES)

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = ("train", "val", "test")
DEFAULT_DATASET_ROOT = Path("data/raw/CropAndWeed")
DEFAULT_INSTANCE_ROOT = Path("data/work/t2_instance_masks")
DEFAULT_OUT_ROOT = Path("data/normalized/t2/cropandweed")


@dataclass
class Config:
    dataset_root: Path
    image_roots: List[Path]
    instance_root: Path
    out_root: Path
    transfer: str
    image_format: str
    overwrite: bool
    strict: bool
    max_images: Optional[int]


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize CropAndWeed pseudo instance masks into a minimal T2 format.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="CropAndWeed dataset root. Used to resolve raw image roots.",
    )
    parser.add_argument(
        "--image-roots",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit raw image roots. Defaults to cropandweed_images1of4..4 under --dataset-root.",
    )
    parser.add_argument(
        "--instance-root",
        type=Path,
        default=DEFAULT_INSTANCE_ROOT,
        help="Pseudo instance root containing instance_maps/, annotations.jsonl, and stats.json.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for normalized CropAndWeed T2 data.",
    )
    parser.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="hardlink",
        help="How to materialize images and instance maps into the normalized directory.",
    )
    parser.add_argument(
        "--image-format",
        choices=["png", "preserve"],
        default="preserve",
        help="If 'png', all normalized images are written as PNG. 'preserve' keeps original suffixes.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs if present.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if required image / pseudo instance files are missing or duplicated.",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()

    image_roots = list(args.image_roots or [])
    if not image_roots:
        image_roots = [args.dataset_root / f"cropandweed_images{idx}of4" for idx in range(1, 5)]

    return Config(
        dataset_root=args.dataset_root,
        image_roots=image_roots,
        instance_root=args.instance_root,
        out_root=args.out_root,
        transfer=args.transfer,
        image_format=args.image_format,
        overwrite=args.overwrite,
        strict=args.strict,
        max_images=args.max_images,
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


def canonical_triplet_from_name(name: str) -> Optional[Tuple[str, str, str]]:
    match = re.search(r"(ave|vwg)[-_]?(\d{4})[-_]?(\d{4})", name, flags=re.IGNORECASE)
    if not match:
        return None
    prefix, session, image_idx = match.group(1).lower(), match.group(2), match.group(3)
    return prefix, session, image_idx


def canonical_stem_from_name(name: str) -> Optional[str]:
    triplet = canonical_triplet_from_name(name)
    if triplet is None:
        return None
    prefix, session, image_idx = triplet
    return f"{prefix}-{session}-{image_idx}"


def canonical_image_id(canonical_stem: str) -> str:
    return f"caw_{canonical_stem}"


def canonical_stem_from_image_id(image_id: str) -> Optional[str]:
    if image_id.startswith("caw_"):
        return image_id[4:]
    return canonical_stem_from_name(image_id)


def group_id_from_canonical_stem(canonical_stem: str) -> str:
    prefix, session, _ = canonical_stem.split("-")
    return f"caw_{prefix}-{session}"


def choose_best_path(paths: Sequence[Path], prefer_variant_name: Optional[str] = None) -> Path:
    if len(paths) == 1:
        return paths[0]

    def score(path: Path) -> Tuple[int, int, int, str]:
        parts = [p.lower() for p in path.parts]
        prefer = 1 if prefer_variant_name and prefer_variant_name.lower() in parts else 0
        bbox_hint = 1 if any("bbox" in p for p in parts) else 0
        depth = -len(parts)
        return (prefer, bbox_hint, depth, str(path))

    return sorted(paths, key=score, reverse=True)[0]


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


def clip_bbox_xyxy(bbox: List[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def build_image_index(image_roots: Sequence[Path], strict: bool) -> Dict[str, Path]:
    index: Dict[str, List[Path]] = {}
    for root in image_roots:
        if not root.exists():
            raise FileNotFoundError(f"Image root does not exist: {root}")
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in VALID_IMAGE_SUFFIXES:
                continue
            cstem = canonical_stem_from_name(path.stem)
            if cstem is None:
                continue
            index.setdefault(cstem, []).append(path)

    chosen: Dict[str, Path] = {}
    for cstem, paths in index.items():
        unique = sorted(set(str(p) for p in paths))
        if strict and len(unique) > 1:
            raise RuntimeError(f"Duplicate image candidates for {cstem}: {unique}")
        chosen[cstem] = choose_best_path([Path(p) for p in unique])
    return chosen


def build_bbox_index(annotations_root: Path, strict: bool) -> Dict[str, Path]:
    if not annotations_root.exists():
        raise FileNotFoundError(f"Annotations root does not exist: {annotations_root}")

    bbox_candidates: Dict[str, List[Path]] = {}
    for path in annotations_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        cstem = canonical_stem_from_name(path.stem)
        if cstem is None:
            continue
        lower_parts = [p.lower() for p in path.parts]
        if any("bbox" in p for p in lower_parts):
            bbox_candidates.setdefault(cstem, []).append(path)

    resolved: Dict[str, Path] = {}
    for cstem, paths in bbox_candidates.items():
        unique = sorted(set(str(p) for p in paths))
        if strict and len(unique) > 1:
            path_objs = [Path(p) for p in unique]
            chosen = choose_best_path(path_objs, prefer_variant_name="CropAndWeed")
            others = [str(p) for p in path_objs if p != chosen]
            if others:
                raise RuntimeError(f"Duplicate bbox candidates for {cstem}; chosen={chosen}, others={others}")
        resolved[cstem] = choose_best_path([Path(p) for p in unique], prefer_variant_name="CropAndWeed")
    return resolved


def infer_split_from_path(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    for part in path.parts:
        lower = part.lower()
        if lower in SPLIT_NAMES:
            return lower
    stem_lower = path.stem.lower()
    for split_name in SPLIT_NAMES:
        if stem_lower.startswith(f"{split_name}_") or stem_lower.startswith(f"{split_name}-"):
            return split_name
    return None


# -----------------------------------------------------------------------------
# Parsing
# -----------------------------------------------------------------------------

def parse_bbox_rows(path: Path) -> List[dict]:
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        return []

    try:
        dialect = csv.Sniffer().sniff(text[:1024], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    rows: List[dict] = []
    stream = io.StringIO(text)
    reader = csv.DictReader(stream, dialect=dialect)
    if reader.fieldnames and any(fn is not None for fn in reader.fieldnames):
        field_map = {normalized_header(fn): fn for fn in reader.fieldnames if fn is not None}
        required = ["left", "top", "right", "bottom"]
        if not all(req in field_map for req in required):
            stream.seek(0)
            return parse_bbox_rows_without_header(stream, dialect)

        for row in reader:
            if row is None:
                continue
            if all((v is None or str(v).strip() == "") for v in row.values()):
                continue

            def get_num(key: str, default: Optional[int] = None) -> Optional[int]:
                if key not in field_map:
                    return default
                raw = row.get(field_map[key])
                if raw is None or str(raw).strip() == "":
                    return default
                return int(round(float(str(raw).strip())))

            parsed = {
                "left": get_num("left"),
                "top": get_num("top"),
                "right": get_num("right"),
                "bottom": get_num("bottom"),
                "label_id": get_num("label_id", get_num("labelid", get_num("label", None))),
                "stem_x": get_num("stem_x", None),
                "stem_y": get_num("stem_y", None),
            }
            if None in (parsed["left"], parsed["top"], parsed["right"], parsed["bottom"]):
                continue
            rows.append(parsed)
        return rows

    stream.seek(0)
    return parse_bbox_rows_without_header(stream, dialect)


def parse_bbox_rows_without_header(stream: io.StringIO, dialect: csv.Dialect) -> List[dict]:
    rows: List[dict] = []
    reader = csv.reader(stream, dialect=dialect)
    for row in reader:
        if not row or all(str(v).strip() == "" for v in row):
            continue
        if len(row) < 5:
            continue
        try:
            left = int(round(float(row[0])))
            top = int(round(float(row[1])))
            right = int(round(float(row[2])))
            bottom = int(round(float(row[3])))
            label_id = int(round(float(row[4])))
            stem_x = int(round(float(row[5]))) if len(row) > 5 and str(row[5]).strip() != "" else None
            stem_y = int(round(float(row[6]))) if len(row) > 6 and str(row[6]).strip() != "" else None
        except ValueError:
            continue
        rows.append(
            {
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "label_id": label_id,
                "stem_x": stem_x,
                "stem_y": stem_y,
            }
        )
    return rows


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    instance_maps_dir = cfg.out_root / "instance_maps"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    ensure_dir(images_dir)
    ensure_dir(instance_maps_dir)

    pseudo_annotations_path = cfg.instance_root / "annotations.jsonl"
    pseudo_stats_path = cfg.instance_root / "stats.json"
    pseudo_maps_dir = cfg.instance_root / "instance_maps"

    print("[1/4] Indexing raw images...", file=sys.stderr)
    image_index = build_image_index(cfg.image_roots, strict=cfg.strict)
    print(f"  Found {len(image_index)} unique image stems", file=sys.stderr)

    print("[2/4] Loading pseudo instance annotations...", file=sys.stderr)
    pseudo_records = load_jsonl(pseudo_annotations_path)
    pseudo_stats = load_json(pseudo_stats_path)
    if cfg.max_images is not None:
        pseudo_records = pseudo_records[: cfg.max_images]
    print(f"  Loaded {len(pseudo_records)} pseudo-instance image records", file=sys.stderr)

    annotations: List[dict] = []
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    stats_counter: Counter[str] = Counter()
    missing_images: List[str] = []
    missing_instance_maps: List[str] = []

    print("[3/4] Normalizing pseudo instance masks...", file=sys.stderr)
    for idx, record in enumerate(pseudo_records, start=1):
        image_id = str(record["image_id"])
        cstem = canonical_stem_from_image_id(image_id)
        if cstem is None:
            msg = f"Could not recover canonical stem from image_id={image_id}"
            if cfg.strict:
                raise ValueError(msg)
            print(f"  [WARN] {msg}; skipping", file=sys.stderr)
            continue

        image_path = image_index.get(cstem)
        if image_path is None:
            msg = f"Missing raw image for {cstem}"
            if cfg.strict:
                raise FileNotFoundError(msg)
            missing_images.append(cstem)
            print(f"  [WARN] {msg}; skipping", file=sys.stderr)
            continue

        src_instance_map_relpath = record.get("mask_relpath", f"instance_maps/{image_id}.png")
        src_instance_map_path = cfg.instance_root / src_instance_map_relpath
        if not src_instance_map_path.exists():
            msg = f"Missing pseudo instance map for {image_id}: {src_instance_map_path}"
            if cfg.strict:
                raise FileNotFoundError(msg)
            missing_instance_maps.append(image_id)
            print(f"  [WARN] {msg}; skipping", file=sys.stderr)
            continue

        out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{image_path.suffix.lower()}"
        out_image_path = images_dir / out_image_name
        if cfg.image_format == "png":
            materialize_or_convert_image(image_path, out_image_path, cfg.transfer, cfg.overwrite)
        else:
            materialize_file(image_path, out_image_path, cfg.transfer, cfg.overwrite)

        out_instance_map_path = instance_maps_dir / f"{image_id}.png"
        materialize_file(src_instance_map_path, out_instance_map_path, cfg.transfer, cfg.overwrite)

        width = int(record["width"])
        height = int(record["height"])
        split_source = infer_split_from_path(Path(record.get("meta", {}).get("bbox_source", ""))) or infer_split_from_path(image_path) or "unspecified"
        split_counter[split_source] += 1

        group_id = group_id_from_canonical_stem(cstem)
        queryable_families: Counter[str] = Counter()
        instances: List[dict] = []

        for src_instance in record.get("instances", []):
            class_coarse = str(src_instance.get("class_coarse", "ignore"))
            class_fine = str(src_instance.get("class_fine", src_instance.get("class_coarse", "ignore")))
            raw_label_id = int(src_instance.get("raw_label_id", -1)) if src_instance.get("raw_label_id") is not None else -1
            ignore_for_query = class_coarse == "ignore"

            mask_area = int(src_instance.get("mask_area", 0))
            mask_area_ratio = float(mask_area / float(width * height)) if width > 0 and height > 0 else 0.0
            instance = {
                "object_id": str(src_instance["object_id"]),
                "instance_local_id": int(src_instance["instance_local_id"]),
                "source_instance_id": int(src_instance.get("instance_local_id", len(instances) + 1)),
                "class_family_global": class_coarse,
                "class_coarse": class_coarse,
                "class_fine": class_fine,
                "bbox_xyxy": src_instance.get("bbox_xyxy"),
                "mask_bbox_xyxy": src_instance.get("mask_bbox_xyxy"),
                "mask_area": mask_area,
                "mask_area_ratio": mask_area_ratio,
                "mask_fill_ratio": float(src_instance.get("mask_fill_ratio", 0.0)),
                "ignore_for_query_generation": ignore_for_query,
                "stem_xy": src_instance.get("stem_xy"),
                "seed_xy": src_instance.get("seed_xy"),
                "raw_label_id": raw_label_id,
            }
            instances.append(instance)
            coarse_counter[class_coarse] += 1
            fine_counter[class_fine] += 1
            if not ignore_for_query:
                queryable_families[class_coarse] += 1

        num_instances = len(instances)
        num_queryable = sum(1 for x in instances if not x["ignore_for_query_generation"])
        stats_counter["images"] += 1
        stats_counter["instances"] += num_instances
        stats_counter["queryable_instances"] += num_queryable

        annotations.append(
            {
                "image_id": image_id,
                "source": "cropandweed",
                "sensor_type": "ground",
                "scene_family": "crop_weed",
                "task_candidates": ["T2"],
                "annotation_type": "instance_mask",
                "rgb_relpath": f"images/{out_image_name}",
                "mask_relpath": f"instance_maps/{image_id}.png",
                "width": width,
                "height": height,
                "group_id": group_id,
                "split_source": split_source,
                "meta": {
                    "subset_family": cstem.split("-")[0],
                    "session_id": cstem.split("-")[1],
                    "image_seq": cstem.split("-")[2],
                    "mask_encoding": "uint16_instance_map",
                    "mask_provenance": "pseudo_from_semantic_and_bbox",
                    "pseudo_instance_root": str(cfg.instance_root),
                    "pseudo_instance_map_path": str(src_instance_map_path),
                    "pseudo_bbox_source": record.get("meta", {}).get("bbox_source"),
                    "pseudo_mask_source": record.get("meta", {}).get("mask_source"),
                    "num_instances": num_instances,
                    "num_queryable_instances": num_queryable,
                    "queryable_families": sorted(queryable_families.keys()),
                    "query_capabilities": {
                        "can_single": num_queryable >= 1,
                        "can_multi": any(v >= 2 for v in queryable_families.values()),
                        "can_empty": True,
                    },
                    "pseudo_recipe": {
                        "bbox_margin": record.get("meta", {}).get("bbox_margin"),
                        "min_instance_area": record.get("meta", {}).get("min_instance_area"),
                        "min_mask_box_side": record.get("meta", {}).get("min_mask_box_side"),
                        "min_mask_box_width": record.get("meta", {}).get("min_mask_box_width"),
                        "min_mask_box_height": record.get("meta", {}).get("min_mask_box_height"),
                        "min_mask_fill_ratio": record.get("meta", {}).get("min_mask_fill_ratio"),
                        "drop_ignore_instances": record.get("meta", {}).get("drop_ignore_instances"),
                    },
                },
                "instances": instances,
            }
        )

        if idx % 250 == 0:
            print(f"  processed {idx}/{len(pseudo_records)} images", file=sys.stderr)

    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "CropAndWeed",
        "normalized_for": "T2 Generalized Instance Grounding (mask)",
        "annotation_type": "instance_mask",
        "label_mapping": "Official CropOrWeed2 collapse to crop/weed; unmapped ids kept as ignore",
        "mask_source": "pseudo instance masks derived from semantic masks + bbox + stems",
        "mask_encoding": "uint16_instance_map",
        "mask_provenance": "pseudo_from_semantic_and_bbox",
        "output_files": {
            "images_dir": "images/",
            "instance_maps_dir": "instance_maps/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": int(stats_counter["images"]),
        "num_instances": int(stats_counter["instances"]),
        "num_queryable_instances": int(stats_counter["queryable_instances"]),
        "num_missing_images_skipped": len(missing_images),
        "num_missing_instance_maps_skipped": len(missing_instance_maps),
        "split_hist": dict(sorted(split_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "top_50_fine_class_hist": dict(fine_counter.most_common(50)),
        "pseudo_generation_stats": pseudo_stats,
    }
    ensure_dir(stats_path.parent)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {stats['num_instances']} objects", file=sys.stderr)
    if missing_images:
        print(f"  [WARN] missing images skipped: {len(missing_images)}", file=sys.stderr)
    if missing_instance_maps:
        print(f"  [WARN] missing instance maps skipped: {len(missing_instance_maps)}", file=sys.stderr)


if __name__ == "__main__":
    main()
