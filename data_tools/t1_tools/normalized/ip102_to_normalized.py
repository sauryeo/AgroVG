#!/usr/bin/env python3
"""
Minimal IP102 Detection -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple and aligned with the minimal
T1 schema already used for CropAndWeed / PhenoBench / MinneApple.

Expected raw inputs
-------------------
<raw_root>/
  Annotations/
    *.xml
    *.txt   (optional split files; ignored unless they look like split lists)
  JPEGImages/
    *.jpg / *.jpeg / *.png / *.bmp

The directory shown by the user is typically:
  dataset/IP102_v1.1/Detection/VOC2007/VOC2007

This converter only uses XML files that have a paired image in JPEGImages.
Images without XML annotations are ignored for T1.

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
All valid instances are mapped to:
  - class_family_global = pest
  - class_coarse        = pest
  - class_fine          = original IP102 category name from the VOC XML

Usage
-----
python ip102_detection_t1_normalized_minimal.py \
  --raw-root /path/to/IP102_v1.1/Detection/VOC2007/VOC2007 \
  --out-root /path/to/normalized/ip102_detection_t1 \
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
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train", "val", "test", "trainval", "all"}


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
    parser = argparse.ArgumentParser(description="Normalize IP102 Detection into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/IP102/VOC2007"),
        help="Path to IP102 detection VOC2007 root containing Annotations/ and JPEGImages/",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/ip102"),
        help="Output directory, e.g. normalized/ip102_detection_t1",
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
        help="Fail immediately if required image / xml files are missing or malformed.",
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


def sanitize_class_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name


def normalize_class_token(name: str) -> str:
    return sanitize_class_name(name).lower()


def centroid_from_bbox_xyxy(bbox: List[int]) -> List[float]:
    x1, y1, x2, y2 = bbox
    return [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def validate_layout(raw_root: Path, strict: bool) -> Tuple[Path, Path]:
    ann_dir = raw_root / "Annotations"
    img_dir = raw_root / "JPEGImages"
    if strict:
        if not ann_dir.exists():
            raise FileNotFoundError(f"Missing Annotations dir: {ann_dir}")
        if not img_dir.exists():
            raise FileNotFoundError(f"Missing JPEGImages dir: {img_dir}")
    return ann_dir, img_dir


def candidate_class_map_paths(raw_root: Path) -> List[Path]:
    candidates: List[Path] = []
    seen: set[str] = set()
    for base in [raw_root, raw_root.parent, raw_root.parent.parent]:
        if base is None:
            continue
        for name in ["classes.txt", "class.txt", "categories.txt", "category.txt"]:
            path = base / name
            key = str(path.resolve()) if path.exists() else str(path)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(path)
    return candidates


def load_optional_class_map(raw_root: Path) -> Tuple[Dict[int, str], Optional[Path]]:
    for path in candidate_class_map_paths(raw_root):
        if not path.exists() or not path.is_file():
            continue
        mapping: Dict[int, str] = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.match(r"^(\d+)\s+(.+)$", line)
            if match is None:
                continue
            class_id = int(match.group(1))
            class_name = sanitize_class_name(match.group(2))
            if class_name:
                mapping[class_id] = class_name
        if mapping:
            return mapping, path
    return {}, None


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


def build_xml_index(ann_dir: Path, strict: bool) -> Dict[str, Path]:
    if not ann_dir.exists():
        if strict:
            raise FileNotFoundError(f"Missing annotation dir: {ann_dir}")
        return {}

    index: Dict[str, Path] = {}
    for path in ann_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".xml":
            continue
        if path.stem in index and strict:
            raise RuntimeError(f"Duplicate XML stem found: {path.stem}")
        index[path.stem] = path
    return index


def discover_optional_split_lists(raw_root: Path, ann_dir: Path) -> Dict[str, str]:
    """
    Best-effort parsing of optional split txt files if present.
    Only files with common split names are considered.
    Expected simple format: one image id per line (extra tokens ignored).
    """
    stem_to_split: Dict[str, str] = {}
    candidate_dirs: List[Path] = [
        raw_root / "ImageSets" / "Main",
        raw_root / "ImageSets",
        raw_root,
        ann_dir,
    ]
    seen_dirs: set[str] = set()
    for split_dir in candidate_dirs:
        if not split_dir.exists() or not split_dir.is_dir():
            continue
        key = str(split_dir.resolve())
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        for txt_path in sorted(split_dir.glob("*.txt")):
            split_name = txt_path.stem.lower()
            if split_name not in SPLIT_NAMES:
                continue
            try:
                for line in txt_path.read_text(encoding="utf-8-sig").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # VOC-style lists may have 'stem score' or just 'stem'
                    stem = line.split()[0]
                    if stem:
                        # Prefer earlier directories in candidate_dirs.
                        stem_to_split.setdefault(stem, split_name)
            except Exception:
                continue
    return stem_to_split


def infer_numeric_class_offset(raw_numeric_ids: Sequence[int], official_class_ids: Sequence[int]) -> int:
    if not raw_numeric_ids or not official_class_ids:
        return 0
    raw_set = set(raw_numeric_ids)
    official_set = set(official_class_ids)
    if raw_set.issubset(official_set):
        return 0
    shifted_set = {x + 1 for x in raw_set}
    if shifted_set.issubset(official_set):
        return 1
    return 0


def resolve_class_label(
    raw_class_name: str,
    official_id_to_name: Dict[int, str],
    official_name_to_id: Dict[str, int],
    fallback_name_to_id: Dict[str, int],
    numeric_offset: int,
) -> Tuple[str, int]:
    class_name = sanitize_class_name(raw_class_name)
    if class_name.isdigit():
        raw_numeric_id = int(class_name)
        resolved_id = raw_numeric_id + numeric_offset
        resolved_name = official_id_to_name.get(resolved_id)
        if resolved_name is not None:
            return resolved_name, resolved_id
        return f"class_{resolved_id}", resolved_id

    normalized = normalize_class_token(class_name)
    if normalized in official_name_to_id:
        resolved_id = official_name_to_id[normalized]
        return official_id_to_name[resolved_id], resolved_id
    if class_name in fallback_name_to_id:
        return class_name, fallback_name_to_id[class_name]
    return class_name, 0


# -----------------------------------------------------------------------------
# VOC XML parsing
# -----------------------------------------------------------------------------

def parse_voc_xml(xml_path: Path) -> Tuple[Optional[int], Optional[int], List[dict]]:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        raise RuntimeError(f"Failed to parse XML: {xml_path}\n{e}")

    width = None
    height = None
    size_node = root.find("size")
    if size_node is not None:
        w_node = size_node.find("width")
        h_node = size_node.find("height")
        if w_node is not None and h_node is not None:
            try:
                width = int(float(w_node.text)) if w_node.text is not None else None
                height = int(float(h_node.text)) if h_node.text is not None else None
            except Exception:
                width, height = None, None

    objects: List[dict] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        if name_node is None or name_node.text is None:
            continue
        class_name = sanitize_class_name(name_node.text)

        difficult = 0
        difficult_node = obj.find("difficult")
        if difficult_node is not None and difficult_node.text is not None:
            try:
                difficult = int(float(difficult_node.text))
            except Exception:
                difficult = 0

        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = int(round(float(bnd.find("xmin").text)))  # type: ignore[arg-type]
            ymin = int(round(float(bnd.find("ymin").text)))  # type: ignore[arg-type]
            xmax = int(round(float(bnd.find("xmax").text)))  # type: ignore[arg-type]
            ymax = int(round(float(bnd.find("ymax").text)))  # type: ignore[arg-type]
        except Exception:
            continue

        # VOC is often 1-based inclusive; convert to 0-based half-open.
        bbox_xyxy = [xmin - 1, ymin - 1, xmax, ymax]
        objects.append(
            {
                "class_name": class_name,
                "bbox_xyxy": bbox_xyxy,
                "difficult": difficult,
            }
        )
    return width, height, objects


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

    ann_dir, img_dir = validate_layout(cfg.raw_root, cfg.strict)

    print("[1/4] Indexing IP102 detection images and XMLs...", file=sys.stderr)
    image_index = build_image_index(img_dir, strict=cfg.strict)
    xml_index = build_xml_index(ann_dir, strict=cfg.strict)
    split_map = discover_optional_split_lists(cfg.raw_root, ann_dir)

    stems = sorted(set(xml_index.keys()) & set(image_index.keys()))
    if cfg.max_images is not None:
        stems = stems[: cfg.max_images]
    print(f"  found {len(stems)} paired XML-image items", file=sys.stderr)

    annotations: List[dict] = []
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    missing_images = sorted(set(xml_index.keys()) - set(image_index.keys()))
    extra_images = sorted(set(image_index.keys()) - set(xml_index.keys()))

    official_id_to_name, class_map_path = load_optional_class_map(cfg.raw_root)
    official_name_to_id = {normalize_class_token(v): k for k, v in official_id_to_name.items()}
    # Build a stable fallback mapping for unresolved non-numeric class names.
    class_names: List[str] = []
    for stem in stems:
        _, _, objs = parse_voc_xml(xml_index[stem])
        class_names.extend([o["class_name"] for o in objs])
    unique_class_names = sorted(set(class_names))
    numeric_class_ids = sorted({int(x) for x in unique_class_names if x.isdigit()})
    numeric_offset = infer_numeric_class_offset(numeric_class_ids, official_id_to_name.keys())
    next_fallback_id = max(official_id_to_name.keys(), default=0) + 1
    fallback_name_to_id: Dict[str, int] = {}
    for class_name in unique_class_names:
        if class_name.isdigit():
            continue
        if normalize_class_token(class_name) in official_name_to_id:
            continue
        fallback_name_to_id[class_name] = next_fallback_id
        next_fallback_id += 1

    print("[2/4] Normalizing images and XML boxes...", file=sys.stderr)
    for idx, stem in enumerate(stems, start=1):
        image_path = image_index[stem]
        xml_path = xml_index[stem]
        split_source = split_map.get(stem, "unspecified")

        image_id = f"ipd_{stem}"
        group_id = image_id  # no reliable higher-level grouping is available in this layout

        out_image_name = f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{image_path.suffix.lower()}"
        out_image_path = images_dir / out_image_name
        if cfg.image_format == "png":
            materialize_or_convert_image(image_path, out_image_path, cfg.transfer, cfg.overwrite)
        else:
            materialize_file(image_path, out_image_path, cfg.transfer, cfg.overwrite)

        with Image.open(out_image_path) as img:
            width, height = img.size

        xml_w, xml_h, raw_objects = parse_voc_xml(xml_path)
        if xml_w is not None and xml_h is not None and (xml_w != width or xml_h != height):
            # Keep the real image size; XML size can occasionally be stale.
            pass

        instances: List[dict] = []
        for local_idx, obj in enumerate(raw_objects, start=1):
            bbox_xyxy = clip_bbox_xyxy(obj["bbox_xyxy"], width, height)
            if bbox_xyxy is None:
                dropped_invalid_boxes += 1
                continue

            bw = bbox_xyxy[2] - bbox_xyxy[0]
            bh = bbox_xyxy[3] - bbox_xyxy[1]
            area = bw * bh
            if bw < cfg.min_box_side or bh < cfg.min_box_side or area < cfg.min_box_area:
                dropped_small_boxes += 1
                continue

            class_fine, raw_label_id = resolve_class_label(
                raw_class_name=obj["class_name"],
                official_id_to_name=official_id_to_name,
                official_name_to_id=official_name_to_id,
                fallback_name_to_id=fallback_name_to_id,
                numeric_offset=numeric_offset,
            )
            ignore_for_query_generation = bool(obj.get("difficult", 0) == 1)

            instances.append(
                {
                    "object_id": f"{image_id}_obj_{local_idx:04d}",
                    "class_family_global": "pest",
                    "class_coarse": "pest",
                    "class_fine": class_fine,
                    "bbox_xyxy": bbox_xyxy,
                    "ignore_for_query_generation": ignore_for_query_generation,
                    "stem_xy": centroid_from_bbox_xyxy(bbox_xyxy),
                    "raw_label_id": raw_label_id,
                }
            )
            coarse_counter["pest"] += 1
            fine_counter[class_fine] += 1

        num_instances = len(instances)
        num_queryable = sum(1 for ins in instances if not ins["ignore_for_query_generation"])
        split_counter[split_source] += 1

        annotation_record = {
            "image_id": image_id,
            "source": "ip102_detection",
            "sensor_type": "ground",
            "scene_family": "pest",
            "task_candidates": ["T1"],
            "annotation_type": "bbox",
            "rgb_relpath": f"images/{out_image_name}",
            "width": width,
            "height": height,
            "group_id": group_id,
            "split_source": split_source,
            "meta": {
                "raw_stem": stem,
                "raw_xml": str(xml_path),
                "num_instances": num_instances,
                "num_queryable_instances": num_queryable,
                "queryable_families": ["pest"] if num_queryable > 0 else [],
                "query_capabilities": {
                    "can_single": num_queryable >= 1,
                    "can_multi": num_queryable >= 2,
                    "can_empty": True,
                },
            },
            "instances": instances,
        }
        annotations.append(annotation_record)

        if idx % 500 == 0:
            print(f"  processed {idx}/{len(stems)} images", file=sys.stderr)

    print("[3/4] Writing manifests...", file=sys.stderr)
    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "IP102 Detection",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "All valid instances mapped to pest / official fine class retained when classes.txt is available",
        "geometry_policy": "Boxes parsed from VOC XML bndbox annotations",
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
        "missing_images_for_xml": len(missing_images),
        "extra_images_without_xml": len(extra_images),
        "split_hist": dict(sorted(split_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
        "num_fine_classes": len(fine_counter),
        "class_map_path": str(class_map_path) if class_map_path is not None else None,
        "numeric_class_offset": numeric_offset,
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
