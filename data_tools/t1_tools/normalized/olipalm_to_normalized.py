#!/usr/bin/env python3
"""
Minimal YouZong -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple and aligned with the minimal
T1 schema already used for the other dataset converters in this folder.

Expected raw inputs
-------------------
<raw_root>/
  annotations/
    instances_train.json
    instances_val.json
    instances_test.json
  train/
    *.jpg / *.jpeg / *.png / *.bmp
  val/
    *.jpg / *.jpeg / *.png / *.bmp
  test/
    *.jpg / *.jpeg / *.png / *.bmp

YouZong uses a COCO-style detection layout with split-specific image folders
and split-specific JSON files.

Leakage handling
----------------
The public YouZong layout may contain identical labeled samples across splits.
This converter resolves cross-split leakage before writing the normalized
release:
  - duplicates are detected by shared file_name across annotated splits
  - duplicates are validated using image metadata + bbox/category signature
  - only the highest-priority split is kept: test > val > train

If the same file_name appears across splits but does not have the same metadata
and annotations, the script raises in strict mode and otherwise keeps all
variants while marking the collision in stats.json.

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
YouZong is treated as a single-class dataset:
  - class_family_global = oil_palm
  - class_coarse        = oil_palm
  - class_fine          = oil_palm

Usage
-----
python olipalm_to_normalized.py \
  --raw-root /path/to/YouZong \
  --out-root /path/to/normalized/youzong_t1 \
  --transfer symlink \
  --image-format png \
  --max-border-black-ratio 0.02

Black-border filtering
----------------------
Some cropped tiles contain large border-connected pure-black regions. When
black-border filtering is enabled, the converter downsamples the image,
measures the ratio of border-connected near-black pixels, and skips tiles whose
ratio exceeds `--max-border-black-ratio`. Use `--no-filter-border-black` to
disable this behavior.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SPLITS = ("train", "val", "test")
DEDUP_PRIORITY = {"train": 0, "val": 1, "test": 2}
CLASS_NAME = "oil_palm"
NEAREST_RESAMPLE = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST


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
    filter_border_black: bool
    black_pixel_threshold: int
    max_border_black_ratio: float
    black_check_size: int


@dataclass
class ImageEntry:
    split: str
    image_id_local: int
    file_name: str
    width: int
    height: int
    src_path: Path
    annotations_raw: List[dict]

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem

    @property
    def ext(self) -> str:
        suffix = Path(self.file_name).suffix.lower()
        return suffix if suffix in VALID_IMAGE_SUFFIXES else ".jpg"

    @property
    def global_image_id(self) -> str:
        return f"youzong_{self.split}_{self.stem}"


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize YouZong into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/YouZong"),
        help="Path to YouZong root containing annotations/ and train/val/test/",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/oilpalmuav"),
        help="Output directory, e.g. normalized/youzong_t1",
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
        help="Fail immediately if required files are missing or duplicated.",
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
    parser.set_defaults(filter_border_black=True)
    parser.add_argument(
        "--filter-border-black",
        dest="filter_border_black",
        action="store_true",
        help="Enable skipping images whose border-connected near-black area exceeds the configured ratio.",
    )
    parser.add_argument(
        "--no-filter-border-black",
        dest="filter_border_black",
        action="store_false",
        help="Disable black-border filtering and keep all images regardless of border black area.",
    )
    parser.add_argument(
        "--black-pixel-threshold",
        type=int,
        default=4,
        help="Treat a pixel as black when all RGB channels are <= this value.",
    )
    parser.add_argument(
        "--max-border-black-ratio",
        type=float,
        default=0.02,
        help="Skip an image when its border-connected near-black area ratio exceeds this value.",
    )
    parser.add_argument(
        "--black-check-size",
        type=int,
        default=128,
        help="Resize the longest image side to this size before black-border analysis. Use 0 to disable resizing.",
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
        filter_border_black=args.filter_border_black,
        black_pixel_threshold=args.black_pixel_threshold,
        max_border_black_ratio=args.max_border_black_ratio,
        black_check_size=args.black_check_size,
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


def clip_bbox_xyxy(bbox: Sequence[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def centroid_from_bbox_xyxy(bbox: Sequence[int]) -> List[float]:
    x1, y1, x2, y2 = bbox
    return [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]


def border_connected_black_ratio(src_path: Path, pixel_threshold: int, analysis_size: int) -> float:
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        if analysis_size > 0:
            longest_side = max(width, height)
            if longest_side > analysis_size:
                scale = analysis_size / float(longest_side)
                resized = (
                    max(1, int(round(width * scale))),
                    max(1, int(round(height * scale))),
                )
                rgb = rgb.resize(resized, resample=NEAREST_RESAMPLE)
        width, height = rgb.size
        pixels = list(rgb.getdata())

    total = width * height
    if total <= 0:
        return 1.0

    black_mask = bytearray(total)
    for idx, (r, g, b) in enumerate(pixels):
        if r <= pixel_threshold and g <= pixel_threshold and b <= pixel_threshold:
            black_mask[idx] = 1

    if not any(black_mask):
        return 0.0

    visited = bytearray(total)
    queue: deque[int] = deque()

    def enqueue(index: int) -> None:
        if black_mask[index] and not visited[index]:
            visited[index] = 1
            queue.append(index)

    for x in range(width):
        enqueue(x)
        enqueue((height - 1) * width + x)
    for y in range(1, height - 1):
        enqueue(y * width)
        enqueue(y * width + (width - 1))

    connected_black_pixels = 0
    while queue:
        index = queue.popleft()
        connected_black_pixels += 1
        x = index % width
        y = index // width
        if x > 0:
            enqueue(index - 1)
        if x + 1 < width:
            enqueue(index + 1)
        if y > 0:
            enqueue(index - width)
        if y + 1 < height:
            enqueue(index + width)

    return connected_black_pixels / float(total)


def should_skip_for_border_black(entry: ImageEntry, cfg: Config) -> Tuple[bool, float]:
    ratio = border_connected_black_ratio(
        src_path=entry.src_path,
        pixel_threshold=cfg.black_pixel_threshold,
        analysis_size=cfg.black_check_size,
    )
    return ratio > cfg.max_border_black_ratio, ratio


def split_json_path(raw_root: Path, split: str) -> Path:
    return raw_root / "annotations" / f"instances_{split}.json"


def image_dir_path(raw_root: Path, split: str) -> Path:
    return raw_root / split


def infer_group_id(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) >= 3:
        return f"yz_{parts[0]}_{parts[1]}_{parts[2]}"
    token = re.split(r"[_-]", stem)[0].strip()
    if token:
        return f"yz_{token}"
    return "yz_unspecified"


def raw_signature(entry: ImageEntry) -> Tuple[int, int, Tuple[Tuple[int, Tuple[int, int, int, int]], ...]]:
    ann_sig: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for ann in entry.annotations_raw:
        bbox = ann.get("bbox", [])
        if bbox is None or len(bbox) != 4:
            ann_sig.append((int(ann.get("category_id", -1)), (-1, -1, -1, -1)))
            continue
        x, y, w, h = bbox
        ann_sig.append(
            (
                int(ann.get("category_id", -1)),
                (int(round(x)), int(round(y)), int(round(w)), int(round(h))),
            )
        )
    ann_sig.sort()
    return (int(entry.width), int(entry.height), tuple(ann_sig))


def load_split_entries(cfg: Config, split: str) -> List[ImageEntry]:
    ann_path = split_json_path(cfg.raw_root, split)
    img_dir = image_dir_path(cfg.raw_root, split)
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {ann_path}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {img_dir}")

    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = data.get("categories", [])
    if cfg.strict and not categories:
        raise RuntimeError(f"No categories found in {ann_path}")

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    anns_by_image: Dict[int, List[dict]] = defaultdict(list)
    for ann in annotations:
        anns_by_image[int(ann["image_id"])].append(ann)

    entries: List[ImageEntry] = []
    for image in images:
        file_name = str(image["file_name"])
        src_path = img_dir / file_name
        if not src_path.exists():
            if cfg.strict:
                raise FileNotFoundError(f"Missing image for split={split}: {src_path}")
            continue
        if src_path.suffix.lower() not in VALID_IMAGE_SUFFIXES:
            if cfg.strict:
                raise RuntimeError(f"Unsupported image suffix: {src_path}")
            continue
        entries.append(
            ImageEntry(
                split=split,
                image_id_local=int(image["id"]),
                file_name=file_name,
                width=int(image["width"]),
                height=int(image["height"]),
                src_path=src_path,
                annotations_raw=anns_by_image.get(int(image["id"]), []),
            )
        )
    return entries


def resolve_cross_split_leakage(entries: Sequence[ImageEntry], strict: bool) -> Tuple[List[ImageEntry], dict]:
    by_name: Dict[str, List[ImageEntry]] = defaultdict(list)
    for entry in entries:
        by_name[entry.file_name].append(entry)

    kept: List[ImageEntry] = []
    duplicate_groups = 0
    identical_groups = 0
    conflicting_groups = 0
    removed_by_split: Counter[str] = Counter()
    conflict_examples: List[dict] = []

    for file_name, group in by_name.items():
        if len(group) == 1:
            kept.append(group[0])
            continue

        duplicate_groups += 1
        signatures = {raw_signature(item) for item in group}
        if len(signatures) == 1:
            identical_groups += 1
            chosen = max(group, key=lambda x: (DEDUP_PRIORITY.get(x.split, -1), x.global_image_id))
            kept.append(chosen)
            for item in group:
                if item is chosen:
                    continue
                removed_by_split[item.split] += 1
            continue

        conflicting_groups += 1
        example = {"file_name": file_name, "splits": sorted(item.split for item in group)}
        conflict_examples.append(example)
        if strict:
            raise RuntimeError(
                "Cross-split filename collision with different labels/metadata: "
                f"{file_name} across {example['splits']}"
            )
        kept.extend(sorted(group, key=lambda x: (x.split, x.global_image_id)))

    kept.sort(key=lambda x: (DEDUP_PRIORITY.get(x.split, -1), x.file_name, x.global_image_id))
    leakage_stats = {
        "dedupe_priority": ["test", "val", "train"],
        "num_duplicate_filename_groups": duplicate_groups,
        "num_identical_cross_split_groups_removed": identical_groups,
        "num_conflicting_filename_groups_kept": conflicting_groups,
        "num_removed_by_split": dict(sorted(removed_by_split.items())),
        "conflict_examples_preview": conflict_examples[:20],
    }
    return kept, leakage_stats


def output_image_name(entry: ImageEntry, image_format: str) -> str:
    suffix = ".png" if image_format == "png" else entry.ext
    return f"{entry.global_image_id}{suffix}"


def build_instance(
    image_id: str,
    local_idx: int,
    ann: dict,
    width: int,
    height: int,
    min_box_area: int,
    min_box_side: int,
) -> Optional[dict]:
    bbox = ann.get("bbox", [])
    if bbox is None or len(bbox) != 4:
        return None

    x, y, w, h = bbox
    w = int(round(w))
    h = int(round(h))
    if w <= 0 or h <= 0 or w < min_box_side or h < min_box_side or (w * h) < min_box_area:
        return None

    x1 = int(round(x))
    y1 = int(round(y))
    bbox_xyxy = clip_bbox_xyxy([x1, y1, x1 + w, y1 + h], width, height)
    if bbox_xyxy is None:
        return None

    raw_category_id = int(ann.get("category_id", 1))
    return {
        "object_id": f"{image_id}_obj_{local_idx:04d}",
        "class_family_global": CLASS_NAME,
        "class_coarse": CLASS_NAME,
        "class_fine": CLASS_NAME,
        "bbox_xyxy": bbox_xyxy,
        "ignore_for_query_generation": False,
        "stem_xy": centroid_from_bbox_xyxy(bbox_xyxy),
        "raw_label_id": raw_category_id,
        "raw_category_id": raw_category_id,
        "raw_annotation_id": int(ann.get("id", local_idx)),
        "raw_bbox_xywh": [x1, y1, w, h],
    }


def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    ensure_dir(images_dir)

    print("[1/4] Loading COCO split files...", file=sys.stderr)
    all_entries: List[ImageEntry] = []
    raw_image_counts: Dict[str, int] = {}
    raw_instance_counts: Dict[str, int] = {}
    for split in DEFAULT_SPLITS:
        split_entries = load_split_entries(cfg, split)
        all_entries.extend(split_entries)
        raw_image_counts[split] = len(split_entries)
        raw_instance_counts[split] = sum(len(x.annotations_raw) for x in split_entries)
        print(
            f"  {split}: {raw_image_counts[split]} images, {raw_instance_counts[split]} raw annotations",
            file=sys.stderr,
        )

    print("[2/4] Resolving cross-split leakage...", file=sys.stderr)
    deduped_entries, leakage_stats = resolve_cross_split_leakage(all_entries, strict=cfg.strict)
    if cfg.max_images is not None:
        deduped_entries = deduped_entries[: cfg.max_images]
    print(f"  kept {len(deduped_entries)} images after dedupe", file=sys.stderr)

    print("[3/4] Writing normalized records...", file=sys.stderr)
    annotations: List[dict] = []
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    images_written_by_split: Counter[str] = Counter()
    instances_written_by_split: Counter[str] = Counter()
    dropped_invalid_boxes = 0
    skipped_black_border_images = 0
    skipped_black_border_by_split: Counter[str] = Counter()
    skipped_black_border_examples: List[dict] = []

    for idx, entry in enumerate(deduped_entries, start=1):
        if cfg.filter_border_black:
            should_skip, border_black_ratio = should_skip_for_border_black(entry, cfg)
            if should_skip:
                skipped_black_border_images += 1
                skipped_black_border_by_split[entry.split] += 1
                if len(skipped_black_border_examples) < 20:
                    skipped_black_border_examples.append(
                        {
                            "image_id": entry.global_image_id,
                            "file_name": entry.file_name,
                            "split": entry.split,
                            "border_black_ratio": round(border_black_ratio, 6),
                        }
                    )
                continue

        image_id = entry.global_image_id
        out_name = output_image_name(entry, cfg.image_format)
        out_path = images_dir / out_name
        if cfg.image_format == "png":
            materialize_or_convert_image(entry.src_path, out_path, cfg.transfer, overwrite=cfg.overwrite)
        else:
            materialize_file(entry.src_path, out_path, cfg.transfer, overwrite=cfg.overwrite)

        width = entry.width
        height = entry.height
        instances: List[dict] = []
        queryable_families: Counter[str] = Counter()

        for local_idx, ann in enumerate(entry.annotations_raw, start=1):
            instance = build_instance(
                image_id=image_id,
                local_idx=local_idx,
                ann=ann,
                width=width,
                height=height,
                min_box_area=cfg.min_box_area,
                min_box_side=cfg.min_box_side,
            )
            if instance is None:
                dropped_invalid_boxes += 1
                continue
            instances.append(instance)
            coarse_counter[instance["class_coarse"]] += 1
            fine_counter[instance["class_fine"]] += 1
            queryable_families[instance["class_family_global"]] += 1

        num_instances = len(instances)
        num_queryable = sum(1 for x in instances if not x["ignore_for_query_generation"])
        group_id = infer_group_id(entry.stem)

        annotation_record = {
            "image_id": image_id,
            "source": "youzong",
            "sensor_type": "aerial",
            "scene_family": "oil_palm_plantation",
            "task_candidates": ["T1"],
            "annotation_type": "bbox",
            "rgb_relpath": f"images/{out_name}",
            "width": width,
            "height": height,
            "group_id": group_id,
            "split_source": entry.split,
            "meta": {
                "raw_file_name": entry.file_name,
                "raw_split": entry.split,
                "raw_image_id": entry.image_id_local,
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
        images_written_by_split[entry.split] += 1
        instances_written_by_split[entry.split] += num_instances

        if idx % 500 == 0:
            print(f"  processed {idx}/{len(deduped_entries)} images", file=sys.stderr)

    if cfg.filter_border_black:
        print(
            "  skipped "
            f"{skipped_black_border_images} images with excessive border-connected black area",
            file=sys.stderr,
        )

    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "YouZong",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "Single-class dataset mapped to oil_palm for global/coarse/fine labels.",
        "leakage_resolution": leakage_stats,
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_black_border_images_skipped": skipped_black_border_images,
        "black_border_filter": {
            "enabled": cfg.filter_border_black,
            "pixel_threshold": cfg.black_pixel_threshold,
            "max_border_black_ratio": cfg.max_border_black_ratio,
            "analysis_size": cfg.black_check_size,
            "num_skipped_by_split": dict(sorted(skipped_black_border_by_split.items())),
            "examples_preview": skipped_black_border_examples,
        },
        "raw_num_images_by_split": raw_image_counts,
        "raw_num_instances_by_split": raw_instance_counts,
        "normalized_num_images_by_split": dict(sorted(images_written_by_split.items())),
        "normalized_num_instances_by_split": dict(sorted(instances_written_by_split.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "top_50_fine_class_hist": dict(fine_counter.most_common(50)),
    }
    ensure_dir(stats_path.parent)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {sum(len(x['instances']) for x in annotations)} objects", file=sys.stderr)
    if leakage_stats["num_identical_cross_split_groups_removed"]:
        print(
            "  [INFO] removed identical cross-split groups: "
            f"{leakage_stats['num_identical_cross_split_groups_removed']}",
            file=sys.stderr,
        )
    if leakage_stats["num_conflicting_filename_groups_kept"]:
        print(
            "  [WARN] conflicting filename groups kept: "
            f"{leakage_stats['num_conflicting_filename_groups_kept']}",
            file=sys.stderr,
        )
    if dropped_invalid_boxes:
        print(f"  [WARN] invalid boxes dropped: {dropped_invalid_boxes}", file=sys.stderr)


if __name__ == "__main__":
    main()
