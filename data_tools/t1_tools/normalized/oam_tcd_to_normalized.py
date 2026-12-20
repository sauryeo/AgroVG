#!/usr/bin/env python3
"""
Minimal OAM-TCD -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

Expected raw inputs
-------------------
<raw_root>/
  images/
    *.tif
  masks/
    *.png
  train.json
  test.json
  train_meta.json     # optional JSONL metadata
  test_meta.json      # optional JSONL metadata

Label policy
------------
OAM-TCD provides two COCO categories:
  - tree
  - canopy

For T1, this converter keeps only `tree` instances as queryable objects and
drops `canopy` annotations by default because canopy polygons are often very
large support regions rather than clean grounding targets.

Image filtering
---------------
Some tiles contain large border-connected invalid regions caused by black
padding or constant-value fill regions. This converter measures the ratio of
border-connected invalid pixels and skips such images before writing the
normalized release.

Small-object filtering
----------------------
Instances whose final bbox width or height is smaller than `--min-box-side`
are dropped from the output labels. The default is 36 so OAM-TCD follows the
same minimum box-side cleanup used for CropAndWeed.

Output
------
<out_root>/
  images/
  annotations.jsonl
  stats.json

Usage
-----
python oam_tcd_to_normalized.py \
  --raw-root data/raw/OAM-TCD \
  --out-root data/normalized/t1/oam_tcd \
  --transfer symlink \
  --image-format png \
  --max-invalid-border-ratio 0.15 \
  --fill-values 240 \
  --min-box-side 36
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2


VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SPLITS = ("train", "test")
KEEP_CATEGORY_NAME = "tree"
DROP_CATEGORY_NAME = "canopy"


@dataclass
class Config:
    raw_root: Path
    out_root: Path
    transfer: str
    image_format: str
    overwrite: bool
    strict: bool
    max_images: Optional[int]
    min_box_side: int
    filter_invalid_region: bool
    black_pixel_threshold: int
    fill_values: List[int]
    fill_tolerance: int
    max_invalid_border_ratio: float
    invalid_check_size: int


@dataclass
class ImageEntry:
    split: str
    image_id_local: int
    file_name: str
    width: int
    height: int
    license_id: Optional[int]
    src_path: Path
    annotations_raw: List[dict]
    meta_extra: Dict[str, object]

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem

    @property
    def ext(self) -> str:
        suffix = Path(self.file_name).suffix.lower()
        return suffix if suffix in VALID_IMAGE_SUFFIXES else ".tif"

    @property
    def global_image_id(self) -> str:
        return f"oam_tcd_{self.split}_{self.stem}"

    @property
    def source_group(self) -> str:
        oam_id = str(self.meta_extra.get("oam_id", "")).strip()
        if oam_id:
            return f"oam_{oam_id}"
        if "_" in self.stem:
            return f"oam_{self.stem.rsplit('_', 1)[0]}"
        return f"oam_{self.stem}"


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize OAM-TCD into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/OAM-TCD"),
        help="Path to OAM-TCD root containing images/, train.json, test.json, and optional *_meta.json.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/oam_tcd"),
        help="Output directory, e.g. normalized/oam_tcd",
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
        "--min-box-side",
        type=int,
        default=36,
        help="Drop instances whose final bbox width or height is smaller than this threshold.",
    )
    parser.set_defaults(filter_invalid_region=True)
    parser.add_argument(
        "--filter-invalid-region",
        dest="filter_invalid_region",
        action="store_true",
        help="Enable filtering images with large border-connected invalid regions.",
    )
    parser.add_argument(
        "--no-filter-invalid-region",
        dest="filter_invalid_region",
        action="store_false",
        help="Disable invalid-region filtering and keep all images regardless of black/fill area.",
    )
    parser.add_argument(
        "--black-pixel-threshold",
        type=int,
        default=4,
        help="Treat a pixel as black when all channels are <= this value.",
    )
    parser.add_argument(
        "--fill-values",
        type=int,
        nargs="+",
        default=[240],
        help="Constant fill pixel values to treat as invalid when border-connected.",
    )
    parser.add_argument(
        "--fill-tolerance",
        type=int,
        default=2,
        help="Tolerance around each fill value for invalid-region matching.",
    )
    parser.add_argument(
        "--max-invalid-border-ratio",
        type=float,
        default=0.15,
        help="Skip an image when its border-connected invalid-region ratio exceeds this value.",
    )
    parser.add_argument(
        "--invalid-check-size",
        type=int,
        default=256,
        help="Resize the longest image side to this size before invalid-region analysis. Use 0 to disable resizing.",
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
        min_box_side=args.min_box_side,
        filter_invalid_region=args.filter_invalid_region,
        black_pixel_threshold=args.black_pixel_threshold,
        fill_values=list(args.fill_values),
        fill_tolerance=args.fill_tolerance,
        max_invalid_border_ratio=args.max_invalid_border_ratio,
        invalid_check_size=args.invalid_check_size,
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

    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {src}")
    if not cv2.imwrite(str(dst), image):
        raise RuntimeError(f"Failed to write converted image: {dst}")


def split_json_path(raw_root: Path, split: str) -> Path:
    return raw_root / f"{split}.json"


def split_meta_path(raw_root: Path, split: str) -> Path:
    return raw_root / f"{split}_meta.json"


def image_dir_path(raw_root: Path) -> Path:
    return raw_root / "images"


def read_meta_jsonl(path: Path) -> Dict[int, dict]:
    if not path.exists():
        return {}
    out: Dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL in {path} line {line_no}: {exc}") from exc
            image_id = int(item["image_id"])
            out[image_id] = item
    return out


def load_split_entries(cfg: Config, split: str) -> Tuple[List[ImageEntry], dict]:
    ann_path = split_json_path(cfg.raw_root, split)
    meta_path = split_meta_path(cfg.raw_root, split)
    img_dir = image_dir_path(cfg.raw_root)
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {ann_path}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {img_dir}")

    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {int(x["id"]): str(x["name"]) for x in data.get("categories", [])}
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    meta_by_image_id = read_meta_jsonl(meta_path)

    anns_by_image: Dict[int, List[dict]] = defaultdict(list)
    raw_category_counts: Counter[str] = Counter()
    for ann in annotations:
        image_id = int(ann["image_id"])
        anns_by_image[image_id].append(ann)
        raw_category_counts[categories.get(int(ann["category_id"]), f"raw_{ann['category_id']}")] += 1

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
        image_id_local = int(image["id"])
        entries.append(
            ImageEntry(
                split=split,
                image_id_local=image_id_local,
                file_name=file_name,
                width=int(image["width"]),
                height=int(image["height"]),
                license_id=int(image["license"]) if image.get("license") is not None else None,
                src_path=src_path,
                annotations_raw=anns_by_image.get(image_id_local, []),
                meta_extra=meta_by_image_id.get(image_id_local, {}),
            )
        )

    split_stats = {
        "num_images": len(entries),
        "num_annotations": len(annotations),
        "category_hist": dict(sorted(raw_category_counts.items())),
    }
    return entries, split_stats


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


def invalid_mask_for_image(
    image_bgr,
    black_threshold: int,
    fill_values: Sequence[int],
    fill_tolerance: int,
):
    invalid_mask = (image_bgr <= black_threshold).all(axis=2)
    if fill_values:
        image_int = image_bgr.astype("int16", copy=False)
        for fill_value in fill_values:
            invalid_mask |= (abs(image_int - int(fill_value)) <= fill_tolerance).all(axis=2)
    return invalid_mask


def border_connected_invalid_ratio(
    src_path: Path,
    black_threshold: int,
    fill_values: Sequence[int],
    fill_tolerance: int,
    analysis_size: int,
) -> float:
    image = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image for invalid-region analysis: {src_path}")

    height, width = image.shape[:2]
    if analysis_size > 0:
        longest_side = max(height, width)
        if longest_side > analysis_size:
            scale = analysis_size / float(longest_side)
            resized = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            image = cv2.resize(image, resized, interpolation=cv2.INTER_AREA)
            height, width = image.shape[:2]

    invalid_mask = invalid_mask_for_image(image, black_threshold, fill_values, fill_tolerance)
    total = width * height
    if total <= 0:
        return 1.0
    if not invalid_mask.any():
        return 0.0

    visited = bytearray(total)
    queue: deque[int] = deque()

    def enqueue(index: int) -> None:
        if invalid_mask[index // width, index % width] and not visited[index]:
            visited[index] = 1
            queue.append(index)

    for x in range(width):
        enqueue(x)
        enqueue((height - 1) * width + x)
    for y in range(1, height - 1):
        enqueue(y * width)
        enqueue(y * width + (width - 1))

    connected_invalid_pixels = 0
    while queue:
        index = queue.popleft()
        connected_invalid_pixels += 1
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

    return connected_invalid_pixels / float(total)


def should_skip_for_invalid_region(entry: ImageEntry, cfg: Config) -> Tuple[bool, float]:
    ratio = border_connected_invalid_ratio(
        src_path=entry.src_path,
        black_threshold=cfg.black_pixel_threshold,
        fill_values=cfg.fill_values,
        fill_tolerance=cfg.fill_tolerance,
        analysis_size=cfg.invalid_check_size,
    )
    return ratio > cfg.max_invalid_border_ratio, ratio


def output_image_name(entry: ImageEntry, image_format: str) -> str:
    suffix = ".png" if image_format == "png" else entry.ext
    return f"{entry.global_image_id}{suffix}"


def build_instance(
    image_id: str,
    local_idx: int,
    ann: dict,
    width: int,
    height: int,
    min_box_side: int,
) -> Tuple[Optional[dict], Optional[str]]:
    bbox = ann.get("bbox", [])
    if bbox is None or len(bbox) != 4:
        return None, "invalid_bbox"

    x, y, w, h = [float(v) for v in bbox]
    if w <= 0 or h <= 0:
        return None, "invalid_bbox"

    x1 = int(round(x))
    y1 = int(round(y))
    x2 = int(round(x + w))
    y2 = int(round(y + h))
    bbox_xyxy = clip_bbox_xyxy([x1, y1, x2, y2], width, height)
    if bbox_xyxy is None:
        return None, "invalid_bbox"

    bbox_w = bbox_xyxy[2] - bbox_xyxy[0]
    bbox_h = bbox_xyxy[3] - bbox_xyxy[1]
    if bbox_w < min_box_side or bbox_h < min_box_side:
        return None, "small_bbox"

    raw_category_id = int(ann.get("category_id", -1))
    raw_annotation_id = int(ann.get("id", local_idx))
    return {
        "object_id": f"{image_id}_obj_{local_idx:04d}",
        "class_family_global": KEEP_CATEGORY_NAME,
        "class_coarse": KEEP_CATEGORY_NAME,
        "class_fine": KEEP_CATEGORY_NAME,
        "bbox_xyxy": bbox_xyxy,
        "ignore_for_query_generation": False,
        "stem_xy": centroid_from_bbox_xyxy(bbox_xyxy),
        "raw_label_id": raw_category_id,
        "raw_annotation_id": raw_annotation_id,
        "raw_bbox_xywh": [x1, y1, int(round(w)), int(round(h))],
    }, None


def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    ensure_dir(images_dir)

    print("[1/4] Loading OAM-TCD split files...", file=sys.stderr)
    all_entries: List[ImageEntry] = []
    raw_image_counts: Dict[str, int] = {}
    raw_annotation_counts: Dict[str, int] = {}
    raw_tree_counts: Dict[str, int] = {}
    raw_canopy_counts: Dict[str, int] = {}
    for split in DEFAULT_SPLITS:
        split_entries, split_stats = load_split_entries(cfg, split)
        if cfg.max_images is not None:
            remaining = max(0, cfg.max_images - len(all_entries))
            split_entries = split_entries[:remaining]
        all_entries.extend(split_entries)
        raw_image_counts[split] = split_stats["num_images"] if cfg.max_images is None else len(split_entries)
        raw_annotation_counts[split] = split_stats["num_annotations"]
        raw_tree_counts[split] = int(split_stats["category_hist"].get(KEEP_CATEGORY_NAME, 0))
        raw_canopy_counts[split] = int(split_stats["category_hist"].get(DROP_CATEGORY_NAME, 0))
        print(
            f"  {split}: {len(split_entries)} images, "
            f"{raw_tree_counts[split]} tree anns, {raw_canopy_counts[split]} canopy anns",
            file=sys.stderr,
        )
        if cfg.max_images is not None and len(all_entries) >= cfg.max_images:
            break

    print(f"[2/4] Loaded {len(all_entries)} image entries.", file=sys.stderr)

    print("[3/4] Writing normalized records...", file=sys.stderr)
    annotations: List[dict] = []
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    images_written_by_split: Counter[str] = Counter()
    instances_written_by_split: Counter[str] = Counter()
    empty_images_by_split: Counter[str] = Counter()
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    dropped_canopy_annotations = 0
    skipped_invalid_region_images = 0
    skipped_invalid_region_by_split: Counter[str] = Counter()
    skipped_invalid_region_examples: List[dict] = []
    missing_images: List[str] = []
    unreadable_images_skipped = 0
    unreadable_images_by_split: Counter[str] = Counter()
    unreadable_image_examples: List[dict] = []

    for idx, entry in enumerate(all_entries, start=1):
        if not entry.src_path.exists():
            msg = f"Missing raw image for {entry.file_name}"
            if cfg.strict:
                raise FileNotFoundError(msg)
            missing_images.append(entry.file_name)
            continue

        if cfg.filter_invalid_region:
            try:
                should_skip, invalid_ratio = should_skip_for_invalid_region(entry, cfg)
            except RuntimeError as exc:
                if cfg.strict:
                    raise
                unreadable_images_skipped += 1
                unreadable_images_by_split[entry.split] += 1
                if len(unreadable_image_examples) < 20:
                    unreadable_image_examples.append(
                        {
                            "image_id": entry.global_image_id,
                            "file_name": entry.file_name,
                            "split": entry.split,
                            "stage": "invalid_region_analysis",
                            "error": str(exc),
                        }
                    )
                continue
            if should_skip:
                skipped_invalid_region_images += 1
                skipped_invalid_region_by_split[entry.split] += 1
                if len(skipped_invalid_region_examples) < 20:
                    skipped_invalid_region_examples.append(
                        {
                            "image_id": entry.global_image_id,
                            "file_name": entry.file_name,
                            "split": entry.split,
                            "invalid_border_ratio": round(invalid_ratio, 6),
                        }
                    )
                continue

        image_id = entry.global_image_id
        out_name = output_image_name(entry, cfg.image_format)
        out_path = images_dir / out_name
        try:
            if cfg.image_format == "png":
                materialize_or_convert_image(entry.src_path, out_path, cfg.transfer, overwrite=cfg.overwrite)
            else:
                materialize_file(entry.src_path, out_path, cfg.transfer, overwrite=cfg.overwrite)
        except RuntimeError as exc:
            if cfg.strict:
                raise
            unreadable_images_skipped += 1
            unreadable_images_by_split[entry.split] += 1
            if len(unreadable_image_examples) < 20:
                unreadable_image_examples.append(
                    {
                        "image_id": entry.global_image_id,
                        "file_name": entry.file_name,
                        "split": entry.split,
                        "stage": "materialize_or_convert",
                        "error": str(exc),
                    }
                )
            continue

        width = entry.width
        height = entry.height
        instances: List[dict] = []
        queryable_families: Counter[str] = Counter()

        for local_idx, ann in enumerate(entry.annotations_raw, start=1):
            raw_category_id = int(ann.get("category_id", -1))
            if raw_category_id == 1:
                dropped_canopy_annotations += 1
                continue
            if raw_category_id != 2:
                continue

            instance, drop_reason = build_instance(
                image_id=image_id,
                local_idx=local_idx,
                ann=ann,
                width=width,
                height=height,
                min_box_side=cfg.min_box_side,
            )
            if instance is None:
                if drop_reason == "small_bbox":
                    dropped_small_boxes += 1
                else:
                    dropped_invalid_boxes += 1
                continue
            instances.append(instance)
            coarse_counter[instance["class_coarse"]] += 1
            fine_counter[instance["class_fine"]] += 1
            queryable_families[instance["class_family_global"]] += 1

        num_instances = len(instances)
        num_queryable = num_instances
        if num_instances == 0:
            empty_images_by_split[entry.split] += 1

        meta_extra = entry.meta_extra
        annotation_record = {
            "image_id": image_id,
            "source": "oam_tcd",
            "sensor_type": "aerial",
            "scene_family": "forest_tree_cover",
            "task_candidates": ["T1"],
            "annotation_type": "bbox",
            "rgb_relpath": f"images/{out_name}",
            "width": width,
            "height": height,
            "group_id": entry.source_group,
            "split_source": entry.split,
            "meta": {
                "raw_file_name": entry.file_name,
                "raw_split": entry.split,
                "raw_image_id": entry.image_id_local,
                "raw_oam_id": meta_extra.get("oam_id"),
                "license_id": entry.license_id,
                "validation_fold": meta_extra.get("validation_fold"),
                "biome_name": meta_extra.get("biome_name"),
                "lat": meta_extra.get("lat"),
                "lon": meta_extra.get("lon"),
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

        if idx % 250 == 0:
            print(f"  processed {idx}/{len(all_entries)} images", file=sys.stderr)

    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "OAM-TCD",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": "Only COCO category 'tree' is kept as queryable T1 instances; 'canopy' annotations are dropped.",
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_empty_images": sum(1 for x in annotations if x["meta"]["num_instances"] == 0),
        "num_missing_images_skipped": len(missing_images),
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_small_boxes_dropped": dropped_small_boxes,
        "num_canopy_annotations_dropped": dropped_canopy_annotations,
        "num_invalid_region_images_skipped": skipped_invalid_region_images,
        "num_unreadable_images_skipped": unreadable_images_skipped,
        "invalid_region_filter": {
            "enabled": cfg.filter_invalid_region,
            "black_pixel_threshold": cfg.black_pixel_threshold,
            "fill_values": cfg.fill_values,
            "fill_tolerance": cfg.fill_tolerance,
            "max_invalid_border_ratio": cfg.max_invalid_border_ratio,
            "analysis_size": cfg.invalid_check_size,
            "num_skipped_by_split": dict(sorted(skipped_invalid_region_by_split.items())),
            "examples_preview": skipped_invalid_region_examples,
        },
        "unreadable_images": {
            "num_skipped_by_split": dict(sorted(unreadable_images_by_split.items())),
            "examples_preview": unreadable_image_examples,
        },
        "box_filter": {
            "min_box_side": cfg.min_box_side,
        },
        "raw_num_images_by_split": raw_image_counts,
        "raw_num_annotations_by_split": raw_annotation_counts,
        "raw_num_tree_annotations_by_split": raw_tree_counts,
        "raw_num_canopy_annotations_by_split": raw_canopy_counts,
        "normalized_num_images_by_split": dict(sorted(images_written_by_split.items())),
        "normalized_num_instances_by_split": dict(sorted(instances_written_by_split.items())),
        "normalized_num_empty_images_by_split": dict(sorted(empty_images_by_split.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "top_50_fine_class_hist": dict(fine_counter.most_common(50)),
    }
    ensure_dir(stats_path.parent)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {sum(len(x['instances']) for x in annotations)} objects", file=sys.stderr)
    if cfg.filter_invalid_region:
        print(
            "  skipped "
            f"{skipped_invalid_region_images} images with excessive border-connected invalid area",
            file=sys.stderr,
        )
    if dropped_small_boxes:
        print(f"  dropped {dropped_small_boxes} small boxes (min_box_side={cfg.min_box_side})", file=sys.stderr)
    if dropped_canopy_annotations:
        print(f"  dropped {dropped_canopy_annotations} canopy annotations", file=sys.stderr)
    if missing_images:
        print(f"  [WARN] missing images skipped: {len(missing_images)}", file=sys.stderr)
    if unreadable_images_skipped:
        print(f"  [WARN] unreadable images skipped: {unreadable_images_skipped}", file=sys.stderr)
    if dropped_invalid_boxes:
        print(f"  [WARN] invalid boxes dropped: {dropped_invalid_boxes}", file=sys.stderr)


if __name__ == "__main__":
    main()
