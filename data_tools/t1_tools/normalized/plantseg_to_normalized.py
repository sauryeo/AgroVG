#!/usr/bin/env python3
"""
Minimal PlantSeg -> T1 normalized converter.

Goal
----
Produce only the information needed for the T1 benchmark:
  - normalized RGB images
  - one clean annotation manifest with bbox instances
  - one dataset-level stats file

This script intentionally keeps the output simple and aligned with the minimal
T1 schema already used by the other bbox datasets in this workspace.

Expected raw inputs
-------------------
<raw_root>/
  annotation_train.json
  annotation_val.json
  annotation_test.json
  Metadata.csv
  images/
    train/
      *.jpg / *.png ...
    val/
      *.jpg / *.png ...
    test/
      *.jpg / *.png ...

PlantSeg annotation notes
-------------------------
- The split JSON files are COCO-style and store boxes as [x, y, w, h].
- The official `categories` field is empty, but every annotation still carries a
  numeric `category_id`.
- `Metadata.csv` contains the image-level plant / disease label. We reconstruct
  the category-id mapping by majority voting over all images in the dataset.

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
Each valid bbox is mapped to one single label:
  - class_family_global = disease
  - class_coarse        = disease
  - class_fine          = disease

The original plant / disease names from Metadata.csv are still preserved as
auxiliary fields for traceability, but they no longer define the output class.

Usage
-----
python plantseg_to_normalized.py \
  --raw-root data/raw/plantseg \
  --out-root data/normalized/t1/plantseg \
  --transfer symlink \
  --image-format preserve
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

DEFAULT_SPLITS = ["train", "val", "test"]


@dataclass(frozen=True)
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
    splits: List[str]


@dataclass(frozen=True)
class MetadataRow:
    file_name: str
    plant: str
    plant_token: str
    disease: str
    disease_token: str
    disease_index: int
    split_label: str


@dataclass(frozen=True)
class ResolvedLabel:
    raw_label_id: int
    plant: str
    plant_token: str
    disease: str
    disease_token: str
    source: str


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize PlantSeg into a minimal T1 bbox format.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/plantseg"),
        help="Path to PlantSeg root containing annotation_*.json, Metadata.csv, and images/<split>/",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/normalized/t1/plantseg"),
        help="Output directory, e.g. dataset/plantseg/normalized",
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
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs if present.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if required files are missing or annotations are malformed.",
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
        "--splits",
        nargs="+",
        default=DEFAULT_SPLITS,
        help="Splits to process. Defaults to train val test.",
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
        splits=list(args.splits),
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_label_token(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]+", "", text)
    text = re.sub(r"[-\s]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "unspecified"


def safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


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

    if dst.suffix.lower() == src.suffix.lower() and dst.suffix.lower() != ".png":
        materialize_file(src, dst, mode, overwrite=True)
        return

    if dst.suffix.lower() == ".png" and src.suffix.lower() == ".png":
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


def validate_layout(raw_root: Path, splits: Sequence[str], strict: bool) -> None:
    required = [raw_root / "Metadata.csv", raw_root / "images"]
    for split in splits:
        required.append(raw_root / f"annotation_{split}.json")
        required.append(raw_root / "images" / split)

    missing = [str(p) for p in required if not p.exists()]
    if missing and strict:
        raise FileNotFoundError("Missing required PlantSeg paths:\n" + "\n".join(missing))
    if missing:
        print("Warning: some PlantSeg paths are missing and will be skipped:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)


def load_split_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_metadata(raw_root: Path, strict: bool) -> Tuple[Dict[str, MetadataRow], Dict[int, MetadataRow]]:
    metadata_path = raw_root / "Metadata.csv"
    if not metadata_path.exists():
        if strict:
            raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
        return {}, {}

    by_name: Dict[str, MetadataRow] = {}
    by_index: Dict[int, MetadataRow] = {}
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = str(row.get("Name", "")).strip()
            if not file_name:
                continue
            disease_index = safe_int(row.get("Index", 0))
            plant = str(row.get("Plant", "")).strip()
            disease = str(row.get("Disease", "")).strip()
            split_label = str(row.get("Split", "")).strip()
            meta_row = MetadataRow(
                file_name=file_name,
                plant=plant,
                plant_token=normalize_label_token(plant),
                disease=disease,
                disease_token=normalize_label_token(disease),
                disease_index=disease_index,
                split_label=split_label,
            )
            by_name[file_name] = meta_row
            by_index[disease_index] = meta_row
    return by_name, by_index


def build_category_label_map(
    raw_root: Path,
    splits: Sequence[str],
    metadata_by_name: Dict[str, MetadataRow],
    strict: bool,
) -> Tuple[Dict[int, ResolvedLabel], Dict[str, object]]:
    cat_to_plant: Dict[int, Counter[str]] = defaultdict(Counter)
    cat_to_disease: Dict[int, Counter[str]] = defaultdict(Counter)
    images_with_multi_category = 0
    missing_metadata_rows = 0

    for split in splits:
        ann_path = raw_root / f"annotation_{split}.json"
        if not ann_path.exists():
            if strict:
                raise FileNotFoundError(f"Missing annotation file: {ann_path}")
            continue

        data = load_split_json(ann_path)
        cats_by_image: Dict[int, set[int]] = defaultdict(set)
        for ann in data.get("annotations", []):
            cats_by_image[safe_int(ann.get("image_id"))].add(safe_int(ann.get("category_id"), -1))

        for image in data.get("images", []):
            image_id = safe_int(image.get("id"))
            category_ids = cats_by_image.get(image_id, set())
            if not category_ids:
                continue
            if len(category_ids) > 1:
                images_with_multi_category += 1
                if strict:
                    raise ValueError(
                        f"PlantSeg image {image.get('file_name')} in split={split} has multiple category ids: {sorted(category_ids)}"
                    )
            metadata = metadata_by_name.get(str(image.get("file_name", "")))
            if metadata is None:
                missing_metadata_rows += 1
                continue
            for category_id in category_ids:
                cat_to_plant[category_id][metadata.plant] += 1
                cat_to_disease[category_id][metadata.disease] += 1

    category_map: Dict[int, ResolvedLabel] = {}
    category_conflicts: List[int] = []
    for category_id in sorted(cat_to_disease):
        plant_counter = cat_to_plant[category_id]
        disease_counter = cat_to_disease[category_id]
        plant = plant_counter.most_common(1)[0][0]
        disease = disease_counter.most_common(1)[0][0]
        if len(plant_counter) > 1 or len(disease_counter) > 1:
            category_conflicts.append(category_id)
        category_map[category_id] = ResolvedLabel(
            raw_label_id=category_id,
            plant=plant,
            plant_token=normalize_label_token(plant),
            disease=disease,
            disease_token=normalize_label_token(disease),
            source="majority_vote_from_metadata",
        )

    mapping_stats = {
        "num_category_ids": len(category_map),
        "num_category_ids_with_metadata_conflict": len(category_conflicts),
        "category_ids_with_metadata_conflict": category_conflicts,
        "images_with_multi_category_ids": images_with_multi_category,
        "images_missing_metadata_during_mapping": missing_metadata_rows,
    }
    return category_map, mapping_stats


def resolve_label(
    category_id: int,
    image_metadata: Optional[MetadataRow],
    category_map: Dict[int, ResolvedLabel],
    metadata_by_index: Dict[int, MetadataRow],
) -> Tuple[ResolvedLabel, bool]:
    if category_id in category_map:
        return category_map[category_id], False

    if image_metadata is not None:
        return (
            ResolvedLabel(
                raw_label_id=category_id,
                plant=image_metadata.plant,
                plant_token=image_metadata.plant_token,
                disease=image_metadata.disease,
                disease_token=image_metadata.disease_token,
                source="image_metadata_fallback",
            ),
            False,
        )

    if category_id in metadata_by_index:
        row = metadata_by_index[category_id]
        return (
            ResolvedLabel(
                raw_label_id=category_id,
                plant=row.plant,
                plant_token=row.plant_token,
                disease=row.disease,
                disease_token=row.disease_token,
                source="metadata_index_fallback",
            ),
            False,
        )

    return (
        ResolvedLabel(
            raw_label_id=category_id,
            plant="plant unspecified",
            plant_token="plant_unspecified",
            disease=f"raw_{category_id}",
            disease_token=f"raw_{category_id}",
            source="unknown_raw_category_id",
        ),
        True,
    )


def main() -> None:
    cfg = parse_args()
    validate_layout(cfg.raw_root, cfg.splits, cfg.strict)

    metadata_by_name, metadata_by_index = load_metadata(cfg.raw_root, cfg.strict)
    category_map, mapping_stats = build_category_label_map(
        raw_root=cfg.raw_root,
        splits=cfg.splits,
        metadata_by_name=metadata_by_name,
        strict=cfg.strict,
    )

    images_dir = cfg.out_root / "images"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    for p in [images_dir, annotations_path.parent]:
        ensure_dir(p)

    if annotations_path.exists() and not cfg.overwrite:
        raise FileExistsError(f"Output already exists: {annotations_path}. Pass --overwrite to rebuild.")

    annotations: List[dict] = []
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()

    missing_images = 0
    missing_metadata_rows = 0
    dropped_invalid_boxes = 0
    dropped_small_boxes = 0
    unresolved_category_instances = 0
    empty_images = 0

    processed_images = 0
    print("[1/4] PlantSeg category mapping summary...", file=sys.stderr)
    print(
        f"  recovered {mapping_stats['num_category_ids']} category ids"
        f" ({mapping_stats['num_category_ids_with_metadata_conflict']} with metadata conflicts)",
        file=sys.stderr,
    )

    print("[2/4] Normalizing split annotations...", file=sys.stderr)
    stop_early = False
    for split in cfg.splits:
        ann_path = cfg.raw_root / f"annotation_{split}.json"
        image_root = cfg.raw_root / "images" / split
        if not ann_path.exists() or not image_root.exists():
            if cfg.strict:
                raise FileNotFoundError(f"Missing split resources for split={split}: {ann_path} / {image_root}")
            continue

        data = load_split_json(ann_path)
        anns_by_image: Dict[int, List[dict]] = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_image[safe_int(ann.get("image_id"))].append(ann)

        images = sorted(data.get("images", []), key=lambda x: str(x.get("file_name", "")))
        for image_info in images:
            if cfg.max_images is not None and processed_images >= cfg.max_images:
                stop_early = True
                break

            file_name = str(image_info.get("file_name", ""))
            raw_image_id = safe_int(image_info.get("id"))
            stem = Path(file_name).stem
            image_path = image_root / file_name
            image_metadata = metadata_by_name.get(file_name)
            if image_metadata is None:
                missing_metadata_rows += 1

            if not image_path.exists():
                missing_images += 1
                if cfg.strict:
                    raise FileNotFoundError(f"Missing PlantSeg image file: {image_path}")
                continue

            image_id = f"ps_{split}_{stem}"
            out_image_name = (
                f"{image_id}.png" if cfg.image_format == "png" else f"{image_id}{image_path.suffix.lower()}"
            )
            out_image_path = images_dir / out_image_name
            materialize_or_convert_image(
                src=image_path,
                dst=out_image_path,
                mode=cfg.transfer,
                overwrite=cfg.overwrite,
            )

            with Image.open(image_path) as img:
                width, height = img.size

            instances: List[dict] = []
            raw_annotations = sorted(
                anns_by_image.get(raw_image_id, []),
                key=lambda ann: (safe_int(ann.get("id")), safe_int(ann.get("category_id"), -1)),
            )
            for local_idx, ann in enumerate(raw_annotations, start=1):
                raw_bbox = ann.get("bbox")
                if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
                    dropped_invalid_boxes += 1
                    if cfg.strict:
                        raise ValueError(f"Invalid bbox for image={file_name}, ann_id={ann.get('id')}: {raw_bbox}")
                    continue

                x, y, w, h = [float(v) for v in raw_bbox]
                bbox_xyxy = [
                    math.floor(x),
                    math.floor(y),
                    math.ceil(x + w),
                    math.ceil(y + h),
                ]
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

                raw_label_id = safe_int(ann.get("category_id"), -1)
                label, unresolved = resolve_label(
                    category_id=raw_label_id,
                    image_metadata=image_metadata,
                    category_map=category_map,
                    metadata_by_index=metadata_by_index,
                )
                ignore_for_query_generation = unresolved
                if unresolved:
                    unresolved_category_instances += 1

                instances.append(
                    {
                        "object_id": f"{image_id}_obj_{local_idx:04d}",
                        "class_family_global": "disease",
                        "class_coarse": "disease",
                        "class_fine": "disease",
                        "bbox_xyxy": bbox_xyxy,
                        "ignore_for_query_generation": ignore_for_query_generation,
                        "stem_xy": centroid_from_bbox_xyxy(bbox_xyxy),
                        "raw_label_id": label.raw_label_id,
                        "original_plant_label": label.plant_token,
                        "original_disease_label": label.disease_token,
                    }
                )
                coarse_counter["disease"] += 1
                fine_counter["disease"] += 1

            num_instances = len(instances)
            num_queryable = sum(1 for ins in instances if not ins["ignore_for_query_generation"])
            if num_instances == 0:
                empty_images += 1

            queryable_families = sorted(
                {ins["class_family_global"] for ins in instances if not ins["ignore_for_query_generation"]}
            )
            split_counter[split] += 1

            annotation_record = {
                "image_id": image_id,
                "source": "plantseg",
                "sensor_type": "ground_close",
                "scene_family": "plant_disease",
                "task_candidates": ["T1"],
                "annotation_type": "bbox",
                "rgb_relpath": f"images/{out_image_name}",
                "width": width,
                "height": height,
                "group_id": image_id,
                "split_source": split,
                "meta": {
                    "raw_stem": stem,
                    "raw_file_name": file_name,
                    "raw_image_id": raw_image_id,
                    "raw_annotation_json": ann_path.name,
                    "metadata_index": image_metadata.disease_index if image_metadata else None,
                    "metadata_plant": image_metadata.plant_token if image_metadata else "",
                    "metadata_disease": image_metadata.disease_token if image_metadata else "",
                    "metadata_split": image_metadata.split_label if image_metadata else "",
                    "num_instances": num_instances,
                    "num_queryable_instances": num_queryable,
                    "queryable_families": queryable_families,
                    "query_capabilities": {
                        "can_single": num_queryable >= 1,
                        "can_multi": num_queryable >= 2,
                        "can_empty": True,
                    },
                },
                "instances": instances,
            }
            annotations.append(annotation_record)
            processed_images += 1

            if processed_images % 500 == 0:
                print(f"  processed {processed_images} images", file=sys.stderr)

        if stop_early:
            break

    print("[3/4] Writing normalized manifests...", file=sys.stderr)
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "PlantSeg",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "label_mapping": (
            "All valid boxes are mapped to one single 'disease' label. Metadata.csv is still used to "
            "recover the original plant / disease names for traceability because the official COCO "
            "categories[] field is empty."
        ),
        "geometry_policy": "COCO bbox [x, y, w, h] converted to [x1, y1, x2, y2] with floor/ceil + image clipping",
        "output_files": {
            "images_dir": "images/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "processed_splits": list(cfg.splits),
        "num_images": len(annotations),
        "num_instances": sum(len(x["instances"]) for x in annotations),
        "num_queryable_instances": sum(x["meta"]["num_queryable_instances"] for x in annotations),
        "num_empty_images": empty_images,
        "num_missing_images_skipped": missing_images,
        "num_missing_metadata_rows": missing_metadata_rows,
        "num_invalid_boxes_dropped": dropped_invalid_boxes,
        "num_small_boxes_dropped": dropped_small_boxes,
        "num_unresolved_category_instances": unresolved_category_instances,
        "split_hist": dict(sorted(split_counter.items())),
        "coarse_class_hist": dict(sorted(coarse_counter.items())),
        "fine_class_hist": dict(sorted(fine_counter.items())),
        "category_mapping_summary": mapping_stats,
        "category_id_to_label": {
            str(category_id): {
                "plant": label.plant,
                "plant_token": label.plant_token,
                "disease": label.disease,
                "disease_token": label.disease_token,
                "source": label.source,
            }
            for category_id, label in sorted(category_map.items())
        },
    }
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {len(annotations)}", file=sys.stderr)
    print(f"  annotations:    {sum(len(x['instances']) for x in annotations)} objects", file=sys.stderr)
    print(f"  output:         {cfg.out_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
