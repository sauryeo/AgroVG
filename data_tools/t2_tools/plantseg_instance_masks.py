#!/usr/bin/env python3
"""
Build instance masks for PlantSeg from COCO polygons, with binary-mask fallback.

Why this exists
---------------
PlantSeg ships:
  - RGB images under images/{train,val,test}
  - binary union masks under annotations/{train,val,test}
  - COCO-style split JSONs (annotation_{split}.json) that contain per-instance
    polygons and bboxes
  - Metadata.csv with plant / disease names

The split JSONs are not perfectly clean: each split includes annotations whose
`image_id` does not appear in that split's `images` list. This script follows
the split JSON logic conservatively:
  - keep only annotations whose `image_id` exists in the current split images
  - rasterize the kept polygons into per-image uint16 instance maps
  - if a split image has no usable polygons, fall back to connected components
    from the binary union mask

Outputs
-------
<out_root>/
  instance_maps/
    ps_*.png              uint16 PNG, 0 = background, 1..N = local instance ids
  annotations.jsonl       one line per image with per-instance metadata
  stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label as cc_label


DEFAULT_DATASET_ROOT = Path("data/raw/plantseg")
DEFAULT_OUT_ROOT = Path("data/work/t2_instance_masks/plantseg")
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class Config:
    dataset_root: Path
    out_root: Path
    splits: List[str]
    min_instance_area: int
    min_mask_box_side: int
    overwrite: bool
    max_images: Optional[int]


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Build PlantSeg instance maps from split JSON polygons.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="PlantSeg dataset root.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for generated instance maps.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLIT_NAMES),
        help="Splits to process. Defaults to train val test.",
    )
    parser.add_argument(
        "--min-instance-area",
        type=int,
        default=4,
        help="Drop instances smaller than this many pixels.",
    )
    parser.add_argument(
        "--min-mask-box-side",
        type=int,
        default=2,
        help="Drop instances whose final mask bbox width or height is smaller than this threshold.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()
    return Config(
        dataset_root=args.dataset_root,
        out_root=args.out_root,
        splits=list(args.splits),
        min_instance_area=int(args.min_instance_area),
        min_mask_box_side=int(args.min_mask_box_side),
        overwrite=args.overwrite,
        max_images=args.max_images,
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def slugify(text: str) -> str:
    text = text.strip().lower()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    value = "".join(out)
    while "__" in value:
        value = value.replace("__", "_")
    return value.strip("_")


def canonical_image_id(split: str, stem: str) -> str:
    return f"ps_{split}_{stem}"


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


def read_binary_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return (arr > 0).astype(np.uint8)


def save_uint16_png(path: Path, array: np.ndarray, overwrite: bool) -> None:
    ensure_dir(path.parent)
    if (path.exists() or path.is_symlink()) and not overwrite:
        return
    if path.exists() or path.is_symlink():
        path.unlink()
    Image.fromarray(array.astype(np.uint16), mode="I;16").save(path)


def load_metadata(dataset_root: Path) -> Dict[str, dict]:
    metadata_path = dataset_root / "Metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    index: Dict[str, dict] = {}
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            index[row["Name"]] = row
    return index


def load_split_json(dataset_root: Path, split: str) -> dict:
    json_path = dataset_root / f"annotation_{split}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Split annotation JSON not found: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def polygon_groups_from_annotation(annotation: dict) -> List[List[float]]:
    seg = annotation.get("segmentation", [])
    if isinstance(seg, dict):
        return []
    if not isinstance(seg, list):
        return []
    if not seg:
        return []
    if isinstance(seg[0], (int, float)):
        return [seg]
    return [poly for poly in seg if isinstance(poly, list)]


def rasterize_polygons_to_patch(
    polygons: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Tuple[Optional[np.ndarray], Optional[List[int]]]:
    points_all: List[Tuple[float, float]] = []
    for poly in polygons:
        if len(poly) < 6:
            continue
        for i in range(0, len(poly), 2):
            x = min(max(float(poly[i]), 0.0), float(max(width - 1, 0)))
            y = min(max(float(poly[i + 1]), 0.0), float(max(height - 1, 0)))
            points_all.append((x, y))

    if len(points_all) < 3:
        return None, None

    xs = [p[0] for p in points_all]
    ys = [p[1] for p in points_all]
    x1 = max(0, int(math.floor(min(xs))))
    y1 = max(0, int(math.floor(min(ys))))
    x2 = min(width, int(math.floor(max(xs))) + 1)
    y2 = min(height, int(math.floor(max(ys))) + 1)
    if x2 <= x1 or y2 <= y1:
        return None, None

    patch = Image.new("L", (x2 - x1, y2 - y1), 0)
    draw = ImageDraw.Draw(patch)
    drew_any = False
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = []
        for i in range(0, len(poly), 2):
            x = min(max(float(poly[i]), 0.0), float(max(width - 1, 0))) - x1
            y = min(max(float(poly[i + 1]), 0.0), float(max(height - 1, 0))) - y1
            pts.append((x, y))
        if len(pts) >= 3:
            draw.polygon(pts, outline=1, fill=1)
            drew_any = True
    if not drew_any:
        return None, None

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


def should_keep_region(mask: np.ndarray, min_instance_area: int, min_mask_box_side: int) -> Tuple[bool, Optional[List[int]], int]:
    area = int(mask.sum())
    if area < min_instance_area:
        return False, None, area
    bbox_xyxy = xyxy_exclusive_from_mask(mask)
    if bbox_xyxy is None:
        return False, None, 0
    width = bbox_xyxy[2] - bbox_xyxy[0]
    height = bbox_xyxy[3] - bbox_xyxy[1]
    if width < min_mask_box_side or height < min_mask_box_side:
        return False, bbox_xyxy, area
    return True, bbox_xyxy, area


def fallback_components(binary_mask: np.ndarray, min_instance_area: int, min_mask_box_side: int) -> List[np.ndarray]:
    labeled, num = cc_label(binary_mask.astype(np.uint8))
    regions: List[Tuple[int, np.ndarray]] = []
    for component_id in range(1, int(num) + 1):
        region = labeled == component_id
        keep, _, area = should_keep_region(region, min_instance_area=min_instance_area, min_mask_box_side=min_mask_box_side)
        if keep:
            regions.append((area, region))
    regions.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in regions]


def main() -> None:
    cfg = parse_args()
    metadata_index = load_metadata(cfg.dataset_root)

    out_maps_dir = cfg.out_root / "instance_maps"
    ensure_dir(out_maps_dir)

    records: List[dict] = []
    stats_counter: Counter[str] = Counter()
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    plant_counter: Counter[str] = Counter()

    print("[1/3] Building PlantSeg instance maps...", file=sys.stderr)
    for split in cfg.splits:
        split_json = load_split_json(cfg.dataset_root, split)
        images = list(split_json.get("images", []))
        if cfg.max_images is not None:
            images = images[: cfg.max_images]

        images_by_id = {int(img["id"]): img for img in images}
        annotations_by_image: Dict[int, List[dict]] = defaultdict(list)
        dropped_anns = 0
        for ann in split_json.get("annotations", []):
            image_id = int(ann["image_id"])
            if image_id not in images_by_id:
                dropped_anns += 1
                continue
            annotations_by_image[image_id].append(ann)

        stats_counter[f"{split}_images"] += len(images)
        stats_counter[f"{split}_annotations_dropped_by_missing_image_id"] += dropped_anns
        print(f"  split={split} images={len(images)} kept_annotation_images={len(annotations_by_image)} dropped_anns={dropped_anns}", file=sys.stderr)

        for idx, image_info in enumerate(images, start=1):
            image_id_raw = int(image_info["id"])
            file_name = str(image_info["file_name"])
            stem = Path(file_name).stem
            image_id = canonical_image_id(split, stem)
            width = int(image_info["width"])
            height = int(image_info["height"])

            raw_image_path = cfg.dataset_root / "images" / split / file_name
            raw_mask_path = cfg.dataset_root / "annotations" / split / f"{stem}.png"
            if not raw_image_path.exists():
                raise FileNotFoundError(f"Image file not found: {raw_image_path}")
            if not raw_mask_path.exists():
                raise FileNotFoundError(f"Binary mask file not found: {raw_mask_path}")

            metadata = metadata_index.get(file_name)
            if metadata is None:
                raise KeyError(f"Missing metadata row for {file_name}")

            plant_name = metadata["Plant"].strip()
            disease_name = metadata["Disease"].strip()
            plant_slug = slugify(plant_name)
            disease_slug = slugify(disease_name)
            fine_name = f"{plant_slug}__{disease_slug}"

            binary_mask = read_binary_mask(raw_mask_path)
            local_instance_map = np.zeros((height, width), dtype=np.uint16)
            emitted_instances: List[dict] = []
            overlap_pixels_total = 0
            polygon_instance_count = 0
            fallback_instance_count = 0

            anns = sorted(annotations_by_image.get(image_id_raw, []), key=lambda x: int(x.get("id", 0)))
            if anns:
                stats_counter["images_with_polygons"] += 1
            else:
                stats_counter["images_without_polygons"] += 1

            for ann in anns:
                polygons = polygon_groups_from_annotation(ann)
                mask_patch, mask_bbox_xyxy = rasterize_polygons_to_patch(polygons, width=width, height=height)
                if mask_patch is None or mask_bbox_xyxy is None:
                    stats_counter["invalid_polygon_instances"] += 1
                    continue

                x1, y1, x2, y2 = mask_bbox_xyxy
                patch_view = local_instance_map[y1:y2, x1:x2]
                region = mask_patch & (patch_view == 0)
                overlap_pixels = int(mask_patch.sum() - region.sum())
                if overlap_pixels > 0:
                    overlap_pixels_total += overlap_pixels
                    stats_counter["overlap_pixels"] += overlap_pixels
                    stats_counter["instances_with_overlap"] += 1

                keep, final_mask_bbox_xyxy, final_mask_area = should_keep_region(
                    region,
                    min_instance_area=cfg.min_instance_area,
                    min_mask_box_side=cfg.min_mask_box_side,
                )
                if not keep or final_mask_bbox_xyxy is None:
                    stats_counter["filtered_polygon_instances"] += 1
                    continue
                final_mask_bbox_xyxy = [
                    x1 + int(final_mask_bbox_xyxy[0]),
                    y1 + int(final_mask_bbox_xyxy[1]),
                    x1 + int(final_mask_bbox_xyxy[2]),
                    y1 + int(final_mask_bbox_xyxy[3]),
                ]

                local_instance_id = len(emitted_instances) + 1
                patch_view[region] = np.uint16(local_instance_id)
                polygon_instance_count += 1
                coarse_counter[disease_slug] += 1
                fine_counter[fine_name] += 1
                plant_counter[plant_slug] += 1
                emitted_instances.append(
                    {
                        "object_id": f"{image_id}_obj_{local_instance_id:04d}",
                        "instance_local_id": local_instance_id,
                        "source_instance_id": int(ann.get("id", local_instance_id)),
                        "raw_label_id": int(ann.get("category_id", -1)),
                        "plant_name": plant_name,
                        "plant_slug": plant_slug,
                        "disease_name": disease_name,
                        "class_family_global": "disease",
                        "class_coarse": disease_slug,
                        "class_fine": fine_name,
                        "bbox_xyxy": clip_bbox_xyxy(
                            [
                                int(round(float(ann["bbox"][0]))),
                                int(round(float(ann["bbox"][1]))),
                                int(round(float(ann["bbox"][0] + ann["bbox"][2]))),
                                int(round(float(ann["bbox"][1] + ann["bbox"][3]))),
                            ],
                            width,
                            height,
                        ),
                        "mask_bbox_xyxy": final_mask_bbox_xyxy,
                        "mask_area": final_mask_area,
                        "mask_area_ratio": float(final_mask_area / float(width * height)) if width > 0 and height > 0 else 0.0,
                        "ignore_for_query_generation": False,
                        "generation_mode": "coco_polygon",
                    }
                )

            if not anns:
                fallback_regions = fallback_components(
                    binary_mask,
                    min_instance_area=cfg.min_instance_area,
                    min_mask_box_side=cfg.min_mask_box_side,
                )
                for region in fallback_regions:
                    keep, final_mask_bbox_xyxy, final_mask_area = should_keep_region(
                        region,
                        min_instance_area=cfg.min_instance_area,
                        min_mask_box_side=cfg.min_mask_box_side,
                    )
                    if not keep or final_mask_bbox_xyxy is None:
                        continue
                    local_instance_id = len(emitted_instances) + 1
                    local_instance_map[region] = np.uint16(local_instance_id)
                    fallback_instance_count += 1
                    coarse_counter[disease_slug] += 1
                    fine_counter[fine_name] += 1
                    plant_counter[plant_slug] += 1
                    emitted_instances.append(
                        {
                            "object_id": f"{image_id}_obj_{local_instance_id:04d}",
                            "instance_local_id": local_instance_id,
                            "source_instance_id": local_instance_id,
                            "raw_label_id": -1,
                            "plant_name": plant_name,
                            "plant_slug": plant_slug,
                            "disease_name": disease_name,
                            "class_family_global": "disease",
                            "class_coarse": disease_slug,
                            "class_fine": fine_name,
                            "bbox_xyxy": final_mask_bbox_xyxy,
                            "mask_bbox_xyxy": final_mask_bbox_xyxy,
                            "mask_area": final_mask_area,
                            "mask_area_ratio": float(final_mask_area / float(width * height)) if width > 0 and height > 0 else 0.0,
                            "ignore_for_query_generation": False,
                            "generation_mode": "binary_mask_cc_fallback",
                        }
                    )
                if fallback_instance_count > 0:
                    stats_counter["images_with_fallback_instances"] += 1

            instance_map_path = out_maps_dir / f"{image_id}.png"
            save_uint16_png(instance_map_path, local_instance_map, overwrite=cfg.overwrite)

            num_instances = len(emitted_instances)
            queryable_families = sorted({x["class_coarse"] for x in emitted_instances if not x["ignore_for_query_generation"]})
            records.append(
                {
                    "image_id": image_id,
                    "source": "plantseg",
                    "annotation_type": "instance_mask",
                    "split_source": split,
                    "rgb_file_name": file_name,
                    "mask_relpath": f"instance_maps/{image_id}.png",
                    "width": width,
                    "height": height,
                    "meta": {
                        "raw_image_path": str(raw_image_path),
                        "raw_binary_mask_path": str(raw_mask_path),
                        "raw_annotation_json": str(cfg.dataset_root / f"annotation_{split}.json"),
                        "raw_image_id": image_id_raw,
                        "plant_name": plant_name,
                        "disease_name": disease_name,
                        "polygon_annotations_for_image": len(anns),
                        "polygon_instances_emitted": polygon_instance_count,
                        "fallback_instances_emitted": fallback_instance_count,
                        "overlap_pixels_after_rasterization": overlap_pixels_total,
                        "min_instance_area": cfg.min_instance_area,
                        "min_mask_box_side": cfg.min_mask_box_side,
                        "queryable_families": queryable_families,
                    },
                    "instances": emitted_instances,
                }
            )

            stats_counter["images"] += 1
            stats_counter["instances"] += num_instances
            stats_counter["polygon_instances"] += polygon_instance_count
            stats_counter["fallback_instances"] += fallback_instance_count
            if num_instances == 0:
                stats_counter["images_with_zero_instances"] += 1

            if idx % 250 == 0:
                print(f"    processed {idx}/{len(images)} images in split {split}", file=sys.stderr)

    records.sort(key=lambda x: x["image_id"])
    write_jsonl(cfg.out_root / "annotations.jsonl", records)

    stats = {
        "dataset_name": "PlantSeg",
        "annotation_type": "instance_mask",
        "instance_mask_recipe": {
            "primary_source": "COCO split JSON polygons",
            "split_guard": "keep only annotations whose image_id exists in the current split images list",
            "fallback": "connected components from binary union mask when no usable polygons exist for the image",
            "min_instance_area": cfg.min_instance_area,
            "min_mask_box_side": cfg.min_mask_box_side,
        },
        "num_images": int(stats_counter["images"]),
        "num_instances": int(stats_counter["instances"]),
        "num_polygon_instances": int(stats_counter["polygon_instances"]),
        "num_fallback_instances": int(stats_counter["fallback_instances"]),
        "num_images_with_polygons": int(stats_counter["images_with_polygons"]),
        "num_images_without_polygons": int(stats_counter["images_without_polygons"]),
        "num_images_with_fallback_instances": int(stats_counter["images_with_fallback_instances"]),
        "num_images_with_zero_instances": int(stats_counter["images_with_zero_instances"]),
        "num_invalid_polygon_instances": int(stats_counter["invalid_polygon_instances"]),
        "num_filtered_polygon_instances": int(stats_counter["filtered_polygon_instances"]),
        "num_instances_with_overlap": int(stats_counter["instances_with_overlap"]),
        "num_overlap_pixels": int(stats_counter["overlap_pixels"]),
        "split_hist": {split: int(stats_counter[f"{split}_images"]) for split in cfg.splits},
        "annotations_dropped_by_missing_image_id_hist": {
            split: int(stats_counter[f"{split}_annotations_dropped_by_missing_image_id"]) for split in cfg.splits
        },
        "disease_hist": dict(sorted(coarse_counter.items())),
        "plant_hist": dict(sorted(plant_counter.items())),
        "top_50_fine_hist": dict(fine_counter.most_common(50)),
    }
    with (cfg.out_root / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[2/3] Writing manifests...", file=sys.stderr)
    print("[3/3] Done.", file=sys.stderr)
    print(f"  images written: {stats['num_images']}", file=sys.stderr)
    print(f"  emitted instances: {stats['num_instances']}", file=sys.stderr)


if __name__ == "__main__":
    main()
