#!/usr/bin/env python3
"""
Build pseudo instance masks for the ACFR apples subset.

Why this exists
---------------
The apples subset ships:
  - RGB images
  - per-image binary apple segmentation masks
  - circle annotations (center x/y + radius)
  - official split files under sets/

There is no native per-instance mask. This script follows the dataset logic
conservatively:
  - use the binary segmentation as the foreground domain when available
  - use circle centers as instance seeds
  - split touching foreground with marker-based watershed
  - if a foreground component has no seed, keep it as a connected-component
    fallback instance
  - if a mask is empty but circle annotations exist, fall back to a union of
    annotation disks and split that union with the same seeded watershed

Outputs
-------
<out_root>/
  instance_maps/
    acfr_apple_*.png      uint16 PNG, 0 = background, 1..N = local instance ids
  annotations.jsonl       one line per image with per-instance metadata
  stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label as cc_label
from skimage.segmentation import watershed


DEFAULT_DATASET_ROOT = Path("data/raw/acfr-fruit-dataset/apples")
DEFAULT_OUT_ROOT = Path("data/work/t2_instance_masks/acfr")
PRIMARY_SPLITS = ("train", "val", "test")


@dataclass
class CircleAnnotation:
    raw_item_id: int
    center_x: float
    center_y: float
    radius: float
    raw_label_id: int


@dataclass
class Config:
    dataset_root: Path
    out_root: Path
    min_instance_area: int
    min_mask_box_side: int
    overwrite: bool
    max_images: Optional[int]


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Build ACFR apples pseudo instance masks.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--min-instance-area",
        type=int,
        default=8,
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


def save_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_uint16_png(path: Path, array: np.ndarray, overwrite: bool) -> None:
    ensure_dir(path.parent)
    if (path.exists() or path.is_symlink()) and not overwrite:
        return
    if path.exists() or path.is_symlink():
        path.unlink()
    Image.fromarray(array.astype(np.uint16), mode="I;16").save(path)


def canonical_image_id(stem: str) -> str:
    return f"acfr_apple_{stem}"


def xyxy_exclusive_from_mask(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def read_binary_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def load_split_index(dataset_root: Path) -> Dict[str, str]:
    split_index: Dict[str, str] = {}
    for split in PRIMARY_SPLITS:
        split_path = dataset_root / "sets" / f"{split}.txt"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")
        for line in split_path.read_text(encoding="utf-8").splitlines():
            stem = line.strip()
            if not stem:
                continue
            split_index[stem] = split
    return split_index


def load_membership_flags(dataset_root: Path) -> Dict[str, Dict[str, bool]]:
    membership: Dict[str, Dict[str, bool]] = {}
    for split_name in ("train", "val", "test", "train_val", "all"):
        split_path = dataset_root / "sets" / f"{split_name}.txt"
        if not split_path.exists():
            continue
        for line in split_path.read_text(encoding="utf-8").splitlines():
            stem = line.strip()
            if not stem:
                continue
            membership.setdefault(stem, {})[split_name] = True
    return membership


def load_circles(csv_path: Path) -> List[CircleAnnotation]:
    circles: List[CircleAnnotation] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                circles.append(
                    CircleAnnotation(
                        raw_item_id=int(float(row["#item"])),
                        center_x=float(row["c-x"]),
                        center_y=float(row["c-y"]),
                        radius=max(0.0, float(row["radius"])),
                        raw_label_id=int(float(row["label"])),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
    return circles


def build_circle_union_domain(height: int, width: int, circles: Sequence[CircleAnnotation]) -> np.ndarray:
    if not circles:
        return np.zeros((height, width), dtype=bool)
    yy, xx = np.ogrid[:height, :width]
    domain = np.zeros((height, width), dtype=bool)
    for circle in circles:
        if circle.radius <= 0:
            continue
        domain |= ((xx - circle.center_x) ** 2 + (yy - circle.center_y) ** 2) <= float(circle.radius ** 2)
    return domain


def find_seed(
    domain: np.ndarray,
    circle: CircleAnnotation,
    occupied: np.ndarray,
) -> Tuple[Optional[Tuple[int, int]], str]:
    height, width = domain.shape
    px = int(round(circle.center_x))
    py = int(round(circle.center_y))
    px = max(0, min(px, width - 1))
    py = max(0, min(py, height - 1))

    if domain[py, px] and not occupied[py, px]:
        return (px, py), "circle_center"

    local_radius = max(8, int(math.ceil(circle.radius)) + 2)
    x1 = max(0, px - local_radius)
    x2 = min(width, px + local_radius + 1)
    y1 = max(0, py - local_radius)
    y2 = min(height, py + local_radius + 1)
    local_domain = domain[y1:y2, x1:x2] & (~occupied[y1:y2, x1:x2])
    if local_domain.any():
        ys, xs = np.nonzero(local_domain)
        xs = xs + x1
        ys = ys + y1
        dist2 = (xs - circle.center_x) ** 2 + (ys - circle.center_y) ** 2
        best = int(np.argmin(dist2))
        return (int(xs[best]), int(ys[best])), "projected_local"

    global_domain = domain & (~occupied)
    if global_domain.any():
        ys, xs = np.nonzero(global_domain)
        dist2 = (xs - circle.center_x) ** 2 + (ys - circle.center_y) ** 2
        best = int(np.argmin(dist2))
        return (int(xs[best]), int(ys[best])), "projected_global"

    return None, "missing"


def should_keep_region(mask: np.ndarray, min_instance_area: int, min_mask_box_side: int) -> Tuple[bool, Optional[List[int]], int]:
    area = int(mask.sum())
    if area < min_instance_area:
        return False, None, area
    bbox = xyxy_exclusive_from_mask(mask)
    if bbox is None:
        return False, None, area
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    if width < min_mask_box_side or height < min_mask_box_side:
        return False, None, area
    return True, bbox, area


def emit_instance(
    result_map: np.ndarray,
    local_id: int,
    mask: np.ndarray,
    image_id: str,
    generation_mode: str,
    raw_label_id: int,
    cfg: Config,
    circle: Optional[CircleAnnotation],
    marker_seed_xy: Optional[Tuple[int, int]],
    emitted_instances: List[dict],
    stats_counter: Counter[str],
) -> int:
    keep, bbox, area = should_keep_region(mask, cfg.min_instance_area, cfg.min_mask_box_side)
    if not keep or bbox is None:
        stats_counter["filtered_instances"] += 1
        return local_id

    result_map[mask] = local_id
    payload = {
        "object_id": f"{image_id}_inst_{local_id}",
        "instance_local_id": local_id,
        "source_instance_id": int(circle.raw_item_id) if circle is not None else local_id,
        "class_family_global": "fruit",
        "class_coarse": "apple",
        "class_fine": "apple",
        "bbox_xyxy": bbox,
        "mask_bbox_xyxy": bbox,
        "mask_area": area,
        "mask_area_ratio": float(area / float(result_map.shape[0] * result_map.shape[1])),
        "ignore_for_query_generation": False,
        "raw_label_id": int(raw_label_id),
        "circle_center_xy": [float(circle.center_x), float(circle.center_y)] if circle is not None else None,
        "circle_radius": float(circle.radius) if circle is not None else None,
        "marker_seed_xy": [int(marker_seed_xy[0]), int(marker_seed_xy[1])] if marker_seed_xy is not None else None,
        "generation_mode": generation_mode,
    }
    emitted_instances.append(payload)
    stats_counter["instances"] += 1
    stats_counter[f"instances_{generation_mode}"] += 1
    return local_id + 1


def build_instance_map_for_image(
    foreground_domain: np.ndarray,
    circles: Sequence[CircleAnnotation],
    image_id: str,
    cfg: Config,
    stats_counter: Counter[str],
) -> Tuple[np.ndarray, List[dict], dict]:
    height, width = foreground_domain.shape
    circle_union_domain = build_circle_union_domain(height, width, circles)
    use_circle_domain = bool(circles) and not foreground_domain.any()
    domain = foreground_domain if foreground_domain.any() else circle_union_domain

    occupied = np.zeros((height, width), dtype=bool)
    markers = np.zeros((height, width), dtype=np.int32)
    seed_entries: List[Tuple[CircleAnnotation, int, Tuple[int, int], str]] = []

    for marker_id, circle in enumerate(circles, start=1):
        seed_xy, seed_mode = find_seed(domain, circle, occupied)
        if seed_xy is None:
            stats_counter["circles_without_seed"] += 1
            continue
        seed_x, seed_y = seed_xy
        markers[seed_y, seed_x] = marker_id
        occupied[seed_y, seed_x] = True
        seed_entries.append((circle, marker_id, seed_xy, seed_mode))

    if domain.any() and markers.any():
        distance = distance_transform_edt(domain)
        partition = watershed(-distance, markers, mask=domain)
    else:
        partition = np.zeros((height, width), dtype=np.int32)

    result_map = np.zeros((height, width), dtype=np.uint16)
    emitted_instances: List[dict] = []
    local_id = 1
    used_pixels = np.zeros((height, width), dtype=bool)

    for circle, marker_id, seed_xy, seed_mode in seed_entries:
        region = partition == marker_id
        if not region.any():
            if use_circle_domain:
                yy, xx = np.ogrid[:height, :width]
                region = ((xx - circle.center_x) ** 2 + (yy - circle.center_y) ** 2) <= float(circle.radius ** 2)
                region &= ~used_pixels
                generation_mode = "circle_disk_fallback"
            else:
                stats_counter["seeded_regions_missing"] += 1
                continue
        else:
            region &= ~used_pixels
            generation_mode = "seeded_watershed"

        if not region.any():
            stats_counter["seeded_regions_empty_after_overlap"] += 1
            continue
        local_id = emit_instance(
            result_map=result_map,
            local_id=local_id,
            mask=region,
            image_id=image_id,
            generation_mode=generation_mode,
            raw_label_id=circle.raw_label_id,
            cfg=cfg,
            circle=circle,
            marker_seed_xy=seed_xy,
            emitted_instances=emitted_instances,
            stats_counter=stats_counter,
        )
        used_pixels |= region

    if not circles:
        residual = domain & (~used_pixels)
        cc_map, num_cc = cc_label(residual.astype(np.uint8))
        for cc_id in range(1, num_cc + 1):
            region = cc_map == cc_id
            if not region.any():
                continue
            local_id = emit_instance(
                result_map=result_map,
                local_id=local_id,
                mask=region,
                image_id=image_id,
                generation_mode="connected_component_residual",
                raw_label_id=1,
                cfg=cfg,
                circle=None,
                marker_seed_xy=None,
                emitted_instances=emitted_instances,
                stats_counter=stats_counter,
            )

    meta = {
        "num_circle_annotations": len(circles),
        "num_seeded_instances": sum(1 for x in emitted_instances if x["generation_mode"] == "seeded_watershed"),
        "num_circle_disk_fallback_instances": sum(1 for x in emitted_instances if x["generation_mode"] == "circle_disk_fallback"),
        "num_connected_component_instances": sum(1 for x in emitted_instances if x["generation_mode"] == "connected_component_residual"),
        "used_circle_domain": use_circle_domain,
        "foreground_pixels": int(foreground_domain.sum()),
        "circle_domain_pixels": int(circle_union_domain.sum()),
        "num_seed_entries": len(seed_entries),
        "seed_modes": [seed_mode for _, _, _, seed_mode in seed_entries],
    }
    return result_map, emitted_instances, meta


def collect_image_stems(dataset_root: Path) -> List[str]:
    stems = sorted(p.stem for p in (dataset_root / "images").glob("*.png"))
    if not stems:
        raise FileNotFoundError(f"No PNG images found under {(dataset_root / 'images')}")
    return stems


def main() -> None:
    cfg = parse_args()
    dataset_root = cfg.dataset_root
    images_dir = dataset_root / "images"
    annotations_dir = dataset_root / "annotations"
    segmentations_dir = dataset_root / "segmentations"
    labelmap_path = dataset_root / "labelmap.json"

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")
    if not segmentations_dir.exists():
        raise FileNotFoundError(f"Segmentations directory not found: {segmentations_dir}")

    split_index = load_split_index(dataset_root)
    membership_flags = load_membership_flags(dataset_root)
    labelmap = json.loads(labelmap_path.read_text(encoding="utf-8")) if labelmap_path.exists() else []
    label_name = "apple"
    for item in labelmap:
        if int(item.get("label_id", -1)) == 1:
            label_name = str(item.get("object_name", "apple"))
            break

    out_instance_dir = cfg.out_root / "instance_maps"
    out_annotations_path = cfg.out_root / "annotations.jsonl"
    out_stats_path = cfg.out_root / "stats.json"
    ensure_dir(out_instance_dir)

    stems = collect_image_stems(dataset_root)
    if cfg.max_images is not None:
        stems = stems[: cfg.max_images]

    records: List[dict] = []
    stats_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()

    print("[1/2] Building ACFR apple instance masks...", file=sys.stderr)
    for idx, stem in enumerate(stems, start=1):
        image_path = images_dir / f"{stem}.png"
        segmentation_path = segmentations_dir / f"{stem}_L.png"
        annotation_path = annotations_dir / f"{stem}.csv"

        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")
        if not segmentation_path.exists():
            raise FileNotFoundError(f"Missing segmentation mask: {segmentation_path}")
        if not annotation_path.exists():
            raise FileNotFoundError(f"Missing circle annotation CSV: {annotation_path}")

        with Image.open(image_path) as image:
            width, height = image.size

        foreground = read_binary_mask(segmentation_path)
        if foreground.shape != (height, width):
            raise ValueError(f"Foreground mask shape mismatch for {segmentation_path}")

        circles = [c for c in load_circles(annotation_path) if int(c.raw_label_id) == 1]
        image_id = canonical_image_id(stem)
        instance_map, instances, recipe_meta = build_instance_map_for_image(
            foreground_domain=foreground,
            circles=circles,
            image_id=image_id,
            cfg=cfg,
            stats_counter=stats_counter,
        )

        out_mask_path = out_instance_dir / f"{image_id}.png"
        save_uint16_png(out_mask_path, instance_map, cfg.overwrite)

        split = split_index.get(stem, "unspecified")
        split_counter[split] += 1
        stats_counter["images"] += 1
        if circles:
            stats_counter["images_with_circle_annotations"] += 1
        else:
            stats_counter["images_without_circle_annotations"] += 1
        if foreground.any():
            stats_counter["images_with_foreground"] += 1
        else:
            stats_counter["images_without_foreground"] += 1
        if not instances:
            stats_counter["images_with_zero_instances"] += 1

        records.append(
            {
                "image_id": image_id,
                "rgb_file_name": image_path.name,
                "mask_file_name": out_mask_path.name,
                "width": width,
                "height": height,
                "split_source": split,
                "instances": instances,
                "meta": {
                    "dataset_name": "ACFR Apples",
                    "subset_name": "apples",
                    "label_name": label_name,
                    "raw_image_path": str(image_path),
                    "raw_segmentation_path": str(segmentation_path),
                    "raw_annotation_path": str(annotation_path),
                    "split_memberships": membership_flags.get(stem, {}),
                    "mask_encoding": "uint16_instance_map",
                    "mask_provenance": "binary_segmentation_seeded_by_circle_annotations",
                    "instance_mask_recipe": recipe_meta,
                },
            }
        )

        if idx % 200 == 0:
            print(f"  processed {idx}/{len(stems)} images", file=sys.stderr)

    records.sort(key=lambda x: x["image_id"])
    write_jsonl(out_annotations_path, records)

    stats = {
        "dataset_name": "ACFR Apples",
        "annotation_type": "instance_mask",
        "instance_mask_recipe": {
            "primary_source": "binary segmentation mask + circle annotations",
            "split_guard": "official apples/train val test split files",
            "foreground_splitter": "marker-based watershed on segmentation foreground",
            "fallback_no_foreground": "circle-disk union split by circle seeds",
            "fallback_residual": "connected components only when circle annotations are missing",
            "min_instance_area": cfg.min_instance_area,
            "min_mask_box_side": cfg.min_mask_box_side,
        },
        "num_images": int(stats_counter["images"]),
        "num_instances": int(stats_counter["instances"]),
        "num_seeded_instances": int(stats_counter["instances_seeded_watershed"]),
        "num_circle_disk_fallback_instances": int(stats_counter["instances_circle_disk_fallback"]),
        "num_connected_component_instances": int(stats_counter["instances_connected_component_residual"]),
        "num_filtered_instances": int(stats_counter["filtered_instances"]),
        "num_images_with_circle_annotations": int(stats_counter["images_with_circle_annotations"]),
        "num_images_without_circle_annotations": int(stats_counter["images_without_circle_annotations"]),
        "num_images_with_foreground": int(stats_counter["images_with_foreground"]),
        "num_images_without_foreground": int(stats_counter["images_without_foreground"]),
        "num_images_with_zero_instances": int(stats_counter["images_with_zero_instances"]),
        "num_circles_without_seed": int(stats_counter["circles_without_seed"]),
        "num_seeded_regions_missing": int(stats_counter["seeded_regions_missing"]),
        "num_seeded_regions_empty_after_overlap": int(stats_counter["seeded_regions_empty_after_overlap"]),
        "split_hist": dict(sorted(split_counter.items())),
    }
    save_json(out_stats_path, stats)

    print("[2/2] Done.", file=sys.stderr)
    print(f"  images: {stats['num_images']}", file=sys.stderr)
    print(f"  instances: {stats['num_instances']}", file=sys.stderr)
    print(f"  output: {cfg.out_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
