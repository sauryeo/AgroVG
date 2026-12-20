#!/usr/bin/env python3
r"""
Build pseudo instance masks for CropAndWeed from semantic label masks.

Why this exists
---------------
CropAndWeed does not ship official instance masks, but it does provide:
  - semantic label masks (`labelIds`)
  - per-object bbox CSVs
  - stem coordinates in the bbox CSVs

That is enough to build a practical pseudo-instance target by splitting each
semantic class region with marker-based watershed seeded by stems.

Outputs
-------
<out_root>/
  instance_maps/
    caw_*.png              uint16 PNG, 0 = background, 1..N = local instance ids
  annotations.jsonl        one line per image with per-instance metadata
  stats.json

Typical usage
-------------
python cropandweed_build_pseudo_instance_masks.py \
  --dataset-root data/raw/CropAndWeed \
  --out-root /path/to/cropandweed_pseudo_instance
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label as cc_label
from skimage.segmentation import watershed

NORMALIZED_ROOT = Path(__file__).resolve().parent / "normalized"
if str(NORMALIZED_ROOT) not in sys.path:
    sys.path.insert(0, str(NORMALIZED_ROOT))

from cropandweed_to_normalized import (
    RAW_SOURCE_FINE,
    RAW_TO_COARSE,
    canonical_image_id,
    canonical_stem_from_name,
    choose_best_path,
    clip_bbox_xyxy,
    parse_bbox_rows,
)


VALID_MASK_SUFFIXES = {".png", ".tif", ".tiff", ".bmp"}
DEFAULT_DATASET_ROOT = Path("data/raw/CropAndWeed")


@dataclass
class Config:
    dataset_root: Optional[Path]
    annotations_root: Optional[Path]
    mask_roots: List[Path]
    out_root: Optional[Path]
    mask_mode: str
    crop_mask_value: int
    weed_mask_value: int
    bbox_margin: int
    min_instance_area: int
    min_mask_box_side: int
    min_mask_box_width: int
    min_mask_box_height: int
    min_mask_fill_ratio: float
    drop_ignore_instances: bool
    max_images: Optional[int]
    overwrite: bool
    resume: bool
    strict: bool


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Build pseudo instance masks for CropAndWeed from semantic masks, bboxes, and stems."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="CropAndWeed dataset root. Used to auto-resolve annotation and mask paths.",
    )
    parser.add_argument(
        "--annotations-root",
        type=Path,
        default=None,
        help="Path to extracted cropandweed_annotations root. Defaults to <dataset-root>/cropandweed_annotations.",
    )
    parser.add_argument(
        "--mask-roots",
        type=Path,
        nargs="*",
        default=None,
        help="One or more roots that contain semantic label masks. Defaults to <annotations-root>/labelIds.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Output directory. Defaults to <dataset-root>/cropandweed_pseudo_instance.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=["exact", "coarse"],
        default="exact",
        help="Use 'exact' for labelIds masks, 'coarse' for crop/weed semantic masks.",
    )
    parser.add_argument(
        "--crop-mask-value",
        type=int,
        default=1,
        help="Pixel value used for crop in coarse semantic masks.",
    )
    parser.add_argument(
        "--weed-mask-value",
        type=int,
        default=2,
        help="Pixel value used for weed in coarse semantic masks.",
    )
    parser.add_argument(
        "--bbox-margin",
        type=int,
        default=8,
        help="Extra margin around each bbox when searching seeds and trimming instance regions.",
    )
    parser.add_argument(
        "--min-instance-area",
        type=int,
        default=24,
        help="Drop pseudo instances smaller than this many pixels after splitting.",
    )
    parser.add_argument(
        "--min-mask-box-side",
        type=int,
        default=36,
        help="Apply the same minimum size to both final mask bbox width and height unless width/height are overridden.",
    )
    parser.add_argument(
        "--min-mask-box-width",
        type=int,
        default=None,
        help="Drop pseudo instances whose final mask bbox width is smaller than this many pixels.",
    )
    parser.add_argument(
        "--min-mask-box-height",
        type=int,
        default=None,
        help="Drop pseudo instances whose final mask bbox height is smaller than this many pixels.",
    )
    parser.add_argument(
        "--min-mask-fill-ratio",
        type=float,
        default=0.0,
        help="Drop pseudo instances whose final mask area / mask bbox area is below this threshold.",
    )
    parser.add_argument(
        "--drop-ignore-instances",
        action="store_true",
        help="Skip raw instances whose mapped coarse class is 'ignore' (for example generic vegetation fragments).",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing annotations.jsonl and skip already completed images.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if required bbox/mask files are missing or duplicated.",
    )
    args = parser.parse_args()
    min_mask_box_width = int(args.min_mask_box_width) if args.min_mask_box_width is not None else int(args.min_mask_box_side)
    min_mask_box_height = int(args.min_mask_box_height) if args.min_mask_box_height is not None else int(args.min_mask_box_side)
    return Config(
        dataset_root=args.dataset_root,
        annotations_root=args.annotations_root,
        mask_roots=list(args.mask_roots or []),
        out_root=args.out_root,
        mask_mode=args.mask_mode,
        crop_mask_value=args.crop_mask_value,
        weed_mask_value=args.weed_mask_value,
        bbox_margin=args.bbox_margin,
        min_instance_area=args.min_instance_area,
        min_mask_box_side=args.min_mask_box_side,
        min_mask_box_width=min_mask_box_width,
        min_mask_box_height=min_mask_box_height,
        min_mask_fill_ratio=float(args.min_mask_fill_ratio),
        drop_ignore_instances=args.drop_ignore_instances,
        max_images=args.max_images,
        overwrite=args.overwrite,
        resume=args.resume,
        strict=args.strict,
    )


def resolve_runtime_paths(cfg: Config) -> Tuple[Path, List[Path], Path]:
    dataset_root = cfg.dataset_root
    annotations_root = cfg.annotations_root
    if annotations_root is None:
        if dataset_root is None:
            raise ValueError("Either --dataset-root or --annotations-root must be provided.")
        annotations_root = dataset_root / "cropandweed_annotations"

    mask_roots = list(cfg.mask_roots)
    if not mask_roots:
        default_mask_root = annotations_root / "labelIds"
        if default_mask_root.exists():
            mask_roots = [default_mask_root]
        else:
            raise FileNotFoundError(
                "No --mask-roots provided and default semantic mask root does not exist: "
                f"{default_mask_root}"
            )

    out_root = cfg.out_root
    if out_root is None:
        if dataset_root is None:
            out_root = Path("cropandweed_pseudo_instance")
        else:
            out_root = dataset_root / "cropandweed_pseudo_instance"

    return annotations_root, mask_roots, out_root


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_existing_records(path: Path) -> List[dict]:
    records: List[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def choose_best_mask_path(paths: Sequence[Path]) -> Path:
    if len(paths) == 1:
        return paths[0]

    def score(path: Path) -> Tuple[int, int, int, str]:
        text = str(path).lower()
        labelids_hint = 1 if "labelids" in text or "label_ids" in text else 0
        mask_hint = 1 if "mask" in text or "semantic" in text else 0
        depth = -len(path.parts)
        return (labelids_hint, mask_hint, depth, str(path))

    return sorted(paths, key=score, reverse=True)[0]


def build_bbox_index(annotations_root: Path, strict: bool) -> Dict[str, Path]:
    if not annotations_root.exists():
        raise FileNotFoundError(f"Annotations root does not exist: {annotations_root}")

    bbox_candidates: Dict[str, List[Path]] = defaultdict(list)
    for path in annotations_root.rglob("*.csv"):
        cstem = canonical_stem_from_name(path.stem)
        if cstem is None:
            continue
        if "bbox" not in str(path).lower():
            continue
        bbox_candidates[cstem].append(path)

    resolved: Dict[str, Path] = {}
    for cstem, paths in bbox_candidates.items():
        unique = sorted({str(p) for p in paths})
        path_objs = [Path(p) for p in unique]
        if strict and len(path_objs) > 1:
            chosen = choose_best_path(path_objs, prefer_variant_name="CropAndWeed")
            others = [str(p) for p in path_objs if p != chosen]
            if others:
                raise RuntimeError(f"Duplicate bbox candidates for {cstem}; chosen={chosen}, others={others}")
        resolved[cstem] = choose_best_path(path_objs, prefer_variant_name="CropAndWeed")
    return resolved


def build_mask_index(mask_roots: Sequence[Path], strict: bool) -> Dict[str, Path]:
    mask_candidates: Dict[str, List[Path]] = defaultdict(list)
    for root in mask_roots:
        if not root.exists():
            raise FileNotFoundError(f"Mask root does not exist: {root}")
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in VALID_MASK_SUFFIXES:
                continue
            cstem = canonical_stem_from_name(path.stem)
            if cstem is None:
                continue
            mask_candidates[cstem].append(path)

    resolved: Dict[str, Path] = {}
    for cstem, paths in mask_candidates.items():
        unique = sorted({str(p) for p in paths})
        path_objs = [Path(p) for p in unique]
        if strict and len(path_objs) > 1:
            chosen = choose_best_mask_path(path_objs)
            others = [str(p) for p in path_objs if p != chosen]
            if others:
                raise RuntimeError(f"Duplicate mask candidates for {cstem}; chosen={chosen}, others={others}")
        resolved[cstem] = choose_best_mask_path(path_objs)
    return resolved


def read_label_mask(path: Path) -> np.ndarray:
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        raise ValueError(f"Expected a single-channel label mask, got shape {mask.shape} at {path}")
    return mask.astype(np.int32, copy=False)


def expand_bbox_xyxy(bbox_xyxy: Sequence[int], width: int, height: int, margin: int) -> List[int]:
    x1, y1, x2, y2 = bbox_xyxy
    return [
        max(0, int(x1) - margin),
        max(0, int(y1) - margin),
        min(width, int(x2) + margin),
        min(height, int(y2) + margin),
    ]


def bbox_mask(shape: Tuple[int, int], bbox_xyxy: Sequence[int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    mask[y1:y2, x1:x2] = True
    return mask


def nearest_true_pixel(
    candidate_mask: np.ndarray,
    target_xy: Tuple[int, int],
    search_bbox_xyxy: Optional[Sequence[int]] = None,
) -> Optional[Tuple[int, int]]:
    work_mask = candidate_mask
    offset_x = 0
    offset_y = 0
    if search_bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(v) for v in search_bbox_xyxy]
        work_mask = candidate_mask[y1:y2, x1:x2]
        offset_x = x1
        offset_y = y1

    ys, xs = np.nonzero(work_mask)
    if len(xs) == 0:
        return None

    target_x, target_y = target_xy
    xs_global = xs + offset_x
    ys_global = ys + offset_y
    distances = (xs_global - target_x) ** 2 + (ys_global - target_y) ** 2
    idx = int(np.argmin(distances))
    return int(xs_global[idx]), int(ys_global[idx])


def find_seed_for_object(
    class_mask: np.ndarray,
    bbox_xyxy: Sequence[int],
    stem_xy: Optional[Sequence[int]],
    bbox_margin: int,
) -> Optional[Tuple[int, int]]:
    height, width = class_mask.shape
    search_box = expand_bbox_xyxy(bbox_xyxy, width, height, bbox_margin)

    if stem_xy is not None:
        stem_x, stem_y = int(stem_xy[0]), int(stem_xy[1])
        if 0 <= stem_x < width and 0 <= stem_y < height and class_mask[stem_y, stem_x]:
            return stem_x, stem_y
        projected = nearest_true_pixel(class_mask, (stem_x, stem_y), search_box)
        if projected is not None:
            return projected

    bbox_x1, bbox_y1, bbox_x2, bbox_y2 = [int(v) for v in bbox_xyxy]
    center_x = (bbox_x1 + bbox_x2) // 2
    center_y = (bbox_y1 + bbox_y2) // 2
    projected = nearest_true_pixel(class_mask, (center_x, center_y), search_box)
    if projected is not None:
        return projected
    return nearest_true_pixel(class_mask, (center_x, center_y), None)


def keep_component_at(mask: np.ndarray, seed_xy: Tuple[int, int]) -> np.ndarray:
    if not mask.any():
        return mask
    sx, sy = seed_xy
    if sy < 0 or sy >= mask.shape[0] or sx < 0 or sx >= mask.shape[1] or not mask[sy, sx]:
        return mask
    labeled, _ = cc_label(mask.astype(np.uint8))
    component_id = int(labeled[sy, sx])
    if component_id == 0:
        return mask
    return labeled == component_id


def mask_bbox_xyxy(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def should_keep_region(
    region: np.ndarray,
    min_instance_area: int,
    min_mask_box_width: int,
    min_mask_box_height: int,
    min_mask_fill_ratio: float,
) -> Tuple[bool, Optional[List[int]], int, float, Optional[str]]:
    area = int(region.sum())
    if area < min_instance_area:
        return False, None, area, 0.0, "area"

    bbox_xyxy = mask_bbox_xyxy(region)
    if bbox_xyxy is None:
        return False, None, 0, 0.0, "empty"

    width = int(bbox_xyxy[2] - bbox_xyxy[0])
    height = int(bbox_xyxy[3] - bbox_xyxy[1])
    if width < min_mask_box_width or height < min_mask_box_height:
        fill = area / float(width * height) if width > 0 and height > 0 else 0.0
        return False, bbox_xyxy, area, fill, "box_side"

    box_area = width * height
    fill = area / float(box_area) if box_area > 0 else 0.0
    if fill < min_mask_fill_ratio:
        return False, bbox_xyxy, area, fill, "fill_ratio"

    return True, bbox_xyxy, area, fill, None


def class_mask_for_objects(
    image_mask: np.ndarray,
    objects: List[dict],
    mask_mode: str,
    crop_mask_value: int,
    weed_mask_value: int,
) -> np.ndarray:
    raw_label_id = int(objects[0]["raw_label_id"])
    if mask_mode == "exact":
        return image_mask == raw_label_id

    coarse_name = RAW_TO_COARSE.get(raw_label_id, "ignore")
    if coarse_name == "crop":
        return image_mask == crop_mask_value
    if coarse_name == "weed":
        return image_mask == weed_mask_value
    return np.zeros_like(image_mask, dtype=bool)


def build_pseudo_instances_for_label(
    image_mask: np.ndarray,
    objects: List[dict],
    mask_mode: str,
    crop_mask_value: int,
    weed_mask_value: int,
    bbox_margin: int,
    min_instance_area: int,
) -> Dict[str, np.ndarray]:
    class_mask = class_mask_for_objects(
        image_mask=image_mask,
        objects=objects,
        mask_mode=mask_mode,
        crop_mask_value=crop_mask_value,
        weed_mask_value=weed_mask_value,
    )
    if not class_mask.any():
        return {}

    markers = np.zeros(class_mask.shape, dtype=np.int32)
    object_to_marker: Dict[str, int] = {}
    used_seeds: set[Tuple[int, int]] = set()

    for marker_id, obj in enumerate(objects, start=1):
        seed = find_seed_for_object(class_mask, obj["bbox_xyxy"], obj.get("stem_xy"), bbox_margin)
        if seed is None:
            continue
        seed_x, seed_y = seed
        if (seed_x, seed_y) in used_seeds:
            search_box = expand_bbox_xyxy(obj["bbox_xyxy"], class_mask.shape[1], class_mask.shape[0], bbox_margin + 8)
            alt = nearest_true_pixel(class_mask & (markers == 0), (seed_x, seed_y), search_box)
            if alt is not None:
                seed_x, seed_y = alt
        if markers[seed_y, seed_x] != 0:
            continue
        markers[seed_y, seed_x] = marker_id
        object_to_marker[obj["object_id"]] = marker_id
        obj["seed_xy"] = [int(seed_x), int(seed_y)]
        used_seeds.add((seed_x, seed_y))

    if not object_to_marker:
        return {}

    distance = distance_transform_edt(class_mask)
    split_map = watershed(-distance, markers=markers, mask=class_mask)
    assignments: Dict[str, np.ndarray] = {}

    for obj in objects:
        marker_id = object_to_marker.get(obj["object_id"])
        if marker_id is None:
            continue
        seed_xy = tuple(obj["seed_xy"])
        region = split_map == marker_id
        if not region.any():
            continue

        expanded_bbox = expand_bbox_xyxy(obj["bbox_xyxy"], class_mask.shape[1], class_mask.shape[0], bbox_margin)
        region_in_bbox = region & bbox_mask(class_mask.shape, expanded_bbox)
        if int(region_in_bbox.sum()) >= min_instance_area:
            region = region_in_bbox

        region = keep_component_at(region, seed_xy)
        keep, _, _, _, _ = should_keep_region(
            region=region,
            min_instance_area=min_instance_area,
            min_mask_box_width=0,
            min_mask_box_height=0,
            min_mask_fill_ratio=0.0,
        )
        if not keep:
            continue
        assignments[obj["object_id"]] = region

    return assignments


def main() -> None:
    cfg = parse_args()
    annotations_root, mask_roots, out_root = resolve_runtime_paths(cfg)

    print("[1/4] Indexing bbox annotations...", file=sys.stderr)
    bbox_index = build_bbox_index(annotations_root, strict=cfg.strict)
    print(f"  Found {len(bbox_index)} bbox stems", file=sys.stderr)

    print("[2/4] Indexing semantic masks...", file=sys.stderr)
    mask_index = build_mask_index(mask_roots, strict=cfg.strict)
    print(f"  Found {len(mask_index)} mask stems", file=sys.stderr)

    stems = sorted(set(bbox_index.keys()) & set(mask_index.keys()))
    if cfg.max_images is not None:
        stems = stems[: cfg.max_images]

    if cfg.strict:
        missing_masks = sorted(set(bbox_index.keys()) - set(mask_index.keys()))
        if missing_masks:
            raise RuntimeError(f"Missing semantic masks for {len(missing_masks)} bbox files")

    out_maps_dir = out_root / "instance_maps"
    ensure_dir(out_maps_dir)
    annotations_path = out_root / "annotations.jsonl"

    stats_counter: Counter[str] = Counter()
    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    missing_masks_skipped: List[str] = []
    failed_images: List[dict] = []

    existing_records: List[dict] = []
    processed_stems: set[str] = set()
    if cfg.resume and not cfg.overwrite and annotations_path.exists():
        existing_records = load_existing_records(annotations_path)
        for record in existing_records:
            image_id = str(record.get("image_id", "")).strip()
            if not image_id:
                continue
            cstem = image_id[4:] if image_id.startswith("caw_") else canonical_stem_from_name(image_id)
            if not cstem:
                continue
            instance_map_path = out_maps_dir / f"{image_id}.png"
            if instance_map_path.exists():
                processed_stems.add(cstem)

    all_stems = stems
    if processed_stems:
        stems = [cstem for cstem in stems if cstem not in processed_stems]
        print(
            f"[3/4] Resuming pseudo instance masks: already done {len(processed_stems)}/{len(all_stems)}, "
            f"remaining {len(stems)}",
            file=sys.stderr,
        )
    else:
        print("[3/4] Building pseudo instance masks...", file=sys.stderr)

    file_mode = "a" if (cfg.resume and not cfg.overwrite and annotations_path.exists()) else "w"
    with annotations_path.open(file_mode, encoding="utf-8") as annotations_f:
        for idx, cstem in enumerate(stems, start=1):
            try:
                bbox_path = bbox_index[cstem]
                mask_path = mask_index.get(cstem)
                if mask_path is None:
                    missing_masks_skipped.append(cstem)
                    continue

                image_id = canonical_image_id(cstem)
                image_mask = read_label_mask(mask_path)
                height, width = image_mask.shape

                rows = parse_bbox_rows(bbox_path)
                objects: List[dict] = []
                objects_by_label: Dict[int, List[dict]] = defaultdict(list)
                for local_idx, row in enumerate(rows, start=1):
                    raw_label_id = int(row["label_id"]) if row["label_id"] is not None else -1
                    bbox_xyxy = clip_bbox_xyxy(
                        [int(row["left"]), int(row["top"]), int(row["right"]), int(row["bottom"])],
                        width,
                        height,
                    )
                    if bbox_xyxy is None:
                        stats_counter["dropped_invalid_boxes"] += 1
                        continue

                    obj = {
                        "object_id": f"{image_id}_obj_{local_idx:04d}",
                        "raw_label_id": raw_label_id,
                        "class_coarse": RAW_TO_COARSE.get(raw_label_id, "ignore"),
                        "class_fine": RAW_SOURCE_FINE.get(raw_label_id, f"raw_{raw_label_id}"),
                        "bbox_xyxy": bbox_xyxy,
                        "stem_xy": [row["stem_x"], row["stem_y"]] if row["stem_x"] is not None and row["stem_y"] is not None else None,
                    }
                    if cfg.drop_ignore_instances and obj["class_coarse"] == "ignore":
                        stats_counter["filtered_ignore_instances"] += 1
                        continue
                    objects.append(obj)
                    objects_by_label[raw_label_id].append(obj)

                local_instance_map = np.zeros((height, width), dtype=np.uint16)
                local_instance_id = 0
                emitted_instances: List[dict] = []

                for raw_label_id, group_objects in sorted(objects_by_label.items()):
                    group_assignments = build_pseudo_instances_for_label(
                        image_mask=image_mask,
                        objects=group_objects,
                        mask_mode=cfg.mask_mode,
                        crop_mask_value=cfg.crop_mask_value,
                        weed_mask_value=cfg.weed_mask_value,
                        bbox_margin=cfg.bbox_margin,
                        min_instance_area=cfg.min_instance_area,
                    )
                    if not group_assignments:
                        stats_counter["groups_without_assignments"] += 1

                    for obj in group_objects:
                        region = group_assignments.get(obj["object_id"])
                        if region is None or not region.any():
                            stats_counter["unassigned_objects"] += 1
                            continue

                        region = region & (local_instance_map == 0)
                        keep, final_mask_bbox_xyxy, final_mask_area, final_fill_ratio, reject_reason = should_keep_region(
                            region=region,
                            min_instance_area=cfg.min_instance_area,
                            min_mask_box_width=cfg.min_mask_box_width,
                            min_mask_box_height=cfg.min_mask_box_height,
                            min_mask_fill_ratio=cfg.min_mask_fill_ratio,
                        )
                        if not keep:
                            if reject_reason == "area":
                                stats_counter["filtered_by_area"] += 1
                            elif reject_reason == "box_side":
                                stats_counter["filtered_by_box_side"] += 1
                            elif reject_reason == "fill_ratio":
                                stats_counter["filtered_by_fill_ratio"] += 1
                            else:
                                stats_counter["overlap_trimmed_objects"] += 1
                            continue

                        local_instance_id += 1
                        local_instance_map[region] = local_instance_id

                        coarse_counter[obj["class_coarse"]] += 1
                        fine_counter[obj["class_fine"]] += 1
                        stats_counter["assigned_objects"] += 1
                        emitted_instances.append(
                            {
                                "object_id": obj["object_id"],
                                "instance_local_id": local_instance_id,
                                "raw_label_id": raw_label_id,
                                "class_coarse": obj["class_coarse"],
                                "class_fine": obj["class_fine"],
                                "bbox_xyxy": obj["bbox_xyxy"],
                                "stem_xy": obj["stem_xy"],
                                "seed_xy": obj.get("seed_xy"),
                                "mask_bbox_xyxy": final_mask_bbox_xyxy,
                                "mask_area": final_mask_area,
                                "mask_fill_ratio": final_fill_ratio,
                            }
                        )

                instance_map_path = out_maps_dir / f"{image_id}.png"
                if instance_map_path.exists() and not cfg.overwrite:
                    pass
                else:
                    Image.fromarray(local_instance_map, mode="I;16").save(instance_map_path)

                record = {
                    "image_id": image_id,
                    "source": "cropandweed",
                    "annotation_type": "pseudo_instance_mask",
                    "mask_relpath": f"instance_maps/{image_id}.png",
                    "width": width,
                    "height": height,
                    "meta": {
                        "mask_source": str(mask_path),
                        "bbox_source": str(bbox_path),
                        "num_bbox_objects": len(objects),
                        "num_emitted_instances": len(emitted_instances),
                        "bbox_margin": cfg.bbox_margin,
                        "min_instance_area": cfg.min_instance_area,
                        "min_mask_box_side": cfg.min_mask_box_side,
                        "min_mask_box_width": cfg.min_mask_box_width,
                        "min_mask_box_height": cfg.min_mask_box_height,
                        "min_mask_fill_ratio": cfg.min_mask_fill_ratio,
                        "drop_ignore_instances": cfg.drop_ignore_instances,
                    },
                    "instances": emitted_instances,
                }
                annotations_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                stats_counter["images"] += 1
                stats_counter["bbox_objects"] += len(objects)
                stats_counter["emitted_instances"] += len(emitted_instances)

                if idx % 250 == 0:
                    done_total = len(processed_stems) + idx
                    total_count = len(all_stems)
                    print(f"  processed {done_total}/{total_count} images", file=sys.stderr)
            except Exception as exc:
                failed_images.append({"cstem": cstem, "error": repr(exc)})
                stats_counter["failed_images"] += 1
                print(f"  [WARN] failed image {cstem}: {exc!r}", file=sys.stderr)
                continue

    all_records = load_existing_records(annotations_path)
    final_coarse_counter: Counter[str] = Counter()
    final_fine_counter: Counter[str] = Counter()
    final_num_bbox_objects = 0
    final_num_emitted_instances = 0
    filter_meta = {
        "min_instance_area": cfg.min_instance_area,
        "min_mask_box_side": cfg.min_mask_box_side,
        "min_mask_box_width": cfg.min_mask_box_width,
        "min_mask_box_height": cfg.min_mask_box_height,
        "min_mask_fill_ratio": cfg.min_mask_fill_ratio,
        "drop_ignore_instances": cfg.drop_ignore_instances,
    }
    for record in all_records:
        meta = record.get("meta", {}) or {}
        final_num_bbox_objects += int(meta.get("num_bbox_objects", 0) or 0)
        final_num_emitted_instances += int(meta.get("num_emitted_instances", len(record.get("instances", []))) or 0)
        for inst in record.get("instances", []):
            final_coarse_counter[str(inst.get("class_coarse", "unknown"))] += 1
            final_fine_counter[str(inst.get("class_fine", "unknown"))] += 1
        for key in filter_meta:
            if key in meta and meta[key] is not None:
                filter_meta[key] = meta[key]

    stats = {
        "dataset_name": "CropAndWeed",
        "annotation_type": "pseudo_instance_mask",
        "resume_mode": bool(cfg.resume),
        "num_resume_skipped_existing": len(processed_stems),
        "pseudo_instance_recipe": {
            "foreground_source": "semantic label mask",
            "splitter": "marker-based watershed",
            "markers": "stem points projected into same-class semantic pixels, falling back to bbox center",
            "trim_rule": "keep watershed region; prefer bbox-expanded crop if area stays above min_instance_area",
            "mask_mode": cfg.mask_mode,
            "min_instance_area": filter_meta["min_instance_area"],
            "min_mask_box_side": filter_meta["min_mask_box_side"],
            "min_mask_box_width": filter_meta["min_mask_box_width"],
            "min_mask_box_height": filter_meta["min_mask_box_height"],
            "min_mask_fill_ratio": filter_meta["min_mask_fill_ratio"],
            "drop_ignore_instances": filter_meta["drop_ignore_instances"],
        },
        "num_images": len(all_records),
        "num_bbox_objects": int(final_num_bbox_objects),
        "num_assigned_objects": int(final_num_emitted_instances),
        "num_unassigned_or_filtered_objects": int(max(0, final_num_bbox_objects - final_num_emitted_instances)),
        "num_emitted_instances": int(final_num_emitted_instances),
        "num_invalid_boxes_dropped": int(stats_counter["dropped_invalid_boxes"]),
        "num_groups_without_assignments": int(stats_counter["groups_without_assignments"]),
        "num_overlap_trimmed_objects": int(stats_counter["overlap_trimmed_objects"]),
        "num_filtered_by_area": int(stats_counter["filtered_by_area"]),
        "num_filtered_by_box_side": int(stats_counter["filtered_by_box_side"]),
        "num_filtered_by_fill_ratio": int(stats_counter["filtered_by_fill_ratio"]),
        "num_filtered_ignore_instances": int(stats_counter["filtered_ignore_instances"]),
        "num_missing_masks_skipped": len(missing_masks_skipped),
        "num_failed_images": int(stats_counter["failed_images"]),
        "failed_images_sample": failed_images[:50],
        "coarse_class_hist": dict(sorted(final_coarse_counter.items())),
        "top_50_fine_class_hist": dict(final_fine_counter.most_common(50)),
    }
    with (out_root / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[4/4] Done.", file=sys.stderr)
    print(f"  images written: {stats['num_images']}", file=sys.stderr)
    print(f"  emitted instances: {stats['num_emitted_instances']}", file=sys.stderr)
    if stats["num_unassigned_or_filtered_objects"]:
        print(
            f"  [WARN] unassigned or filtered bbox objects: {stats['num_unassigned_or_filtered_objects']}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
