#!/usr/bin/env python3
"""
Build directly viewable review panels for the sampled T2 review pool.

Layout policy
-------------
Native instance-mask sources:
  - left: RGB image
  - right: directly viewable native label panel
    * PhenoBench: semantic label colors with instance boundaries
    * MegaFruits: colorized native instance mask

Derived / post-processed sources:
  - left: RGB image
  - middle: original semantic / binary label source
  - right: generated instance mask

Default paths
-------------
Input review pool:
  data/work/t2_source_pool/03_t2_review_pool

Output visual panels:
  data/work/t2_source_pool/03_t2_review_pool_visual
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import json
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOOL_ROOT = Path(__file__).resolve().parent
NORMALIZED_ROOT = TOOL_ROOT / "normalized"
if str(NORMALIZED_ROOT) not in sys.path:
    sys.path.insert(0, str(NORMALIZED_ROOT))

from cropandweed_to_normalized import RAW_TO_COARSE
from t2_common import counter_to_sorted_dict, ensure_dir, read_jsonl, sanitize_token, write_json


DEFAULT_SOURCE_POOL_ROOT = Path("data/work/t2_source_pool")
DEFAULT_REVIEW_ROOT = DEFAULT_SOURCE_POOL_ROOT / "03_t2_review_pool"
DEFAULT_OUT_ROOT = DEFAULT_SOURCE_POOL_ROOT / "03_t2_review_pool_visual"
DERIVED_SOURCES = {"cropandweed", "plantseg", "acfr_apples"}
NATIVE_SOURCES = {"phenobench", "magefruits_blueberry", "magefruits_peach"}

RGB_BG = (18, 18, 18)
TEXT_FG = (235, 235, 235)
TEXT_MUTED = (170, 170, 170)
DIVIDER = (80, 80, 80)
PLACEHOLDER_BG = (35, 35, 35)
PLACEHOLDER_FG = (225, 130, 130)
PANEL_EXT = ".jpg"

PHENO_SEM_COLORS = {
    0: np.array([0, 0, 0], dtype=np.uint8),
    1: np.array([54, 160, 76], dtype=np.uint8),    # crop
    2: np.array([235, 154, 45], dtype=np.uint8),   # weed
    3: np.array([148, 214, 158], dtype=np.uint8),  # partial crop
    4: np.array([247, 212, 112], dtype=np.uint8),  # partial weed
}

LABEL_COLORS = {
    "crop": np.array([54, 160, 76], dtype=np.uint8),
    "weed": np.array([235, 154, 45], dtype=np.uint8),
    "ignore": np.array([125, 125, 125], dtype=np.uint8),
    "fruit": np.array([220, 80, 60], dtype=np.uint8),
    "disease": np.array([220, 80, 60], dtype=np.uint8),
}


@dataclass
class Config:
    review_root: Path
    out_root: Path
    tile_size: int
    jpeg_quality: int
    jobs: int
    overwrite: bool
    max_images: Optional[int]


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Generate visual review panels for the sampled T2 review pool.")
    parser.add_argument(
        "--review-root",
        type=Path,
        default=DEFAULT_REVIEW_ROOT,
        help="Review-pool root containing images/, instance_maps/, and annotations.jsonl.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for visual review panels.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=768,
        help="Maximum square tile size used for each panel column.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=90,
        help="JPEG quality for saved panel images.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(8, max(1, (os.cpu_count() or 4))),
        help="Parallel workers used for panel generation.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing panel outputs.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()
    return Config(
        review_root=args.review_root,
        out_root=args.out_root,
        tile_size=max(128, int(args.tile_size)),
        jpeg_quality=max(50, min(100, int(args.jpeg_quality))),
        jobs=max(1, int(args.jobs)),
        overwrite=args.overwrite,
        max_images=args.max_images,
    )


def read_image(path: Path, force_rgb: bool = False) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if force_rgb:
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
        else:
            raise ValueError(f"Unsupported image shape for RGB conversion: {path} shape={arr.shape}")
    return arr


def palette_for_ids(instance_ids: Sequence[int]) -> Dict[int, np.ndarray]:
    palette: Dict[int, np.ndarray] = {0: np.array([0, 0, 0], dtype=np.uint8)}
    golden_ratio = 0.6180339887498949
    for rank, instance_id in enumerate(sorted(instance_ids), start=1):
        hue = (rank * golden_ratio) % 1.0
        sat = 0.72
        val = 0.95
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        palette[int(instance_id)] = np.array(
            [int(round(r * 255)), int(round(g * 255)), int(round(b * 255))],
            dtype=np.uint8,
        )
    return palette


def instance_boundaries(instance_map: np.ndarray) -> np.ndarray:
    boundaries = np.zeros(instance_map.shape, dtype=bool)
    boundaries[1:, :] |= instance_map[1:, :] != instance_map[:-1, :]
    boundaries[:-1, :] |= instance_map[:-1, :] != instance_map[1:, :]
    boundaries[:, 1:] |= instance_map[:, 1:] != instance_map[:, :-1]
    boundaries[:, :-1] |= instance_map[:, :-1] != instance_map[:, 1:]
    boundaries &= instance_map > 0
    return boundaries


def colorize_instance_map(instance_map: np.ndarray) -> np.ndarray:
    unique_ids = [int(x) for x in np.unique(instance_map) if int(x) > 0]
    palette = palette_for_ids(unique_ids)
    color = np.zeros((*instance_map.shape, 3), dtype=np.uint8)
    for instance_id in unique_ids:
        color[instance_map == instance_id] = palette[instance_id]
    color[instance_boundaries(instance_map)] = np.array([255, 255, 255], dtype=np.uint8)
    return color


def colorize_binary_mask(mask: np.ndarray, fg_color: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    fg = arr > 0
    out = np.zeros((*arr.shape, 3), dtype=np.uint8)
    out[fg] = fg_color
    return out


def colorize_cropandweed_semantics(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    out = np.zeros((*arr.shape, 3), dtype=np.uint8)
    if not np.any(arr):
        return out

    unique_ids = [int(x) for x in np.unique(arr)]
    for raw_id in unique_ids:
        coarse = RAW_TO_COARSE.get(raw_id, "ignore")
        color = LABEL_COLORS.get(coarse, LABEL_COLORS["ignore"])
        out[arr == raw_id] = color
    return out


def colorize_pheno_semantics(semantics: np.ndarray, instance_map: Optional[np.ndarray]) -> np.ndarray:
    arr = np.asarray(semantics)
    if arr.ndim == 3:
        arr = arr[..., 0]
    out = np.zeros((*arr.shape, 3), dtype=np.uint8)
    for value, color in PHENO_SEM_COLORS.items():
        out[arr == value] = color
    if instance_map is not None:
        out[instance_boundaries(instance_map)] = np.array([255, 255, 255], dtype=np.uint8)
    return out


def placeholder_tile(shape: Tuple[int, int], title: str) -> np.ndarray:
    height, width = shape
    canvas = Image.new("RGB", (max(width, 64), max(height, 64)), color=PLACEHOLDER_BG)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    text = title
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = max(8, (canvas.width - tw) // 2)
    y = max(8, (canvas.height - th) // 2)
    draw.text((x, y), text, fill=PLACEHOLDER_FG, font=font)
    return np.asarray(canvas)


def fit_image_to_box(image: np.ndarray, box_size: int) -> Image.Image:
    pil = Image.fromarray(image, mode="RGB")
    pil.thumbnail((box_size, box_size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (box_size, box_size), color=RGB_BG)
    x = (box_size - pil.width) // 2
    y = (box_size - pil.height) // 2
    canvas.paste(pil, (x, y))
    return canvas


def build_panel(
    index: int,
    image_id: str,
    source: str,
    scene_family: str,
    split_source: str,
    tiles: Sequence[np.ndarray],
    tile_titles: Sequence[str],
    tile_size: int,
) -> Image.Image:
    if len(tiles) != len(tile_titles):
        raise ValueError("Tile/title count mismatch")

    pad = 16
    gap = 16
    header_h = 30
    title_h = 24
    footer_h = 10
    tile_box = tile_size
    width = pad * 2 + len(tiles) * tile_box + (len(tiles) - 1) * gap
    height = pad * 2 + header_h + title_h + tile_box + footer_h

    canvas = Image.new("RGB", (width, height), color=RGB_BG)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    header = f"{index:04d} | {source} | {scene_family} | {split_source} | {image_id}"
    draw.text((pad, pad), header, fill=TEXT_FG, font=font)

    y_title = pad + header_h
    y_tile = y_title + title_h
    for col_idx, (tile, title) in enumerate(zip(tiles, tile_titles)):
        x = pad + col_idx * (tile_box + gap)
        draw.text((x, y_title), title, fill=TEXT_MUTED, font=font)
        tile_img = fit_image_to_box(tile, tile_box)
        canvas.paste(tile_img, (x, y_tile))
        draw.rectangle((x, y_tile, x + tile_box - 1, y_tile + tile_box - 1), outline=DIVIDER, width=1)

    for col_idx in range(1, len(tiles)):
        divider_x = pad + col_idx * tile_box + (col_idx - 1) * gap + gap // 2
        draw.line((divider_x, y_title, divider_x, height - pad), fill=DIVIDER, width=1)
    return canvas


def resolve_middle_label(record: dict) -> Tuple[np.ndarray, str]:
    meta = record.get("meta", {})
    source = str(record.get("source", "")).strip()
    height = int(record.get("height", 512) or 512)
    width = int(record.get("width", 512) or 512)

    if source == "cropandweed":
        path = Path(str(meta.get("pseudo_mask_source", "")))
        if path.exists():
            return colorize_cropandweed_semantics(read_image(path)), "Semantic Label"
        return placeholder_tile((height, width), "semantic missing"), "Semantic Label"

    if source == "acfr_apples":
        source_meta = meta.get("source_instance_meta", {}) or {}
        path = Path(str(source_meta.get("raw_segmentation_path", "")))
        if path.exists():
            return colorize_binary_mask(read_image(path), LABEL_COLORS["fruit"]), "Binary Segmentation"
        return placeholder_tile((height, width), "segmentation missing"), "Binary Segmentation"

    if source == "plantseg":
        source_meta = meta.get("source_instance_meta", {}) or {}
        path = Path(str(source_meta.get("raw_binary_mask_path", "")))
        if path.exists():
            return colorize_binary_mask(read_image(path), LABEL_COLORS["disease"]), "Binary Label"
        return placeholder_tile((height, width), "binary label missing"), "Binary Label"

    if source == "phenobench":
        path = Path(str(meta.get("raw_semantics_path", "")))
        if path.exists():
            return read_image(path), "Semantic Label"
        return placeholder_tile((height, width), "semantic missing"), "Semantic Label"

    return placeholder_tile((height, width), "label missing"), "Label"


def build_tiles_for_record(record: dict, review_root: Path) -> Tuple[List[np.ndarray], List[str], str]:
    rgb_path = review_root / str(record["rgb_relpath"])
    mask_path = review_root / str(record["mask_relpath"])
    meta = record.get("meta", {})
    source = str(record.get("source", "")).strip()

    rgb = read_image(rgb_path, force_rgb=True)
    instance_map = read_image(mask_path)
    if instance_map.ndim == 3:
        instance_map = instance_map[..., 0]

    if source == "phenobench":
        semantic_raw, label_title = resolve_middle_label(record)
        label_img = colorize_pheno_semantics(semantic_raw, instance_map)
        return [rgb, label_img], ["Image", label_title], "native_2col"

    if source in {"magefruits_blueberry", "magefruits_peach"}:
        native_label = colorize_instance_map(instance_map)
        return [rgb, native_label], ["Image", "Native Instance Mask"], "native_2col"

    if source in DERIVED_SOURCES:
        middle, middle_title = resolve_middle_label(record)
        generated = colorize_instance_map(instance_map)
        return [rgb, middle, generated], ["Image", middle_title, "Generated Instance Mask"], "derived_3col"

    fallback = colorize_instance_map(instance_map)
    return [rgb, fallback], ["Image", "Instance Mask"], "fallback_2col"


def process_record(index: int, record: dict, cfg: Config) -> dict:
    image_id = str(record.get("image_id", "")).strip()
    source = str(record.get("source", "")).strip()
    scene_family = str(record.get("scene_family", "")).strip()
    split_source = str(record.get("split_source", "")).strip()
    safe_name = sanitize_token(f"{index:04d}_{source}_{image_id}") + PANEL_EXT
    out_path = cfg.out_root / safe_name

    if out_path.exists() and not cfg.overwrite:
        return {
            "order_idx": index,
            "panel_name": safe_name,
            "panel_path": str(out_path),
            "image_id": image_id,
            "source": source,
            "scene_family": scene_family,
            "split_source": split_source,
            "num_queryable_instances": int(record.get("meta", {}).get("num_queryable_instances", 0) or 0),
            "mask_provenance": str(record.get("meta", {}).get("mask_provenance", "")),
            "panel_type": "existing",
            "status": "ok",
        }

    try:
        tiles, titles, panel_type = build_tiles_for_record(record, cfg.review_root)
        panel = build_panel(
            index=index,
            image_id=image_id,
            source=source,
            scene_family=scene_family,
            split_source=split_source,
            tiles=tiles,
            tile_titles=titles,
            tile_size=cfg.tile_size,
        )
        ensure_dir(cfg.out_root)
        panel.save(out_path, quality=cfg.jpeg_quality, optimize=False)
        status = "ok"
        error_text = ""
    except Exception as exc:
        panel_type = "error"
        error_text = str(exc)
        error_tile = placeholder_tile((cfg.tile_size, cfg.tile_size), "panel error")
        panel = build_panel(
            index=index,
            image_id=image_id,
            source=source,
            scene_family=scene_family,
            split_source=split_source,
            tiles=[error_tile],
            tile_titles=["Error"],
            tile_size=cfg.tile_size,
        )
        ensure_dir(cfg.out_root)
        panel.save(out_path, quality=cfg.jpeg_quality, optimize=False)
        status = "error"

    return {
        "order_idx": index,
        "panel_name": safe_name,
        "panel_path": str(out_path),
        "image_id": image_id,
        "source": source,
        "scene_family": scene_family,
        "split_source": split_source,
        "num_queryable_instances": int(record.get("meta", {}).get("num_queryable_instances", 0) or 0),
        "mask_provenance": str(record.get("meta", {}).get("mask_provenance", "")),
        "panel_type": panel_type,
        "status": status,
        "error": error_text,
    }


def write_manifest(path: Path, rows: List[dict]) -> None:
    fieldnames = [
        "order_idx",
        "panel_name",
        "panel_path",
        "image_id",
        "source",
        "scene_family",
        "split_source",
        "num_queryable_instances",
        "mask_provenance",
        "panel_type",
        "status",
        "error",
    ]
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    cfg = parse_args()
    annotations_path = cfg.review_root / "annotations.jsonl"
    if not annotations_path.exists():
        raise FileNotFoundError(f"annotations.jsonl not found: {annotations_path}")

    ensure_dir(cfg.out_root)
    records = read_jsonl(annotations_path)
    if cfg.max_images is not None:
        records = records[: cfg.max_images]

    manifest_rows: List[dict] = []
    print(f"[1/3] Loaded {len(records)} review records from {annotations_path}")
    print(f"[2/3] Generating visual panels into {cfg.out_root}")

    total = len(records)
    with ThreadPoolExecutor(max_workers=cfg.jobs) as executor:
        pending = {}
        next_index = 0
        finished = 0

        while next_index < total or pending:
            while next_index < total and len(pending) < cfg.jobs * 3:
                record = records[next_index]
                order_idx = next_index + 1
                future = executor.submit(process_record, order_idx, record, cfg)
                pending[future] = order_idx
                next_index += 1

            done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future, None)
                row = future.result()
                manifest_rows.append(row)
                finished += 1
                if finished % 100 == 0 or finished == total:
                    print(f"  processed {finished}/{total}")

    manifest_rows.sort(key=lambda row: int(row["order_idx"]))
    manifest_path = cfg.out_root / "manifest.csv"
    write_manifest(manifest_path, manifest_rows)

    status_counter = {}
    panel_counter = {}
    source_counter = {}
    for row in manifest_rows:
        status_counter[row["status"]] = status_counter.get(row["status"], 0) + 1
        panel_counter[row["panel_type"]] = panel_counter.get(row["panel_type"], 0) + 1
        source_counter[row["source"]] = source_counter.get(row["source"], 0) + 1

    summary = {
        "review_root": str(cfg.review_root),
        "out_root": str(cfg.out_root),
        "num_panels": len(manifest_rows),
        "tile_size": cfg.tile_size,
        "jpeg_quality": cfg.jpeg_quality,
        "by_status": dict(sorted(status_counter.items())),
        "by_panel_type": dict(sorted(panel_counter.items())),
        "by_source": dict(sorted(source_counter.items())),
    }
    write_json(cfg.out_root / "summary.json", summary)
    print(f"[3/3] Wrote manifest: {manifest_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
