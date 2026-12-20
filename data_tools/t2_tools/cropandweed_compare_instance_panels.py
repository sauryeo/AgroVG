#!/usr/bin/env python3
r"""
Build 3-column comparison panels for CropAndWeed instance masks.

Columns:
  1. RGB image
  2. original instance mask (colorized)
  3. filtered instance mask (colorized)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cropandweed_visualize_instance_masks import (
    colorize_instance_map,
    ensure_dir,
    load_rgb_index,
    stem_from_instance_map_name,
)


DEFAULT_DATASET_ROOT = Path("data/raw/CropAndWeed")
DEFAULT_ORIGINAL_ROOT = DEFAULT_DATASET_ROOT / "cropandweed_pseudo_instance"
DEFAULT_FILTERED_ROOT = DEFAULT_DATASET_ROOT / "cropandweed_pseudo_instance_filtered_balanced"


@dataclass
class Config:
    dataset_root: Path
    original_root: Path
    filtered_root: Path
    out_dir: Optional[Path]
    max_images: Optional[int]
    overwrite: bool
    no_boundaries: bool
    strict: bool


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Create side-by-side comparison panels for instance masks.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL_ROOT)
    parser.add_argument("--filtered-root", type=Path, default=DEFAULT_FILTERED_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-boundaries", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    return Config(
        dataset_root=args.dataset_root,
        original_root=args.original_root,
        filtered_root=args.filtered_root,
        out_dir=args.out_dir,
        max_images=args.max_images,
        overwrite=args.overwrite,
        no_boundaries=args.no_boundaries,
        strict=args.strict,
    )


def discover_instance_maps(root: Path) -> Dict[str, Path]:
    maps_dir = root / "instance_maps"
    if not maps_dir.exists():
        raise FileNotFoundError(f"Instance maps directory does not exist: {maps_dir}")
    return {p.name: p for p in sorted(maps_dir.glob("*.png")) if p.is_file()}


def save_rgb(path: Path, arr: np.ndarray, overwrite: bool) -> None:
    ensure_dir(path.parent)
    if path.exists() and not overwrite:
        return
    Image.fromarray(arr, mode="RGB").save(path)


def count_instances(arr: np.ndarray) -> int:
    return int(np.sum(np.unique(arr) > 0))


def make_compare_panel(rgb: np.ndarray, original_mask: np.ndarray, filtered_mask: np.ndarray, original_count: int, filtered_count: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    gap = 16
    pad = 16
    title_h = 44
    canvas_w = pad + width + gap + width + gap + width + pad
    canvas_h = pad + title_h + height + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 18, 18))
    canvas.paste(Image.fromarray(rgb, mode="RGB"), (pad, pad + title_h))
    canvas.paste(Image.fromarray(original_mask, mode="RGB"), (pad + width + gap, pad + title_h))
    canvas.paste(Image.fromarray(filtered_mask, mode="RGB"), (pad + width + gap + width + gap, pad + title_h))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    label_y = pad + 10
    draw.text((pad, label_y), "Image", fill=(235, 235, 235), font=font)
    draw.text((pad + width + gap, label_y), f"Original Mask ({original_count})", fill=(235, 235, 235), font=font)
    draw.text((pad + width + gap + width + gap, label_y), f"Filtered Mask ({filtered_count})", fill=(235, 235, 235), font=font)

    divider1 = pad + width + gap // 2
    divider2 = pad + width + gap + width + gap // 2
    draw.line((divider1, pad, divider1, canvas_h - pad), fill=(80, 80, 80), width=2)
    draw.line((divider2, pad, divider2, canvas_h - pad), fill=(80, 80, 80), width=2)
    return np.asarray(canvas)


def main() -> None:
    cfg = parse_args()
    out_dir = cfg.out_dir or (cfg.filtered_root / "visualized_compare")
    draw_boundaries = not cfg.no_boundaries

    original_maps = discover_instance_maps(cfg.original_root)
    filtered_maps = discover_instance_maps(cfg.filtered_root)
    names = sorted(set(original_maps.keys()) & set(filtered_maps.keys()))
    if cfg.max_images is not None:
        names = names[: cfg.max_images]

    rgb_index = load_rgb_index(cfg.dataset_root, need_rgb=True, strict=cfg.strict)
    ensure_dir(out_dir)

    missing_rgb: List[str] = []
    for idx, name in enumerate(names, start=1):
        original_arr = np.asarray(Image.open(original_maps[name]))
        filtered_arr = np.asarray(Image.open(filtered_maps[name]))

        stem = stem_from_instance_map_name(original_maps[name])
        rgb_path = rgb_index.get(stem) if stem is not None else None
        if rgb_path is None:
            missing_rgb.append(name)
            if cfg.strict:
                raise FileNotFoundError(f"Missing RGB image for {name}")
            continue

        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        original_color = colorize_instance_map(original_arr, draw_boundaries=draw_boundaries)
        filtered_color = colorize_instance_map(filtered_arr, draw_boundaries=draw_boundaries)
        panel = make_compare_panel(
            rgb=rgb,
            original_mask=original_color,
            filtered_mask=filtered_color,
            original_count=count_instances(original_arr),
            filtered_count=count_instances(filtered_arr),
        )
        save_rgb(out_dir / name.replace(".png", "_compare.png"), panel, overwrite=cfg.overwrite)

        if idx % 100 == 0:
            print(f"processed {idx}/{len(names)}", flush=True)

    print(f"done: {len(names)} compare panels", flush=True)
    print(f"compare panels: {out_dir}", flush=True)
    if missing_rgb:
        print(f"missing RGB for {len(missing_rgb)} maps", flush=True)


if __name__ == "__main__":
    main()
