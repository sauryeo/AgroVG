#!/usr/bin/env python3
r"""
Visualize uint16 pseudo instance masks from CropAndWeed.

Why this exists
---------------
The generated instance maps are uint16 label images:
  - 0 = background
  - 1..N = local instance ids

Most regular image viewers display these files as nearly black. This script
converts them into directly viewable RGB outputs:
  - colorized masks
  - RGB overlays on top of the original image
  - side-by-side panels: left = image, right = instance mask

Default paths
-------------
Dataset root:
  data/raw/CropAndWeed

Inputs:
  <dataset-root>\cropandweed_pseudo_instance\instance_maps

Outputs:
  <dataset-root>\cropandweed_pseudo_instance\visualized\color_masks
  <dataset-root>\cropandweed_pseudo_instance\visualized\overlay_masks
  <dataset-root>\cropandweed_pseudo_instance\visualized\side_by_side
"""

from __future__ import annotations

import argparse
import colorsys
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NORMALIZED_ROOT = Path(__file__).resolve().parent / "normalized"
if str(NORMALIZED_ROOT) not in sys.path:
    sys.path.insert(0, str(NORMALIZED_ROOT))

from cropandweed_to_normalized import (
    VALID_IMAGE_SUFFIXES,
    build_image_index,
    canonical_stem_from_name,
)


DEFAULT_DATASET_ROOT = Path("data/raw/CropAndWeed")


@dataclass
class Config:
    dataset_root: Path
    instance_root: Optional[Path]
    instance_maps_dir: Optional[Path]
    out_root: Optional[Path]
    mode: str
    alpha: float
    max_images: Optional[int]
    overwrite: bool
    no_boundaries: bool
    strict: bool


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Convert uint16 instance maps into directly viewable RGB images.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="CropAndWeed dataset root.",
    )
    parser.add_argument(
        "--instance-root",
        type=Path,
        default=None,
        help="Pseudo instance root. Defaults to <dataset-root>/cropandweed_pseudo_instance.",
    )
    parser.add_argument(
        "--instance-maps-dir",
        type=Path,
        default=None,
        help="Directory containing uint16 instance maps. Defaults to <instance-root>/instance_maps.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Visualization output root. Defaults to <instance-root>/visualized.",
    )
    parser.add_argument(
        "--mode",
        choices=["color", "overlay", "panel", "both", "all"],
        default="panel",
        help="Which visualizations to export.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.55,
        help="Overlay opacity for foreground instances.",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--no-boundaries", action="store_true", help="Do not draw white boundaries between instances.")
    parser.add_argument("--strict", action="store_true", help="Fail if an RGB source image is missing for overlay/panel mode.")
    args = parser.parse_args()
    return Config(
        dataset_root=args.dataset_root,
        instance_root=args.instance_root,
        instance_maps_dir=args.instance_maps_dir,
        out_root=args.out_root,
        mode=args.mode,
        alpha=float(args.alpha),
        max_images=args.max_images,
        overwrite=args.overwrite,
        no_boundaries=args.no_boundaries,
        strict=args.strict,
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_paths(cfg: Config) -> Tuple[Path, Path]:
    instance_root = cfg.instance_root or (cfg.dataset_root / "cropandweed_pseudo_instance")
    instance_maps_dir = cfg.instance_maps_dir or (instance_root / "instance_maps")
    out_root = cfg.out_root or (instance_root / "visualized")
    return instance_maps_dir, out_root


def discover_instance_maps(instance_maps_dir: Path) -> List[Path]:
    if not instance_maps_dir.exists():
        raise FileNotFoundError(f"Instance maps directory does not exist: {instance_maps_dir}")
    return sorted(p for p in instance_maps_dir.glob("*.png") if p.is_file())


def palette_for_ids(instance_ids: Sequence[int]) -> Dict[int, np.ndarray]:
    palette: Dict[int, np.ndarray] = {0: np.array([0, 0, 0], dtype=np.uint8)}
    golden_ratio = 0.6180339887498949
    for rank, instance_id in enumerate(sorted(instance_ids), start=1):
        hue = (rank * golden_ratio) % 1.0
        sat = 0.75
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


def colorize_instance_map(instance_map: np.ndarray, draw_boundaries: bool) -> np.ndarray:
    unique_ids = [int(x) for x in np.unique(instance_map) if int(x) > 0]
    palette = palette_for_ids(unique_ids)
    color = np.zeros((*instance_map.shape, 3), dtype=np.uint8)
    for instance_id in unique_ids:
        color[instance_map == instance_id] = palette[instance_id]
    if draw_boundaries:
        color[instance_boundaries(instance_map)] = np.array([255, 255, 255], dtype=np.uint8)
    return color


def blend_overlay(rgb: np.ndarray, color_mask: np.ndarray, instance_map: np.ndarray, alpha: float, draw_boundaries: bool) -> np.ndarray:
    overlay = rgb.astype(np.float32).copy()
    fg = instance_map > 0
    overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * color_mask[fg].astype(np.float32)
    if draw_boundaries:
        overlay[instance_boundaries(instance_map)] = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def rgb_image_roots(dataset_root: Path) -> List[Path]:
    roots: List[Path] = []
    for idx in range(1, 5):
        root = dataset_root / f"cropandweed_images{idx}of4"
        if root.exists():
            roots.append(root)
    return roots


def load_rgb_index(dataset_root: Path, need_rgb: bool, strict: bool) -> Dict[str, Path]:
    if not need_rgb:
        return {}
    roots = rgb_image_roots(dataset_root)
    if not roots:
        if strict:
            raise FileNotFoundError("No cropandweed_imagesXof4 roots found under dataset root.")
        return {}
    return build_image_index(roots, strict=False)


def stem_from_instance_map_name(path: Path) -> Optional[str]:
    name = path.stem
    if name.startswith("caw_"):
        name = name[4:]
    return canonical_stem_from_name(name)


def save_rgb(path: Path, arr: np.ndarray, overwrite: bool) -> None:
    ensure_dir(path.parent)
    if path.exists() and not overwrite:
        return
    Image.fromarray(arr, mode="RGB").save(path)


def mode_enabled(mode: str, target: str) -> bool:
    if mode == "all":
        return True
    if mode == "both":
        return target in {"color", "overlay"}
    return mode == target


def make_side_by_side_panel(rgb: np.ndarray, color_mask: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    gap = 16
    pad = 16
    title_h = 40
    canvas_w = pad + width + gap + width + pad
    canvas_h = pad + title_h + height + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 18, 18))
    canvas.paste(Image.fromarray(rgb, mode="RGB"), (pad, pad + title_h))
    canvas.paste(Image.fromarray(color_mask, mode="RGB"), (pad + width + gap, pad + title_h))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    left_label = "Image"
    right_label = "Instance Mask"
    label_y = pad + 10
    draw.text((pad, label_y), left_label, fill=(235, 235, 235), font=font)
    draw.text((pad + width + gap, label_y), right_label, fill=(235, 235, 235), font=font)

    divider_x = pad + width + gap // 2
    draw.line((divider_x, pad, divider_x, canvas_h - pad), fill=(80, 80, 80), width=2)
    return np.asarray(canvas)


def main() -> None:
    cfg = parse_args()
    instance_maps_dir, out_root = resolve_paths(cfg)
    draw_boundaries = not cfg.no_boundaries

    instance_maps = discover_instance_maps(instance_maps_dir)
    if cfg.max_images is not None:
        instance_maps = instance_maps[: cfg.max_images]

    need_rgb = any(mode_enabled(cfg.mode, x) for x in ["overlay", "panel"])
    rgb_index = load_rgb_index(cfg.dataset_root, need_rgb=need_rgb, strict=cfg.strict)

    color_dir = out_root / "color_masks"
    overlay_dir = out_root / "overlay_masks"
    panel_dir = out_root / "side_by_side"
    ensure_dir(out_root)
    if mode_enabled(cfg.mode, "color"):
        ensure_dir(color_dir)
    if mode_enabled(cfg.mode, "overlay"):
        ensure_dir(overlay_dir)
    if mode_enabled(cfg.mode, "panel"):
        ensure_dir(panel_dir)

    missing_rgb: List[str] = []
    for idx, instance_map_path in enumerate(instance_maps, start=1):
        instance_map = np.asarray(Image.open(instance_map_path))
        if instance_map.ndim != 2:
            raise ValueError(f"Expected single-channel instance map, got shape {instance_map.shape}: {instance_map_path}")

        color_mask = colorize_instance_map(instance_map, draw_boundaries=draw_boundaries)

        if mode_enabled(cfg.mode, "color"):
            save_rgb(color_dir / f"{instance_map_path.stem}_color.png", color_mask, overwrite=cfg.overwrite)

        if mode_enabled(cfg.mode, "overlay") or mode_enabled(cfg.mode, "panel"):
            cstem = stem_from_instance_map_name(instance_map_path)
            rgb_path = rgb_index.get(cstem) if cstem is not None else None
            if rgb_path is None:
                missing_rgb.append(instance_map_path.name)
                if cfg.strict:
                    raise FileNotFoundError(f"Missing RGB source image for {instance_map_path.name}")
            else:
                rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
                if mode_enabled(cfg.mode, "overlay"):
                    overlay = blend_overlay(
                        rgb=rgb,
                        color_mask=color_mask,
                        instance_map=instance_map,
                        alpha=cfg.alpha,
                        draw_boundaries=draw_boundaries,
                    )
                    save_rgb(overlay_dir / f"{instance_map_path.stem}_overlay.png", overlay, overwrite=cfg.overwrite)
                if mode_enabled(cfg.mode, "panel"):
                    panel = make_side_by_side_panel(rgb=rgb, color_mask=color_mask)
                    save_rgb(panel_dir / f"{instance_map_path.stem}_panel.png", panel, overwrite=cfg.overwrite)

        if idx % 250 == 0:
            print(f"processed {idx}/{len(instance_maps)}", flush=True)

    print(f"done: {len(instance_maps)} instance maps", flush=True)
    if mode_enabled(cfg.mode, "color"):
        print(f"color masks: {color_dir}", flush=True)
    if mode_enabled(cfg.mode, "overlay"):
        print(f"overlay masks: {overlay_dir}", flush=True)
    if mode_enabled(cfg.mode, "panel"):
        print(f"side-by-side panels: {panel_dir}", flush=True)
    if missing_rgb:
        print(f"missing RGB for {len(missing_rgb)} maps", flush=True)


if __name__ == "__main__":
    main()
