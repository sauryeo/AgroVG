#!/usr/bin/env python3
"""
Minimal ACFR apples instance-mask -> T2 normalized converter.

Expected inputs
---------------
Raw apples subset:
  <dataset_root>/
    images/
    segmentations/
    annotations/
    sets/

Generated instance source:
  <instance_root>/
    instance_maps/
    annotations.jsonl
    stats.json

Output
------
<out_root>/
  images/
  instance_maps/
  annotations.jsonl
  stats.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


DEFAULT_DATASET_ROOT = Path("data/raw/acfr-fruit-dataset/apples")
DEFAULT_INSTANCE_ROOT = Path("data/work/t2_instance_masks/acfr")
DEFAULT_OUT_ROOT = Path("data/normalized/t2/acfr")


@dataclass
class Config:
    dataset_root: Path
    instance_root: Path
    out_root: Path
    transfer: str
    overwrite: bool
    max_images: Optional[int]


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Normalize ACFR apples instance masks into the T2 format.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--instance-root", type=Path, default=DEFAULT_INSTANCE_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="hardlink",
        help="How to materialize images and instance maps into the normalized directory.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()
    return Config(
        dataset_root=args.dataset_root,
        instance_root=args.instance_root,
        out_root=args.out_root,
        transfer=args.transfer,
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


def load_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def main() -> None:
    cfg = parse_args()

    images_dir = cfg.out_root / "images"
    instance_maps_dir = cfg.out_root / "instance_maps"
    annotations_path = cfg.out_root / "annotations.jsonl"
    stats_path = cfg.out_root / "stats.json"
    ensure_dir(images_dir)
    ensure_dir(instance_maps_dir)

    source_records = load_jsonl(cfg.instance_root / "annotations.jsonl")
    source_stats = load_json(cfg.instance_root / "stats.json")
    if cfg.max_images is not None:
        source_records = source_records[: cfg.max_images]

    annotations: List[dict] = []
    split_counter: Counter[str] = Counter()
    stats_counter: Counter[str] = Counter()

    print("[1/3] Normalizing ACFR apples instance masks...", file=sys.stderr)
    for idx, record in enumerate(source_records, start=1):
        image_id = str(record["image_id"])
        split = str(record.get("split_source", "unspecified"))
        file_name = str(record["rgb_file_name"])
        raw_image_path = cfg.dataset_root / "images" / file_name
        raw_instance_map_path = cfg.instance_root / "instance_maps" / str(record["mask_file_name"])

        if not raw_image_path.exists():
            raise FileNotFoundError(f"Missing raw image: {raw_image_path}")
        if not raw_instance_map_path.exists():
            raise FileNotFoundError(f"Missing instance map: {raw_instance_map_path}")

        out_image_path = images_dir / file_name
        materialize_file(raw_image_path, out_image_path, cfg.transfer, cfg.overwrite)
        out_instance_map_path = instance_maps_dir / f"{image_id}.png"
        materialize_file(raw_instance_map_path, out_instance_map_path, cfg.transfer, cfg.overwrite)

        instances: List[dict] = []
        queryable_families = set()
        for src_instance in record.get("instances", []):
            if not bool(src_instance.get("ignore_for_query_generation", False)):
                queryable_families.add("apple")
                stats_counter["queryable_instances"] += 1
            instances.append(
                {
                    "object_id": str(src_instance["object_id"]),
                    "instance_local_id": int(src_instance["instance_local_id"]),
                    "source_instance_id": int(src_instance.get("source_instance_id", src_instance["instance_local_id"])),
                    "class_family_global": str(src_instance.get("class_family_global", "fruit")),
                    "class_coarse": "apple",
                    "class_fine": "apple",
                    "bbox_xyxy": src_instance.get("bbox_xyxy"),
                    "mask_bbox_xyxy": src_instance.get("mask_bbox_xyxy"),
                    "mask_area": int(src_instance.get("mask_area", 0)),
                    "mask_area_ratio": float(src_instance.get("mask_area_ratio", 0.0)),
                    "ignore_for_query_generation": bool(src_instance.get("ignore_for_query_generation", False)),
                    "raw_label_id": int(src_instance.get("raw_label_id", 1)),
                    "circle_center_xy": src_instance.get("circle_center_xy"),
                    "circle_radius": src_instance.get("circle_radius"),
                    "marker_seed_xy": src_instance.get("marker_seed_xy"),
                    "generation_mode": src_instance.get("generation_mode"),
                }
            )

        num_instances = len(instances)
        num_queryable = sum(1 for x in instances if not x["ignore_for_query_generation"])
        split_counter[split] += 1
        stats_counter["images"] += 1
        stats_counter["instances"] += num_instances

        annotations.append(
            {
                "image_id": image_id,
                "source": "acfr_apples",
                "sensor_type": "rgb",
                "scene_family": "orchard_fruit",
                "task_candidates": ["T2"],
                "annotation_type": "instance_mask",
                "rgb_relpath": f"images/{file_name}",
                "mask_relpath": f"instance_maps/{image_id}.png",
                "width": int(record["width"]),
                "height": int(record["height"]),
                "group_id": image_id,
                "split_source": split,
                "meta": {
                    "mask_encoding": "uint16_instance_map",
                    "mask_provenance": "binary_segmentation_seeded_by_circle_annotations",
                    "fruit_name": "apple",
                    "raw_image_path": str(raw_image_path),
                    "raw_instance_map_path": str(raw_instance_map_path),
                    "num_instances": num_instances,
                    "num_queryable_instances": num_queryable,
                    "queryable_families": sorted(queryable_families),
                    "query_capabilities": {
                        "can_single": num_queryable >= 1,
                        "can_multi": num_queryable >= 2,
                        "can_empty": True,
                    },
                    "source_instance_meta": record.get("meta", {}),
                },
                "instances": instances,
            }
        )

        if idx % 200 == 0:
            print(f"  processed {idx}/{len(source_records)} images", file=sys.stderr)

    annotations.sort(key=lambda x: x["image_id"])
    write_jsonl(annotations_path, annotations)

    stats = {
        "dataset_name": "ACFR Apples",
        "normalized_for": "T2 Generalized Instance Grounding (mask)",
        "annotation_type": "instance_mask",
        "mask_source": "binary segmentation + circle-seeded watershed",
        "mask_encoding": "uint16_instance_map",
        "mask_provenance": "binary_segmentation_seeded_by_circle_annotations",
        "output_files": {
            "images_dir": "images/",
            "instance_maps_dir": "instance_maps/",
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
        },
        "num_images": int(stats_counter["images"]),
        "num_instances": int(stats_counter["instances"]),
        "num_queryable_instances": int(stats_counter["queryable_instances"]),
        "split_hist": dict(sorted(split_counter.items())),
        "source_instance_stats": source_stats,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[2/3] Done.", file=sys.stderr)
    print(f"  images written: {stats['num_images']}", file=sys.stderr)
    print(f"  emitted instances: {stats['num_instances']}", file=sys.stderr)
    print(f"  output: {cfg.out_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
