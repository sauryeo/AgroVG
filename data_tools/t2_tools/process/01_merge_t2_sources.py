#!/usr/bin/env python3
"""
Merge multiple normalized T2 sources into a unified instance-mask source pool.

Expected input for each source directory
----------------------------------------
<source_root>/
  images/
  instance_maps/
  annotations.jsonl
  stats.json           # optional

Expected record schema
----------------------
- annotation_type == "instance_mask"
- task_candidates contains "T2"
- rgb_relpath points to images/
- mask_relpath points to instance_maps/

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
import copy
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

TOOL_ROOT = Path(__file__).resolve().parents[1]
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from t2_common import (
    counter_to_sorted_dict,
    ensure_dir,
    materialize_file,
    provenance_priority,
    read_json,
    read_jsonl,
    safe_instance_bbox,
    sanitize_token,
    write_json,
    write_jsonl,
)


DEFAULT_SOURCE_DIRS = [
    Path("data/normalized/t2/phenobench"),
    Path("data/normalized/t2/magefruits"),
    Path("data/normalized/t2/cropandweed"),
    Path("data/normalized/t2/plantseg"),
    Path("data/normalized/t2/acfr"),
]
DEFAULT_OUT_ROOT = Path("data/work/t2_source_pool")

REQUIRED_IMAGE_KEYS = {
    "image_id",
    "source",
    "sensor_type",
    "scene_family",
    "task_candidates",
    "annotation_type",
    "rgb_relpath",
    "mask_relpath",
    "width",
    "height",
    "group_id",
    "split_source",
    "meta",
    "instances",
}

REQUIRED_INSTANCE_KEYS = {
    "object_id",
    "instance_local_id",
    "class_family_global",
    "class_coarse",
    "class_fine",
    "mask_area",
    "ignore_for_query_generation",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge normalized T2 sources into one instance-mask source pool.")
    parser.add_argument(
        "--source-dirs",
        type=Path,
        nargs="+",
        default=DEFAULT_SOURCE_DIRS,
        help="Normalized T2 source directories.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for the merged T2 source pool.",
    )
    parser.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="hardlink",
        help="How to materialize images and instance_maps into the merged pool.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output files if they already exist.")
    parser.add_argument("--strict", action="store_true", help="Fail immediately on malformed records.")
    return parser.parse_args()


def validate_record(record: dict, ann_path: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    missing_image_keys = [key for key in REQUIRED_IMAGE_KEYS if key not in record]
    if missing_image_keys:
        errors.append(f"missing image-level keys: {missing_image_keys}")
        return False, errors

    if record.get("annotation_type") != "instance_mask":
        errors.append(f"annotation_type must be 'instance_mask', got {record.get('annotation_type')!r}")
    if "T2" not in list(record.get("task_candidates", [])):
        errors.append(f"task_candidates does not include 'T2': {record.get('task_candidates')!r}")

    width = record.get("width")
    height = record.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        errors.append(f"invalid image size: width={width}, height={height}")
        return False, errors

    instances = record.get("instances")
    if not isinstance(instances, list):
        errors.append("instances must be a list")
        return False, errors

    seen_local_ids = set()
    for idx, inst in enumerate(instances):
        missing_instance_keys = [key for key in REQUIRED_INSTANCE_KEYS if key not in inst]
        if missing_instance_keys:
            errors.append(f"instance[{idx}] missing keys: {missing_instance_keys}")
            continue

        local_id = inst.get("instance_local_id")
        if local_id in seen_local_ids:
            errors.append(f"duplicate instance_local_id within image: {local_id}")
        seen_local_ids.add(local_id)

        if safe_instance_bbox(inst) is None and not bool(inst.get("ignore_for_query_generation", False)):
            errors.append(f"instance[{idx}] missing valid mask/bbox geometry for queryable instance")

        try:
            mask_area = float(inst.get("mask_area", 0))
        except Exception:
            mask_area = -1
        if mask_area < 0:
            errors.append(f"instance[{idx}] invalid mask_area: {inst.get('mask_area')!r}")

    if errors:
        errors.insert(0, f"record image_id={record.get('image_id')!r} in {ann_path}")
    return len(errors) == 0, errors


def merged_file_relpaths(source_token: str, record: dict) -> Tuple[str, str]:
    orig_image_id = str(record["image_id"])
    safe_id = sanitize_token(orig_image_id)
    image_ext = Path(str(record["rgb_relpath"])).suffix or ".png"
    rgb_relpath = f"images/{source_token}/{source_token}__{safe_id}{image_ext}"
    mask_relpath = f"instance_maps/{source_token}/{source_token}__{safe_id}.png"
    return rgb_relpath.replace("\\", "/"), mask_relpath.replace("\\", "/")


def merge_record(record: dict, source_root: Path) -> dict:
    merged = copy.deepcopy(record)
    source_token = sanitize_token(str(record.get("source", source_root.name)))
    orig_image_id = str(record["image_id"])
    orig_group_id = str(record.get("group_id", orig_image_id))
    merged_image_id = f"{source_token}::{orig_image_id}"

    rgb_relpath, mask_relpath = merged_file_relpaths(source_token, record)
    merged["image_id"] = merged_image_id
    merged["task_candidates"] = ["T2"]
    merged["rgb_relpath"] = rgb_relpath
    merged["mask_relpath"] = mask_relpath
    merged["group_id"] = f"{source_token}::{orig_group_id}"
    meta = merged.get("meta") if isinstance(merged.get("meta"), dict) else {}
    meta = dict(meta)
    meta["original_image_id"] = orig_image_id
    meta["original_group_id"] = orig_group_id
    meta["source_root"] = str(source_root)
    meta["provenance_priority"] = provenance_priority(meta.get("mask_provenance"))
    merged["meta"] = meta

    for inst in merged.get("instances", []):
        orig_object_id = str(inst.get("object_id", ""))
        inst["object_id"] = f"{merged_image_id}::{orig_object_id}"
        inst["source_object_id"] = orig_object_id

    return merged


def summarize_records(records: List[dict]) -> dict:
    by_source = defaultdict(Counter)
    by_scene = Counter()
    by_split = Counter()
    by_provenance = Counter()
    num_zero_instance_images = 0
    num_queryable_instances = 0
    num_images = len(records)
    num_instances = 0

    for rec in records:
        source = str(rec.get("source", "unknown"))
        scene = str(rec.get("scene_family", "unknown"))
        split = str(rec.get("split_source", "unspecified"))
        provenance = str(rec.get("meta", {}).get("mask_provenance", "unknown"))
        instances = rec.get("instances", []) or []
        queryable = sum(1 for inst in instances if not bool(inst.get("ignore_for_query_generation", False)))

        by_source[source]["num_images"] += 1
        by_source[source]["num_instances"] += len(instances)
        by_source[source]["num_queryable_instances"] += queryable
        by_source[source][f"split::{split}"] += 1
        by_source[source][f"provenance::{provenance}"] += 1
        by_scene[scene] += 1
        by_split[split] += 1
        by_provenance[provenance] += 1
        num_instances += len(instances)
        num_queryable_instances += queryable
        if not instances:
            num_zero_instance_images += 1

    summary = {
        "dataset_name": "T2 merged source pool",
        "annotation_type": "instance_mask",
        "num_images": num_images,
        "num_instances": num_instances,
        "num_queryable_instances": num_queryable_instances,
        "num_zero_instance_images": num_zero_instance_images,
        "by_scene_family": counter_to_sorted_dict(by_scene),
        "by_split_source": counter_to_sorted_dict(by_split),
        "by_mask_provenance": counter_to_sorted_dict(by_provenance),
        "by_source": {},
    }
    for source in sorted(by_source):
        counter = by_source[source]
        summary["by_source"][source] = {
            "num_images": int(counter["num_images"]),
            "num_instances": int(counter["num_instances"]),
            "num_queryable_instances": int(counter["num_queryable_instances"]),
            "split_hist": counter_to_sorted_dict(Counter({
                key.split("::", 1)[1]: counter[key] for key in counter if key.startswith("split::")
            })),
            "provenance_hist": counter_to_sorted_dict(Counter({
                key.split("::", 1)[1]: counter[key] for key in counter if key.startswith("provenance::")
            })),
        }
    return summary


def main() -> None:
    args = parse_args()
    out_root = args.out_root
    out_images_dir = out_root / "images"
    out_masks_dir = out_root / "instance_maps"
    out_ann_path = out_root / "annotations.jsonl"
    out_stats_path = out_root / "stats.json"
    ensure_dir(out_images_dir)
    ensure_dir(out_masks_dir)

    merged_records: List[dict] = []
    seen_image_ids = set()
    source_load_stats = {}

    for source_root in args.source_dirs:
        ann_path = source_root / "annotations.jsonl"
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing annotations.jsonl: {ann_path}")

        source_records = read_jsonl(ann_path)
        source_stats = read_json(source_root / "stats.json")
        source_load_stats[str(source_root)] = {
            "num_records": len(source_records),
            "stats_summary": source_stats,
        }

        print(f"[INFO] merging {source_root} ({len(source_records)} records)", file=sys.stderr)
        for record in source_records:
            ok, errors = validate_record(record, ann_path)
            if not ok:
                if args.strict:
                    raise ValueError("\n".join(errors))
                print("[WARN] skipping malformed record:", file=sys.stderr)
                for err in errors:
                    print(f"  - {err}", file=sys.stderr)
                continue

            merged = merge_record(record, source_root)
            merged_image_id = merged["image_id"]
            if merged_image_id in seen_image_ids:
                message = f"Duplicate merged image_id after prefixing: {merged_image_id}"
                if args.strict:
                    raise ValueError(message)
                print(f"[WARN] {message}; skipping", file=sys.stderr)
                continue
            seen_image_ids.add(merged_image_id)

            src_img = source_root / str(record["rgb_relpath"])
            src_mask = source_root / str(record["mask_relpath"])
            dst_img = out_root / str(merged["rgb_relpath"])
            dst_mask = out_root / str(merged["mask_relpath"])
            if not src_img.exists():
                raise FileNotFoundError(f"Missing source image for {merged_image_id}: {src_img}")
            if not src_mask.exists():
                raise FileNotFoundError(f"Missing source mask for {merged_image_id}: {src_mask}")

            materialize_file(src_img, dst_img, args.transfer, overwrite=args.overwrite)
            materialize_file(src_mask, dst_mask, args.transfer, overwrite=args.overwrite)
            merged_records.append(merged)

    merged_records.sort(key=lambda rec: str(rec["image_id"]))
    write_jsonl(out_ann_path, merged_records)

    stats = summarize_records(merged_records)
    stats["source_load_stats"] = source_load_stats
    stats["merge_policy"] = {
        "transfer": args.transfer,
        "image_id_prefix_rule": "<source>::<original_image_id>",
        "group_id_prefix_rule": "<source>::<original_group_id>",
        "relpaths": {
            "rgb": "images/<source>/<source>__<safe_image_id>.<ext>",
            "mask": "instance_maps/<source>/<source>__<safe_image_id>.png",
        },
    }
    write_json(out_stats_path, stats)

    print("[DONE] merged T2 source pool", file=sys.stderr)
    print(f"  images : {stats['num_images']}", file=sys.stderr)
    print(f"  insts  : {stats['num_instances']}", file=sys.stderr)
    print(f"  output : {out_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
