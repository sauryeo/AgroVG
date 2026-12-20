#!/usr/bin/env python3
"""Build an image-level audit table for a merged T2 instance-mask source pool."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

TOOL_ROOT = Path(__file__).resolve().parents[1]
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from t2_common import (
    DEFAULT_TARGET_FAMILIES,
    bbox_area_ratio,
    compute_mask_fill_ratio,
    counter_to_sorted_dict,
    density_bucket,
    join_sorted,
    most_common_or_none,
    parse_float,
    parse_int,
    provenance_priority,
    read_jsonl,
    safe_instance_bbox,
    summarize_values,
    write_csv_rows,
    write_json,
)


DEFAULT_SOURCE_POOL_ROOT = Path("data/work/t2_source_pool")
DEFAULT_ANNOTATIONS = DEFAULT_SOURCE_POOL_ROOT / "annotations.jsonl"
DEFAULT_OUT_ROOT = DEFAULT_SOURCE_POOL_ROOT / "02_table"

CSV_FIELDNAMES = [
    "image_id",
    "source",
    "scene_family",
    "sensor_type",
    "group_id",
    "split_source",
    "rgb_relpath",
    "mask_relpath",
    "width",
    "height",
    "mask_provenance",
    "provenance_priority",
    "num_instances",
    "num_queryable_instances",
    "num_ignore_instances",
    "is_empty",
    "natural_empty",
    "single_ready",
    "multi_ready_any",
    "multi_ready_same_family",
    "multi_ready_same_coarse",
    "multi_ready_same_fine",
    "empty_candidate",
    "density_bucket",
    "num_present_global_families",
    "present_global_families",
    "absent_global_families",
    "dominant_global_family",
    "dominant_coarse_class",
    "dominant_fine_class",
    "num_distinct_coarse_classes",
    "num_distinct_fine_classes",
    "mean_mask_area_ratio",
    "median_mask_area_ratio",
    "min_mask_area_ratio",
    "max_mask_area_ratio",
    "mean_mask_fill_ratio",
    "median_mask_fill_ratio",
    "min_mask_fill_ratio",
    "max_mask_fill_ratio",
    "mean_box_area_ratio",
    "median_box_area_ratio",
    "min_box_area_ratio",
    "max_box_area_ratio",
    "num_small_masks",
    "small_mask_fraction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an image-level audit table for a merged T2 source pool.")
    parser.add_argument(
        "--annotations-jsonl",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
        help="Merged T2 source-pool annotations.jsonl",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for audit_table.csv and audit_summary.json",
    )
    parser.add_argument(
        "--target-families",
        nargs="+",
        default=DEFAULT_TARGET_FAMILIES,
        help="Global families considered when computing absent families for empty-query candidates.",
    )
    parser.add_argument(
        "--small-mask-threshold",
        type=float,
        default=0.001,
        help="Treat queryable instances smaller than this mask_area_ratio as small objects.",
    )
    return parser.parse_args()


def safe_get_instance_family(inst: Dict[str, Any]) -> str:
    family = inst.get("class_family_global")
    if family in (None, ""):
        family = inst.get("class_coarse", "unknown")
    return str(family)


def build_row(rec: Dict[str, Any], target_families: Sequence[str], small_mask_threshold: float) -> Dict[str, Any]:
    image_id = str(rec.get("image_id", ""))
    source = str(rec.get("source", "unknown"))
    scene_family = str(rec.get("scene_family", rec.get("meta", {}).get("scene_family", "unknown")))
    sensor_type = str(rec.get("sensor_type", "unknown"))
    group_id = str(rec.get("group_id", image_id))
    split_source = str(rec.get("split_source", "unspecified"))
    width = int(rec.get("width", 0) or 0)
    height = int(rec.get("height", 0) or 0)
    rgb_relpath = str(rec.get("rgb_relpath", ""))
    mask_relpath = str(rec.get("mask_relpath", ""))
    mask_provenance = str(rec.get("meta", {}).get("mask_provenance", "unknown"))

    instances = rec.get("instances", []) or []
    num_instances = len(instances)
    num_ignore = 0
    num_queryable = 0

    family_counter = Counter()
    coarse_counter = Counter()
    fine_counter = Counter()
    mask_area_ratios: List[float] = []
    mask_fill_ratios: List[float] = []
    box_area_ratios: List[float] = []
    num_small_masks = 0

    for inst in instances:
        if bool(inst.get("ignore_for_query_generation", False)):
            num_ignore += 1
            continue

        bbox = safe_instance_bbox(inst)
        if bbox is None:
            num_ignore += 1
            continue

        family = safe_get_instance_family(inst)
        coarse = str(inst.get("class_coarse", family))
        fine = str(inst.get("class_fine", coarse))
        mask_area_ratio = parse_float(inst.get("mask_area_ratio"), default=0.0)
        box_area_ratio = bbox_area_ratio(bbox, width, height) or 0.0
        fill_ratio = compute_mask_fill_ratio(inst)
        fill_ratio = float(fill_ratio) if fill_ratio is not None else 0.0

        num_queryable += 1
        family_counter[family] += 1
        coarse_counter[coarse] += 1
        fine_counter[fine] += 1
        mask_area_ratios.append(mask_area_ratio)
        mask_fill_ratios.append(fill_ratio)
        box_area_ratios.append(box_area_ratio)
        if mask_area_ratio < small_mask_threshold:
            num_small_masks += 1

    is_empty = num_queryable == 0
    present_global_families = sorted(family_counter.keys())
    absent_global_families = sorted(set(target_families) - set(present_global_families))

    mean_mask_area_ratio, median_mask_area_ratio, min_mask_area_ratio, max_mask_area_ratio = summarize_values(mask_area_ratios)
    mean_mask_fill_ratio, median_mask_fill_ratio, min_mask_fill_ratio, max_mask_fill_ratio = summarize_values(mask_fill_ratios)
    mean_box_area_ratio, median_box_area_ratio, min_box_area_ratio, max_box_area_ratio = summarize_values(box_area_ratios)

    row = {
        "image_id": image_id,
        "source": source,
        "scene_family": scene_family,
        "sensor_type": sensor_type,
        "group_id": group_id,
        "split_source": split_source,
        "rgb_relpath": rgb_relpath,
        "mask_relpath": mask_relpath,
        "width": width,
        "height": height,
        "mask_provenance": mask_provenance,
        "provenance_priority": provenance_priority(mask_provenance),
        "num_instances": num_instances,
        "num_queryable_instances": num_queryable,
        "num_ignore_instances": num_ignore,
        "is_empty": int(is_empty),
        "natural_empty": int(is_empty),
        "single_ready": int(num_queryable >= 1),
        "multi_ready_any": int(num_queryable >= 2),
        "multi_ready_same_family": int(any(v >= 2 for v in family_counter.values())),
        "multi_ready_same_coarse": int(any(v >= 2 for v in coarse_counter.values())),
        "multi_ready_same_fine": int(any(v >= 2 for v in fine_counter.values())),
        "empty_candidate": int(is_empty or len(absent_global_families) > 0),
        "density_bucket": density_bucket(num_queryable),
        "num_present_global_families": len(present_global_families),
        "present_global_families": join_sorted(present_global_families),
        "absent_global_families": join_sorted(absent_global_families),
        "dominant_global_family": most_common_or_none(family_counter) or "",
        "dominant_coarse_class": most_common_or_none(coarse_counter) or "",
        "dominant_fine_class": most_common_or_none(fine_counter) or "",
        "num_distinct_coarse_classes": len(coarse_counter),
        "num_distinct_fine_classes": len(fine_counter),
        "mean_mask_area_ratio": round(mean_mask_area_ratio, 8),
        "median_mask_area_ratio": round(median_mask_area_ratio, 8),
        "min_mask_area_ratio": round(min_mask_area_ratio, 8),
        "max_mask_area_ratio": round(max_mask_area_ratio, 8),
        "mean_mask_fill_ratio": round(mean_mask_fill_ratio, 8),
        "median_mask_fill_ratio": round(median_mask_fill_ratio, 8),
        "min_mask_fill_ratio": round(min_mask_fill_ratio, 8),
        "max_mask_fill_ratio": round(max_mask_fill_ratio, 8),
        "mean_box_area_ratio": round(mean_box_area_ratio, 8),
        "median_box_area_ratio": round(median_box_area_ratio, 8),
        "min_box_area_ratio": round(min_box_area_ratio, 8),
        "max_box_area_ratio": round(max_box_area_ratio, 8),
        "num_small_masks": num_small_masks,
        "small_mask_fraction": round((num_small_masks / num_queryable) if num_queryable > 0 else 0.0, 8),
    }
    return row


def build_summary(rows: List[Dict[str, Any]], target_families: Sequence[str], small_mask_threshold: float) -> Dict[str, Any]:
    by_source = defaultdict(Counter)
    by_scene_family = Counter()
    by_sensor_type = Counter()
    by_density_bucket = Counter()
    by_provenance = Counter()

    for row in rows:
        source = str(row["source"])
        scene_family = str(row["scene_family"])
        sensor_type = str(row["sensor_type"])
        density = str(row["density_bucket"])
        provenance = str(row["mask_provenance"])
        split = str(row["split_source"])

        by_source[source]["num_images"] += 1
        by_source[source]["num_queryable_instances"] += parse_int(row.get("num_queryable_instances", 0))
        by_source[source]["num_empty_images"] += parse_int(row.get("is_empty", 0))
        by_source[source]["single_ready"] += parse_int(row.get("single_ready", 0))
        by_source[source]["multi_ready_any"] += parse_int(row.get("multi_ready_any", 0))
        by_source[source]["empty_candidate"] += parse_int(row.get("empty_candidate", 0))
        by_source[source][f"split::{split}"] += 1
        by_source[source][f"density::{density}"] += 1
        by_source[source][f"provenance::{provenance}"] += 1

        by_scene_family[scene_family] += 1
        by_sensor_type[sensor_type] += 1
        by_density_bucket[density] += 1
        by_provenance[provenance] += 1

    summary = {
        "num_images": len(rows),
        "num_empty_images": sum(parse_int(row["is_empty"]) for row in rows),
        "num_single_ready": sum(parse_int(row["single_ready"]) for row in rows),
        "num_multi_ready_any": sum(parse_int(row["multi_ready_any"]) for row in rows),
        "num_multi_ready_same_family": sum(parse_int(row["multi_ready_same_family"]) for row in rows),
        "num_empty_candidate": sum(parse_int(row["empty_candidate"]) for row in rows),
        "num_queryable_instances": sum(parse_int(row["num_queryable_instances"]) for row in rows),
        "target_families": list(target_families),
        "small_mask_threshold": small_mask_threshold,
        "by_scene_family": counter_to_sorted_dict(by_scene_family),
        "by_sensor_type": counter_to_sorted_dict(by_sensor_type),
        "by_density_bucket": counter_to_sorted_dict(by_density_bucket),
        "by_mask_provenance": counter_to_sorted_dict(by_provenance),
        "by_source": {},
    }
    for source in sorted(by_source):
        counter = by_source[source]
        summary["by_source"][source] = {
            "num_images": int(counter["num_images"]),
            "num_queryable_instances": int(counter["num_queryable_instances"]),
            "num_empty_images": int(counter["num_empty_images"]),
            "num_single_ready": int(counter["single_ready"]),
            "num_multi_ready_any": int(counter["multi_ready_any"]),
            "num_empty_candidate": int(counter["empty_candidate"]),
            "split_hist": counter_to_sorted_dict(Counter({
                key.split("::", 1)[1]: counter[key] for key in counter if key.startswith("split::")
            })),
            "density_hist": counter_to_sorted_dict(Counter({
                key.split("::", 1)[1]: counter[key] for key in counter if key.startswith("density::")
            })),
            "provenance_hist": counter_to_sorted_dict(Counter({
                key.split("::", 1)[1]: counter[key] for key in counter if key.startswith("provenance::")
            })),
        }
    return summary


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.annotations_jsonl)
    rows = [build_row(rec, args.target_families, args.small_mask_threshold) for rec in records]
    rows.sort(key=lambda row: str(row["image_id"]))

    out_csv = args.out_root / "audit_table.csv"
    out_summary = args.out_root / "audit_summary.json"
    write_csv_rows(out_csv, rows, CSV_FIELDNAMES)
    write_json(out_summary, build_summary(rows, args.target_families, args.small_mask_threshold))

    print("[DONE] built T2 audit table")
    print(f"  images : {len(rows)}")
    print(f"  csv    : {out_csv}")
    print(f"  summary: {out_summary}")


if __name__ == "__main__":
    main()
