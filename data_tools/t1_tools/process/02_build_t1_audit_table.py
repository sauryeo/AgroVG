#!/usr/bin/env python3
"""
Build an image-level audit table from a merged T1 source pool annotations.jsonl.

Input
-----
A merged T1 source-pool annotations.jsonl where each line is one image record,
containing the image metadata and an ``instances`` list.

Expected per-image record (minimal schema)
-----------------------------------------
{
  "image_id": "...",
  "source": "cropandweed",
  "sensor_type": "ground",
  "scene_family": "crop_weed",
  "task_candidates": ["T1"],
  "annotation_type": "bbox",
  "rgb_relpath": "images/cropandweed/xxx.png",
  "width": 1920,
  "height": 1080,
  "group_id": "cropandweed::...",
  "split_source": "train",
  "meta": {...},
  "instances": [
     {
       "object_id": "...",
       "class_family_global": "weed",
       "class_coarse": "weed",
       "class_fine": "Goosefoot",
       "bbox_xyxy": [x1, y1, x2, y2],
       "ignore_for_query_generation": false,
       ...
     },
     ...
  ]
}

Output
------
<out_root>/
  audit_table.csv        # image-level table for filtering / balancing / sampling
  audit_summary.json     # compact summary for quick inspection

What the audit table contains
-----------------------------
One row per image, with fields useful for later benchmark sampling:
- source / scene_family / sensor_type / group_id / split_source
- num_instances / num_queryable_instances / num_ignore_instances
- is_empty / single_ready / multi_ready_any / multi_ready_same_family
- density_bucket
- present_global_families / absent_global_families
- dominant_global_family / dominant_fine_class
- mean / median / min / max bbox area ratios for queryable objects

Typical usage
-------------
python build_t1_audit_table.py \
  --annotations-jsonl /path/to/t1_source_pool/annotations.jsonl \
  --out-root /path/to/t1_source_pool/audit
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_TARGET_FAMILIES = [
    "crop",
    "weed",
    "fruit",
    "pest",
    "disease",
    "tree",
    "wheat_head",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an image-level audit table for T1 source-pool sampling.")
    parser.add_argument(
        "--annotations-jsonl",
        type=Path,
        default=Path("data/work/t1_source_pool/annotations.jsonl"),
        help="Merged T1 source-pool annotations.jsonl",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/work/t1_source_pool/02_table"),
        help="Output directory for audit_table.csv and audit_summary.json",
    )
    parser.add_argument(
        "--target-families",
        nargs="+",
        default=DEFAULT_TARGET_FAMILIES,
        help="Global families considered when computing absent families for empty-query candidates.",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="Encoding of the annotations JSONL (default: utf-8)",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def density_bucket(n: int) -> str:
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    if 2 <= n <= 5:
        return "2-5"
    if 6 <= n <= 20:
        return "6-20"
    if 21 <= n <= 50:
        return "21-50"
    if 51 <= n <= 100:
        return "51-100"
    return ">100"


def bbox_area_ratio(bbox_xyxy: Sequence[float], width: int, height: int) -> Optional[float]:
    if bbox_xyxy is None or len(bbox_xyxy) != 4 or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = bbox_xyxy
    w = max(0.0, float(x2) - float(x1))
    h = max(0.0, float(y2) - float(y1))
    if w <= 0 or h <= 0:
        return None
    return (w * h) / float(width * height)


def join_sorted(items: Iterable[str]) -> str:
    uniq = sorted({str(x) for x in items if str(x) != ""})
    return "|".join(uniq)


def most_common_or_none(counter: Counter) -> Optional[str]:
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def safe_get_instance_family(inst: Dict[str, Any]) -> str:
    fam = inst.get("class_family_global")
    if fam is None or fam == "":
        fam = inst.get("class_coarse", "unknown")
    return str(fam)


def build_row(rec: Dict[str, Any], target_families: Sequence[str]) -> Dict[str, Any]:
    image_id = str(rec.get("image_id", ""))
    source = str(rec.get("source", "unknown"))
    scene_family = str(rec.get("scene_family", rec.get("meta", {}).get("scene_family", "unknown")))
    sensor_type = str(rec.get("sensor_type", "unknown"))
    group_id = str(rec.get("group_id", image_id))
    split_source = str(rec.get("split_source", "unspecified"))
    width = int(rec.get("width", 0) or 0)
    height = int(rec.get("height", 0) or 0)
    rgb_relpath = str(rec.get("rgb_relpath", ""))

    instances = rec.get("instances", []) or []
    num_instances = len(instances)
    num_ignore = 0
    num_queryable = 0

    family_counter = Counter()
    coarse_counter = Counter()
    fine_counter = Counter()
    area_ratios: List[float] = []

    for inst in instances:
        ignore = bool(inst.get("ignore_for_query_generation", False))
        fam = safe_get_instance_family(inst)
        coarse = str(inst.get("class_coarse", fam))
        fine = str(inst.get("class_fine", coarse))
        if ignore:
            num_ignore += 1
            continue
        ar = bbox_area_ratio(inst.get("bbox_xyxy"), width, height)
        if ar is None:
            # If geometry is invalid, treat as ignored for query-generation purposes.
            num_ignore += 1
            continue
        num_queryable += 1
        family_counter[fam] += 1
        coarse_counter[coarse] += 1
        fine_counter[fine] += 1
        area_ratios.append(ar)

    is_empty = num_queryable == 0
    present_global_families = sorted(family_counter.keys())
    absent_global_families = sorted(set(target_families) - set(present_global_families))

    dominant_global_family = most_common_or_none(family_counter)
    dominant_coarse_class = most_common_or_none(coarse_counter)
    dominant_fine_class = most_common_or_none(fine_counter)

    single_ready = num_queryable >= 1
    multi_ready_any = num_queryable >= 2
    multi_ready_same_family = any(v >= 2 for v in family_counter.values())
    multi_ready_same_coarse = any(v >= 2 for v in coarse_counter.values())
    multi_ready_same_fine = any(v >= 2 for v in fine_counter.values())
    natural_empty = is_empty
    empty_candidate = natural_empty or len(absent_global_families) > 0

    if area_ratios:
        mean_area_ratio = sum(area_ratios) / len(area_ratios)
        median_area_ratio = median(area_ratios)
        min_area_ratio = min(area_ratios)
        max_area_ratio = max(area_ratios)
    else:
        mean_area_ratio = 0.0
        median_area_ratio = 0.0
        min_area_ratio = 0.0
        max_area_ratio = 0.0

    row = {
        "image_id": image_id,
        "source": source,
        "scene_family": scene_family,
        "sensor_type": sensor_type,
        "group_id": group_id,
        "split_source": split_source,
        "rgb_relpath": rgb_relpath,
        "width": width,
        "height": height,
        "num_instances": num_instances,
        "num_queryable_instances": num_queryable,
        "num_ignore_instances": num_ignore,
        "is_empty": int(is_empty),
        "natural_empty": int(natural_empty),
        "single_ready": int(single_ready),
        "multi_ready_any": int(multi_ready_any),
        "multi_ready_same_family": int(multi_ready_same_family),
        "multi_ready_same_coarse": int(multi_ready_same_coarse),
        "multi_ready_same_fine": int(multi_ready_same_fine),
        "empty_candidate": int(empty_candidate),
        "density_bucket": density_bucket(num_queryable),
        "num_present_global_families": len(present_global_families),
        "present_global_families": join_sorted(present_global_families),
        "absent_global_families": join_sorted(absent_global_families),
        "dominant_global_family": dominant_global_family or "",
        "dominant_coarse_class": dominant_coarse_class or "",
        "dominant_fine_class": dominant_fine_class or "",
        "num_distinct_coarse_classes": len(coarse_counter),
        "num_distinct_fine_classes": len(fine_counter),
        "mean_box_area_ratio": round(mean_area_ratio, 8),
        "median_box_area_ratio": round(median_area_ratio, 8),
        "min_box_area_ratio": round(min_area_ratio, 8),
        "max_box_area_ratio": round(max_area_ratio, 8),
    }
    return row


CSV_FIELDNAMES = [
    "image_id",
    "source",
    "scene_family",
    "sensor_type",
    "group_id",
    "split_source",
    "rgb_relpath",
    "width",
    "height",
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
    "mean_box_area_ratio",
    "median_box_area_ratio",
    "min_box_area_ratio",
    "max_box_area_ratio",
]


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def counter_to_sorted_dict(counter: Counter) -> Dict[str, int]:
    return {k: counter[k] for k in sorted(counter.keys())}


def build_summary(rows: List[Dict[str, Any]], target_families: Sequence[str]) -> Dict[str, Any]:
    by_source = defaultdict(Counter)
    by_scene_family = Counter()
    by_sensor_type = Counter()
    by_density_bucket = Counter()
    by_source_density = defaultdict(Counter)
    by_source_split = defaultdict(Counter)

    total_images = len(rows)
    total_empty = 0
    total_single_ready = 0
    total_multi_ready_any = 0
    total_multi_ready_same_family = 0
    total_empty_candidate = 0

    for r in rows:
        source = r["source"]
        scene_family = r["scene_family"]
        sensor_type = r["sensor_type"]
        density = r["density_bucket"]
        split = r["split_source"]

        by_source[source]["num_images"] += 1
        by_source[source]["num_queryable_instances"] += int(r["num_queryable_instances"])
        by_source[source]["num_empty_images"] += int(r["is_empty"])
        by_source[source]["single_ready"] += int(r["single_ready"])
        by_source[source]["multi_ready_any"] += int(r["multi_ready_any"])
        by_source[source]["empty_candidate"] += int(r["empty_candidate"])

        by_scene_family[scene_family] += 1
        by_sensor_type[sensor_type] += 1
        by_density_bucket[density] += 1
        by_source_density[source][density] += 1
        by_source_split[source][split] += 1

        total_empty += int(r["is_empty"])
        total_single_ready += int(r["single_ready"])
        total_multi_ready_any += int(r["multi_ready_any"])
        total_multi_ready_same_family += int(r["multi_ready_same_family"])
        total_empty_candidate += int(r["empty_candidate"])

    summary = {
        "num_images": total_images,
        "num_empty_images": total_empty,
        "num_single_ready": total_single_ready,
        "num_multi_ready_any": total_multi_ready_any,
        "num_multi_ready_same_family": total_multi_ready_same_family,
        "num_empty_candidate": total_empty_candidate,
        "target_families": list(target_families),
        "by_scene_family": counter_to_sorted_dict(by_scene_family),
        "by_sensor_type": counter_to_sorted_dict(by_sensor_type),
        "by_density_bucket": counter_to_sorted_dict(by_density_bucket),
        "by_source": {},
    }

    for source in sorted(by_source.keys()):
        d = by_source[source]
        summary["by_source"][source] = {
            "num_images": int(d["num_images"]),
            "num_queryable_instances": int(d["num_queryable_instances"]),
            "num_empty_images": int(d["num_empty_images"]),
            "num_single_ready": int(d["single_ready"]),
            "num_multi_ready_any": int(d["multi_ready_any"]),
            "num_empty_candidate": int(d["empty_candidate"]),
            "density_buckets": counter_to_sorted_dict(by_source_density[source]),
            "split_sources": counter_to_sorted_dict(by_source_split[source]),
        }
    return summary


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_root)

    rows: List[Dict[str, Any]] = []
    with args.annotations_jsonl.open("r", encoding=args.encoding) as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_idx} of {args.annotations_jsonl}: {e}") from e
            rows.append(build_row(rec, args.target_families))

    out_csv = args.out_root / "audit_table.csv"
    out_summary = args.out_root / "audit_summary.json"

    write_csv(out_csv, rows)
    summary = build_summary(rows, args.target_families)
    with out_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote audit table: {out_csv}")
    print(f"[DONE] Wrote summary    : {out_summary}")
    print(f"[INFO] images          : {summary['num_images']}")
    print(f"[INFO] single_ready    : {summary['num_single_ready']}")
    print(f"[INFO] multi_ready_any : {summary['num_multi_ready_any']}")
    print(f"[INFO] empty_candidate : {summary['num_empty_candidate']}")


if __name__ == "__main__":
    main()
