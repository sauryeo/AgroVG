#!/usr/bin/env python3
"""Sample a balanced T2 review/candidate pool from the merged T2 source pool."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

TOOL_ROOT = Path(__file__).resolve().parents[1]
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from t2_common import (
    choose_balanced_from_buckets,
    counter_to_sorted_dict,
    load_jsonl_by_image_id,
    materialize_file,
    parse_int,
    read_csv_rows,
    write_csv_rows,
    write_json,
    write_jsonl,
    largest_remainder_allocation,
)


DEFAULT_SOURCE_POOL_ROOT = Path("data/work/t2_source_pool")
DEFAULT_AUDIT_CSV = DEFAULT_SOURCE_POOL_ROOT / "02_table" / "audit_table.csv"
DEFAULT_OUT_ROOT = DEFAULT_SOURCE_POOL_ROOT / "03_t2_review_pool"

DEFAULT_SOURCE_BASE_WEIGHTS: Dict[str, int] = {
    # Review-pool default: keep crop_weed / fruit / plant_disease close to balanced.
    # At target_total=5000 this maps to:
    #   crop_weed      = 1700 (phenobench 900 + cropandweed 800)
    #   fruit          = 1700 (blueberry 700 + peach 700 + acfr 300)
    #   plant_disease  = 1600 (plantseg 1600)
    "phenobench": 900,
    "cropandweed": 800,
    "plantseg": 1600,
    "magefruits_blueberry": 700,
    "magefruits_peach": 700,
    "acfr_apples": 300,
}

DEFAULT_MULTI_FRACTION: Dict[str, float] = {
    "phenobench": 0.60,
    "cropandweed": 0.60,
    "plantseg": 0.45,
    "magefruits_blueberry": 0.65,
    "magefruits_peach": 0.65,
    "acfr_apples": 0.55,
}

DEFAULT_BUCKET_POLICY: Dict[str, Dict[str, List[str]]] = {
    "phenobench": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
    "cropandweed": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
    "plantseg": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
    "magefruits_blueberry": {
        "preferred": ["2-5", "6-20", "21-50"],
        "fallback": ["1", "51-100", ">100", "0"],
    },
    "magefruits_peach": {
        "preferred": ["2-5", "6-20", "21-50"],
        "fallback": ["1", "51-100", ">100", "0"],
    },
    "acfr_apples": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample a balanced T2 candidate pool for review.")
    parser.add_argument("--source-pool-root", type=Path, default=DEFAULT_SOURCE_POOL_ROOT, help="Merged T2 source pool root")
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT_CSV, help="audit_table.csv from step 02")
    parser.add_argument("--annotations-jsonl", type=Path, default=None, help="Optional path to source-pool annotations.jsonl")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Output directory for the sampled T2 pool")
    parser.add_argument("--target-total", type=int, default=5000, help="Target number of images to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--transfer", choices=["symlink", "copy", "hardlink"], default="hardlink")
    parser.add_argument("--include-natural-empty", action="store_true", help="Allow natural-empty images into the candidate pool")
    parser.add_argument("--strict", action="store_true", help="Fail if a source cannot satisfy its quota after filtering")
    return parser.parse_args()


def unique_by_image_id(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for row in rows:
        image_id = str(row["image_id"])
        if image_id in seen:
            continue
        out.append(row)
        seen.add(image_id)
    return out


def build_sample_summary(rows: List[Dict[str, Any]]) -> dict:
    by_source = defaultdict(Counter)
    by_scene = Counter()
    by_density = Counter()
    by_provenance = Counter()
    total_queryable = 0

    for row in rows:
        source = str(row["source"])
        scene = str(row["scene_family"])
        density = str(row["density_bucket"])
        provenance = str(row["mask_provenance"])
        by_source[source]["num_images"] += 1
        by_source[source]["num_queryable_instances"] += parse_int(row.get("num_queryable_instances", 0))
        by_source[source]["num_multi_ready_any"] += parse_int(row.get("multi_ready_any", 0))
        by_source[source][f"density::{density}"] += 1
        by_source[source][f"provenance::{provenance}"] += 1
        by_scene[scene] += 1
        by_density[density] += 1
        by_provenance[provenance] += 1
        total_queryable += parse_int(row.get("num_queryable_instances", 0))

    summary = {
        "num_images": len(rows),
        "num_queryable_instances": total_queryable,
        "by_scene_family": counter_to_sorted_dict(by_scene),
        "by_density_bucket": counter_to_sorted_dict(by_density),
        "by_mask_provenance": counter_to_sorted_dict(by_provenance),
        "by_source": {},
    }
    for source in sorted(by_source):
        counter = by_source[source]
        summary["by_source"][source] = {
            "num_images": int(counter["num_images"]),
            "num_queryable_instances": int(counter["num_queryable_instances"]),
            "num_multi_ready_any": int(counter["num_multi_ready_any"]),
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
    rng = random.Random(args.seed)

    source_pool_root = args.source_pool_root
    annotations_jsonl = args.annotations_jsonl or (source_pool_root / "annotations.jsonl")
    ann_by_id = load_jsonl_by_image_id(annotations_jsonl)
    rows = read_csv_rows(args.audit_csv)

    source_targets = largest_remainder_allocation(args.target_total, DEFAULT_SOURCE_BASE_WEIGHTS)
    filtered_rows: List[Dict[str, Any]] = []
    skipped = Counter()

    for row in rows:
        source = str(row.get("source", ""))
        if source not in source_targets:
            skipped[f"unknown_source::{source}"] += 1
            continue
        if not args.include_natural_empty and parse_int(row.get("natural_empty", 0)) == 1:
            skipped["natural_empty"] += 1
            continue
        if not args.include_natural_empty and parse_int(row.get("num_queryable_instances", 0)) <= 0:
            skipped["no_queryable_instances"] += 1
            continue
        filtered_rows.append(row)

    by_source_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in filtered_rows:
        by_source_rows[str(row["source"])].append(row)

    selected_rows: List[Dict[str, Any]] = []
    for source, target in source_targets.items():
        source_rows = by_source_rows.get(source, [])
        if not source_rows:
            message = f"No eligible rows for source={source}"
            if args.strict:
                raise ValueError(message)
            print(f"[WARN] {message}")
            continue

        policy = DEFAULT_BUCKET_POLICY.get(source, {"preferred": ["1", "2-5", "6-20"], "fallback": ["21-50", "51-100", ">100", "0"]})
        multi_fraction = float(DEFAULT_MULTI_FRACTION.get(source, 0.5))
        multi_target = int(round(target * multi_fraction))
        multi_pool = [row for row in source_rows if parse_int(row.get("multi_ready_any", 0)) == 1]
        general_pool = list(source_rows)

        chosen_multi = choose_balanced_from_buckets(
            multi_pool,
            min(len(multi_pool), multi_target),
            policy["preferred"],
            policy["fallback"],
            rng,
        )
        chosen_ids = {str(row["image_id"]) for row in chosen_multi}
        remaining_needed = max(0, target - len(chosen_multi))
        remaining_pool = [row for row in general_pool if str(row["image_id"]) not in chosen_ids]
        chosen_general = choose_balanced_from_buckets(
            remaining_pool,
            min(len(remaining_pool), remaining_needed),
            policy["preferred"],
            policy["fallback"],
            rng,
        )
        chosen = unique_by_image_id(chosen_multi + chosen_general)
        if len(chosen) < target and args.strict:
            raise ValueError(f"Source {source} could only provide {len(chosen)} / {target} samples after filtering.")
        selected_rows.extend(chosen)

    selected_rows = unique_by_image_id(selected_rows)
    if len(selected_rows) < args.target_total:
        deficit = args.target_total - len(selected_rows)
        selected_ids = {str(row["image_id"]) for row in selected_rows}
        remaining = [row for row in filtered_rows if str(row["image_id"]) not in selected_ids]
        remaining = sorted(
            remaining,
            key=lambda row: (
                Counter(r["source"] for r in selected_rows)[str(row["source"])],
                parse_int(row.get("provenance_priority", 99)),
                -parse_int(row.get("num_queryable_instances", 0)),
                str(row["image_id"]),
            ),
        )
        topup = choose_balanced_from_buckets(remaining, min(len(remaining), deficit), ["1", "2-5", "6-20", "21-50"], ["51-100", ">100", "0"], rng)
        selected_rows = unique_by_image_id(selected_rows + topup)

    if len(selected_rows) > args.target_total:
        selected_rows = choose_balanced_from_buckets(
            selected_rows,
            args.target_total,
            ["1", "2-5", "6-20", "21-50"],
            ["51-100", ">100", "0"],
            rng,
        )

    selected_rows.sort(key=lambda row: str(row["image_id"]))
    selected_ids = [str(row["image_id"]) for row in selected_rows]
    missing_annotations = [image_id for image_id in selected_ids if image_id not in ann_by_id]
    if missing_annotations:
        raise RuntimeError(f"Missing {len(missing_annotations)} annotation records in merged annotations.jsonl")

    sampled_records = [ann_by_id[image_id] for image_id in selected_ids]
    for rec in sampled_records:
        src_img = source_pool_root / str(rec["rgb_relpath"])
        src_mask = source_pool_root / str(rec["mask_relpath"])
        dst_img = args.out_root / str(rec["rgb_relpath"])
        dst_mask = args.out_root / str(rec["mask_relpath"])
        materialize_file(src_img, dst_img, args.transfer)
        materialize_file(src_mask, dst_mask, args.transfer)

    sampled_audit_csv = args.out_root / "sampled_audit_table.csv"
    review_sheet_csv = args.out_root / "review_sheet.csv"
    sampled_ann_jsonl = args.out_root / "annotations.jsonl"
    sample_policy_json = args.out_root / "sample_policy.json"
    sample_stats_json = args.out_root / "sample_stats.json"

    write_jsonl(sampled_ann_jsonl, sampled_records)
    write_csv_rows(sampled_audit_csv, selected_rows, selected_rows[0].keys() if selected_rows else [])

    review_rows = []
    for row in selected_rows:
        review_row = dict(row)
        review_row["review_decision"] = ""
        review_row["review_note"] = ""
        review_rows.append(review_row)
    write_csv_rows(review_sheet_csv, review_rows, list(review_rows[0].keys()) if review_rows else [])

    sample_policy = {
        "target_total": args.target_total,
        "seed": args.seed,
        "transfer": args.transfer,
        "include_natural_empty": bool(args.include_natural_empty),
        "source_targets": source_targets,
        "multi_fraction": DEFAULT_MULTI_FRACTION,
        "bucket_policy": DEFAULT_BUCKET_POLICY,
        "source_weights": DEFAULT_SOURCE_BASE_WEIGHTS,
        "skipped": dict(sorted(skipped.items())),
    }
    sample_stats = build_sample_summary(selected_rows)
    sample_stats["target_total"] = args.target_total
    sample_stats["realized_total"] = len(selected_rows)
    write_json(sample_policy_json, sample_policy)
    write_json(sample_stats_json, sample_stats)

    print("[DONE] sampled T2 review pool")
    print(f"  images       : {len(selected_rows)}")
    print(f"  annotations  : {sampled_ann_jsonl}")
    print(f"  audit        : {sampled_audit_csv}")
    print(f"  review sheet : {review_sheet_csv}")


if __name__ == "__main__":
    main()
