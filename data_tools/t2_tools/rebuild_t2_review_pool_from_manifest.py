#!/usr/bin/env python3
"""
Rebuild a T2 review pool from a legacy visual manifest.

Use case
--------
When an earlier 5000-image review pool has already been partially reviewed,
the easiest recovery path is:
  1. keep the exact old 5000-image membership and order
  2. rematerialize the current image/mask payloads from the latest merged source pool
  3. prefill `review_decision=drop` for panels that were deleted from the old
     visual-review folder

This script performs that recovery.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from t2_common import (
    counter_to_sorted_dict,
    ensure_dir,
    load_jsonl_by_image_id,
    materialize_file,
    read_csv_rows,
    write_csv_rows,
    write_json,
    write_jsonl,
)


DEFAULT_SOURCE_POOL_ROOT = Path("data/work/t2_source_pool")
DEFAULT_AUDIT_CSV = DEFAULT_SOURCE_POOL_ROOT / "02_table" / "audit_table.csv"
DEFAULT_OLD_VISUAL_ROOT = Path("data/work/t2_source_pool_legacy/03_t2_review_pool_visual")
DEFAULT_OLD_MANIFEST_CSV = DEFAULT_OLD_VISUAL_ROOT / "manifest.csv"
DEFAULT_OUT_ROOT = DEFAULT_SOURCE_POOL_ROOT / "03_t2_review_pool_legacy5000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild a legacy-ordered T2 review pool from an old visual manifest.")
    parser.add_argument("--source-pool-root", type=Path, default=DEFAULT_SOURCE_POOL_ROOT, help="Merged T2 source pool root.")
    parser.add_argument("--annotations-jsonl", type=Path, default=None, help="Optional override for source-pool annotations.jsonl.")
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT_CSV, help="Current audit_table.csv.")
    parser.add_argument("--old-visual-root", type=Path, default=DEFAULT_OLD_VISUAL_ROOT, help="Old visual-review folder.")
    parser.add_argument("--old-manifest-csv", type=Path, default=DEFAULT_OLD_MANIFEST_CSV, help="Legacy manifest.csv.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Output directory for the rebuilt review pool.")
    parser.add_argument("--transfer", choices=["symlink", "copy", "hardlink"], default="hardlink")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite files in the rebuilt review pool if they already exist.")
    parser.add_argument(
        "--prefill-drop-from-old-deletions",
        action="store_true",
        help="If set, files missing from the old visual folder are prefilled as review_decision=drop.",
    )
    return parser.parse_args()


def key_for_row(source: str, image_id: str) -> str:
    return f"{source}||{image_id}"


def normalize_panel_name(name: str) -> str:
    stem = Path(name).stem
    if len(stem) > 5 and stem[:4].isdigit() and stem[4] == "_":
        return stem[5:]
    return stem


def load_existing_visual_name_keys(old_visual_root: Path) -> set[str]:
    keys: set[str] = set()
    for path in old_visual_root.glob("*.jpg"):
        keys.add(normalize_panel_name(path.name))
    return keys


def build_pool_stats(rows: Sequence[Dict[str, str]]) -> dict:
    by_source = Counter()
    by_scene_family = Counter()
    by_mask_provenance = Counter()
    total_queryable = 0
    prefilled_drop = 0

    for row in rows:
        by_source[str(row.get("source", ""))] += 1
        by_scene_family[str(row.get("scene_family", ""))] += 1
        by_mask_provenance[str(row.get("mask_provenance", ""))] += 1
        try:
            total_queryable += int(float(str(row.get("num_queryable_instances", 0) or 0)))
        except Exception:
            pass
        if str(row.get("review_decision", "")).strip().lower() == "drop":
            prefilled_drop += 1

    return {
        "num_images": len(rows),
        "num_queryable_instances": total_queryable,
        "num_prefilled_drop": prefilled_drop,
        "by_source": counter_to_sorted_dict(by_source),
        "by_scene_family": counter_to_sorted_dict(by_scene_family),
        "by_mask_provenance": counter_to_sorted_dict(by_mask_provenance),
    }


def main() -> None:
    args = parse_args()

    source_pool_root = args.source_pool_root
    annotations_jsonl = args.annotations_jsonl or (source_pool_root / "annotations.jsonl")
    if not annotations_jsonl.exists():
        raise FileNotFoundError(f"Source-pool annotations not found: {annotations_jsonl}")
    if not args.audit_csv.exists():
        raise FileNotFoundError(f"audit_table.csv not found: {args.audit_csv}")
    if not args.old_manifest_csv.exists():
        raise FileNotFoundError(f"Old manifest.csv not found: {args.old_manifest_csv}")
    if not args.old_visual_root.exists():
        raise FileNotFoundError(f"Old visual root not found: {args.old_visual_root}")

    print(f"[1/4] Loading source pool annotations: {annotations_jsonl}")
    ann_by_id = load_jsonl_by_image_id(annotations_jsonl)

    print(f"[2/4] Loading audit table and legacy manifest")
    audit_rows = read_csv_rows(args.audit_csv)
    audit_by_id: Dict[str, Dict[str, str]] = {}
    for row in audit_rows:
        image_id = str(row.get("image_id", "")).strip()
        if image_id:
            audit_by_id[image_id] = row

    manifest_rows = read_csv_rows(args.old_manifest_csv)
    manifest_rows.sort(key=lambda row: int(str(row.get("order_idx", "0") or 0)))
    old_visual_existing = load_existing_visual_name_keys(args.old_visual_root)

    out_root = args.out_root
    images_dir = out_root / "images"
    masks_dir = out_root / "instance_maps"
    ensure_dir(images_dir)
    ensure_dir(masks_dir)

    sampled_records: List[dict] = []
    sampled_audit_rows: List[Dict[str, str]] = []
    review_rows: List[Dict[str, str]] = []
    legacy_missing_from_current: List[str] = []
    legacy_deleted_prefilled = 0

    print(f"[3/4] Materializing legacy-ordered review pool into {out_root}")
    for idx, manifest_row in enumerate(manifest_rows, start=1):
        image_id = str(manifest_row.get("image_id", "")).strip()
        source = str(manifest_row.get("source", "")).strip()
        if not image_id:
            continue

        record = ann_by_id.get(image_id)
        if record is None:
            legacy_missing_from_current.append(image_id)
            continue

        audit_row = dict(audit_by_id.get(image_id, {}))
        if not audit_row:
            raise KeyError(f"Missing audit row for image_id={image_id}")

        src_img = source_pool_root / str(record["rgb_relpath"])
        src_mask = source_pool_root / str(record["mask_relpath"])
        dst_img = out_root / str(record["rgb_relpath"])
        dst_mask = out_root / str(record["mask_relpath"])
        if not src_img.exists():
            raise FileNotFoundError(f"Missing source image for {image_id}: {src_img}")
        if not src_mask.exists():
            raise FileNotFoundError(f"Missing source mask for {image_id}: {src_mask}")

        materialize_file(src_img, dst_img, args.transfer, overwrite=args.overwrite)
        materialize_file(src_mask, dst_mask, args.transfer, overwrite=args.overwrite)

        sampled_records.append(record)

        panel_name = str(manifest_row.get("panel_name", "")).strip()
        panel_name_key = normalize_panel_name(panel_name) if panel_name else ""
        was_deleted_in_old_visual = bool(panel_name_key and panel_name_key not in old_visual_existing)

        audit_row["legacy_order_idx"] = str(idx)
        audit_row["legacy_panel_name"] = panel_name
        audit_row["legacy_visual_state"] = "deleted" if was_deleted_in_old_visual else "present"
        sampled_audit_rows.append(audit_row)

        review_row = dict(audit_row)
        if args.prefill_drop_from_old_deletions and was_deleted_in_old_visual:
            review_row["review_decision"] = "drop"
            review_row["review_note"] = "prefilled_from_old_visual_deletion"
            legacy_deleted_prefilled += 1
        else:
            review_row["review_decision"] = ""
            review_row["review_note"] = ""
        review_rows.append(review_row)

        if idx % 250 == 0:
            print(f"  materialized {idx}/{len(manifest_rows)}")

    if legacy_missing_from_current:
        raise RuntimeError(
            f"{len(legacy_missing_from_current)} legacy rows are missing from the current source pool; "
            f"examples={legacy_missing_from_current[:10]}"
        )

    annotations_path = out_root / "annotations.jsonl"
    audit_path = out_root / "sampled_audit_table.csv"
    review_path = out_root / "review_sheet.csv"
    policy_path = out_root / "sample_policy.json"
    stats_path = out_root / "sample_stats.json"
    dropped_ids_path = out_root / "prefilled_drop_from_old_visual.csv"

    write_jsonl(annotations_path, sampled_records)
    write_csv_rows(audit_path, sampled_audit_rows, list(sampled_audit_rows[0].keys()) if sampled_audit_rows else [])
    write_csv_rows(review_path, review_rows, list(review_rows[0].keys()) if review_rows else [])

    drop_rows = [row for row in review_rows if str(row.get("review_decision", "")).strip().lower() == "drop"]
    write_csv_rows(dropped_ids_path, drop_rows, list(drop_rows[0].keys()) if drop_rows else list(review_rows[0].keys()))

    sample_policy = {
        "rebuilt_from": "legacy_manifest",
        "legacy_manifest_csv": str(args.old_manifest_csv),
        "old_visual_root": str(args.old_visual_root),
        "source_pool_root": str(source_pool_root),
        "transfer": args.transfer,
        "prefill_drop_from_old_deletions": bool(args.prefill_drop_from_old_deletions),
        "legacy_target_total": len(manifest_rows),
        "realized_total": len(sampled_records),
        "num_prefilled_drop": legacy_deleted_prefilled,
    }
    write_json(policy_path, sample_policy)
    write_json(stats_path, build_pool_stats(review_rows))

    print(f"[4/4] Done.")
    print(f"  images       : {len(sampled_records)}")
    print(f"  annotations  : {annotations_path}")
    print(f"  audit        : {audit_path}")
    print(f"  review sheet : {review_path}")
    if args.prefill_drop_from_old_deletions:
        print(f"  prefilled drop rows : {legacy_deleted_prefilled}")


if __name__ == "__main__":
    main()
