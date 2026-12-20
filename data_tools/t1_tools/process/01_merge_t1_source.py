#!/usr/bin/env python3
"""
Merge multiple T1-normalized sources into a single unified T1 source pool.

Expected input for each source directory
----------------------------------------
<source_root>/
  images/
  annotations.jsonl
  stats.json           # optional, only used for sanity / provenance

This script assumes each per-source converter already normalized the raw dataset
into the same minimal T1 schema:
  - one line per image in annotations.jsonl
  - each line contains all bbox instances for that image
  - rgb_relpath points to the per-source images/ directory

Output
------
<out_root>/
  images/
    <source_name>/...  # symlink/copy/hardlink materialized images
  annotations.jsonl
  stats.json

Design goals
------------
- Keep the merged result minimal and easy to understand.
- Do not create extra manifests unless strictly necessary.
- Preserve the per-image records and per-instance records exactly as much as possible.
- Only rewrite the fields that must change in the merged pool:
    * rgb_relpath
    * group_id (prefixed with source to avoid cross-source collisions)
    * meta.original_group_id (for provenance)

Typical workflow
----------------
1. Normalize each source independently.
2. Merge them into one T1 source pool using this script.
3. Inspect stats.json and spot-check a few samples.
4. Build the final benchmark subset from this merged source pool.
5. Generate T1 queries (single / multi / empty) on top of the merged pool.

Usage
-----
python merge_t1_source.py \
  --source-dirs \
    /path/to/normalized/cropandweed_t1 \
    /path/to/normalized/phenobench_t1 \
    /path/to/normalized/minneapple_t1 \
    /path/to/normalized/ip102_detection_t1 \
    /path/to/normalized/oam_tcd_t1 \
    /path/to/normalized/gwhd2021_t1 \
    /path/to/normalized/acfr_t1 \
    /path/to/normalized/plantseg_t1 \
  --out-root /path/to/t1_source_pool \
  --transfer symlink
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


REQUIRED_IMAGE_KEYS = {
    "image_id",
    "source",
    "sensor_type",
    "scene_family",
    "task_candidates",
    "annotation_type",
    "rgb_relpath",
    "width",
    "height",
    "group_id",
    "split_source",
    "meta",
    "instances",
}

REQUIRED_INSTANCE_KEYS = {
    "object_id",
    "class_family_global",
    "class_coarse",
    "class_fine",
    "bbox_xyxy",
    "ignore_for_query_generation",
    "stem_xy",
    "raw_label_id",
}


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multiple normalized T1 sources into one unified source pool.")
    parser.add_argument(
        "--source-dirs",
        type=Path,
        nargs="+",
        default=[
            Path("data/normalized/t1/acfr-fruit"),
            Path("data/normalized/t1/cropandweed"),
            Path("data/normalized/t1/gwhd2021"),
            Path("data/normalized/t1/ip102"),
            Path("data/normalized/t1/minneapple"),
            Path("data/normalized/t1/oam_tcd"),
            Path("data/normalized/t1/plantseg"),
            Path("data/normalized/t1/phenobench"),
        ],
        help="List of normalized T1 source directories (each containing images/ and annotations.jsonl).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/work/t1_source_pool"),
        help="Output directory for the merged T1 source pool.",
    )
    parser.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="symlink",
        help="How to materialize images into the merged images/ directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files / image links if they already exist.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately on malformed records or missing images.",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL in {path} at line {idx}: {exc}") from exc
    return records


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

    # symlink
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def is_bbox_valid(bbox: List[int], width: int, height: int) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
    except (TypeError, ValueError):
        return False
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return False
    if x2 > width or y2 > height:
        return False
    return True


def validate_record(record: dict, ann_path: Path, strict: bool) -> Tuple[bool, List[str]]:
    errors: List[str] = []

    missing_image_keys = [k for k in REQUIRED_IMAGE_KEYS if k not in record]
    if missing_image_keys:
        errors.append(f"missing image-level keys: {missing_image_keys}")
        return False, errors

    if record.get("annotation_type") != "bbox":
        errors.append(f"annotation_type must be 'bbox', got {record.get('annotation_type')!r}")

    if "T1" not in record.get("task_candidates", []):
        errors.append(f"task_candidates does not include 'T1': {record.get('task_candidates')!r}")

    width = record.get("width")
    height = record.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        errors.append(f"invalid image size: width={width}, height={height}")
        return False, errors

    instances = record.get("instances")
    if not isinstance(instances, list):
        errors.append("instances must be a list")
        return False, errors

    seen_obj_ids = set()
    for idx, ins in enumerate(instances):
        missing_instance_keys = [k for k in REQUIRED_INSTANCE_KEYS if k not in ins]
        if missing_instance_keys:
            errors.append(f"instance[{idx}] missing keys: {missing_instance_keys}")
            continue

        obj_id = ins.get("object_id")
        if obj_id in seen_obj_ids:
            errors.append(f"duplicate object_id within image: {obj_id}")
        seen_obj_ids.add(obj_id)

        bbox = ins.get("bbox_xyxy")
        if not is_bbox_valid(bbox, width, height):
            errors.append(f"invalid bbox for object_id={obj_id}: {bbox}")

    if errors and strict:
        raise ValueError(f"Invalid record in {ann_path}: image_id={record.get('image_id')} -> {'; '.join(errors)}")
    return len(errors) == 0, errors


def should_skip_record_by_policy(record: dict) -> Tuple[bool, str]:
    """
    Source-specific sanitation rules applied during merge.
    """
    source = str(record.get("source", "")).strip().lower()
    if source != "acfr":
        return False, ""

    image_id = str(record.get("image_id", "")).strip().lower()
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    fruit_subset = str(meta.get("fruit_subset", "")).strip().lower()
    if fruit_subset == "mangoes":
        return True, "acfr_mango_subset_excluded"
    if image_id.startswith("acfr_mangoes_"):
        return True, "acfr_mango_subset_excluded"

    for ins in record.get("instances", []):
        fine = str(ins.get("class_fine", "")).strip().lower()
        if fine == "mango":
            return True, "acfr_mango_subset_excluded"
    return False, ""


# -----------------------------------------------------------------------------
# Merge logic
# -----------------------------------------------------------------------------

def source_layout_ok(source_dir: Path) -> Tuple[Path, Path, Path | None]:
    ann = source_dir / "annotations.jsonl"
    imgs = source_dir / "images"
    stats = source_dir / "stats.json"
    if not ann.exists():
        raise FileNotFoundError(f"Missing annotations.jsonl under {source_dir}")
    if not imgs.exists():
        raise FileNotFoundError(f"Missing images/ under {source_dir}")
    return ann, imgs, stats if stats.exists() else None


def merge_sources(source_dirs: List[Path], out_root: Path, transfer: str, overwrite: bool, strict: bool) -> None:
    out_images_root = out_root / "images"
    out_ann_path = out_root / "annotations.jsonl"
    out_stats_path = out_root / "stats.json"
    ensure_dir(out_images_root)

    if out_ann_path.exists() and not overwrite:
        raise FileExistsError(f"{out_ann_path} already exists. Use --overwrite to rebuild.")

    merged_records: List[dict] = []

    global_image_ids: set[str] = set()
    global_object_ids: set[str] = set()

    bad_records = 0
    missing_images = 0

    source_image_counter = Counter()
    source_instance_counter = Counter()
    source_queryable_counter = Counter()
    scene_family_counter = Counter()
    sensor_type_counter = Counter()
    family_counter = Counter()
    coarse_counter = Counter()
    fine_counter = Counter()
    split_counter = Counter()
    empty_image_counter = Counter()
    policy_skip_counter = Counter()

    per_source_stats: Dict[str, dict] = defaultdict(lambda: {
        "num_images": 0,
        "num_instances": 0,
        "num_queryable_instances": 0,
        "num_empty_images": 0,
        "scene_families": Counter(),
        "sensor_types": Counter(),
        "split_sources": Counter(),
        "families": Counter(),
        "coarse_classes": Counter(),
    })

    for source_dir in source_dirs:
        ann_path, _, stats_path = source_layout_ok(source_dir)
        records = read_jsonl(ann_path)
        print(f"[INFO] Merging {source_dir} ({len(records)} image records)", file=sys.stderr)

        for record in records:
            ok, errors = validate_record(record, ann_path, strict)
            if not ok:
                bad_records += 1
                if errors:
                    print(f"[WARN] Skipping malformed record image_id={record.get('image_id')}: {'; '.join(errors)}", file=sys.stderr)
                continue

            skip_record, skip_reason = should_skip_record_by_policy(record)
            if skip_record:
                policy_skip_counter[skip_reason] += 1
                continue

            image_id = record["image_id"]
            source_name = record["source"]
            object_ids = [ins["object_id"] for ins in record["instances"]]

            if image_id in global_image_ids:
                raise RuntimeError(f"Duplicate image_id across sources: {image_id}")
            dup_obj = [oid for oid in object_ids if oid in global_object_ids]
            if dup_obj:
                raise RuntimeError(f"Duplicate object_id across sources in image {image_id}: {dup_obj[:5]}")

            src_img_path = source_dir / record["rgb_relpath"]
            if not src_img_path.exists():
                msg = f"Missing image file for image_id={image_id}: expected {src_img_path}"
                if strict:
                    raise FileNotFoundError(msg)
                print(f"[WARN] {msg}; skipping record", file=sys.stderr)
                missing_images += 1
                continue

            # Materialize image into merged pool under images/<source_name>/<basename>
            src_basename = Path(record["rgb_relpath"]).name
            dst_rel = Path("images") / source_name / src_basename
            dst_abs = out_root / dst_rel
            materialize_file(src_img_path, dst_abs, transfer, overwrite)

            new_record = copy.deepcopy(record)
            original_group_id = str(new_record.get("group_id", ""))
            new_record["rgb_relpath"] = dst_rel.as_posix()
            new_record["group_id"] = f"{source_name}::{original_group_id}"
            new_record.setdefault("meta", {})
            new_record["meta"]["original_group_id"] = original_group_id
            new_record["meta"]["merged_from"] = str(source_dir)
            if stats_path is not None:
                new_record["meta"]["source_stats_relpath"] = "stats.json"

            merged_records.append(new_record)
            global_image_ids.add(image_id)
            global_object_ids.update(object_ids)

            # Aggregate stats
            num_instances = len(new_record["instances"])
            num_queryable = sum(1 for ins in new_record["instances"] if not ins["ignore_for_query_generation"])
            is_empty = num_instances == 0

            source_image_counter[source_name] += 1
            source_instance_counter[source_name] += num_instances
            source_queryable_counter[source_name] += num_queryable
            scene_family_counter[new_record["scene_family"]] += 1
            sensor_type_counter[new_record["sensor_type"]] += 1
            split_counter[str(new_record.get("split_source", "unspecified"))] += 1
            if is_empty:
                empty_image_counter[source_name] += 1

            pss = per_source_stats[source_name]
            pss["num_images"] += 1
            pss["num_instances"] += num_instances
            pss["num_queryable_instances"] += num_queryable
            pss["scene_families"][new_record["scene_family"]] += 1
            pss["sensor_types"][new_record["sensor_type"]] += 1
            pss["split_sources"][str(new_record.get("split_source", "unspecified"))] += 1
            if is_empty:
                pss["num_empty_images"] += 1

            for ins in new_record["instances"]:
                fam = ins["class_family_global"]
                coarse = ins["class_coarse"]
                fine = ins["class_fine"]
                family_counter[fam] += 1
                coarse_counter[coarse] += 1
                fine_counter[fine] += 1
                pss["families"][fam] += 1
                pss["coarse_classes"][coarse] += 1

    merged_records.sort(key=lambda x: x["image_id"])
    write_jsonl(out_ann_path, merged_records)

    serializable_per_source = {}
    for source_name, d in per_source_stats.items():
        serializable_per_source[source_name] = {
            "num_images": d["num_images"],
            "num_instances": d["num_instances"],
            "num_queryable_instances": d["num_queryable_instances"],
            "num_empty_images": d["num_empty_images"],
            "scene_families": dict(sorted(d["scene_families"].items())),
            "sensor_types": dict(sorted(d["sensor_types"].items())),
            "split_sources": dict(sorted(d["split_sources"].items())),
            "families": dict(sorted(d["families"].items())),
            "coarse_classes": dict(sorted(d["coarse_classes"].items())),
        }

    stats = {
        "dataset_name": "T1 Source Pool",
        "description": "Merged source pool for T1 Generalized Instance Grounding (bbox)",
        "normalized_for": "T1 Generalized Instance Grounding (bbox)",
        "merge_policy": {
            "image_materialization": transfer,
            "rgb_relpath_policy": "images/<source>/<basename>",
            "group_id_policy": "prefixed with source as <source>::<original_group_id>",
            "kept_minimal": True,
            "source_specific_exclusions": {
                "acfr": ["exclude mango subset via fruit_subset / image_id / class_fine checks"],
            },
        },
        "files": {
            "annotations_jsonl": "annotations.jsonl",
            "stats_json": "stats.json",
            "images_dir": "images/",
        },
        "source_dirs": [str(p) for p in source_dirs],
        "num_sources": len(source_dirs),
        "num_images": len(merged_records),
        "num_instances": sum(len(x["instances"]) for x in merged_records),
        "num_queryable_instances": sum(
            sum(1 for ins in x["instances"] if not ins["ignore_for_query_generation"])
            for x in merged_records
        ),
        "num_empty_images": sum(1 for x in merged_records if len(x["instances"]) == 0),
        "num_bad_records_skipped": bad_records,
        "num_missing_images_skipped": missing_images,
        "num_source_policy_skipped": sum(policy_skip_counter.values()),
        "source_policy_skipped": dict(sorted(policy_skip_counter.items())),
        "by_source": serializable_per_source,
        "scene_families": dict(sorted(scene_family_counter.items())),
        "sensor_types": dict(sorted(sensor_type_counter.items())),
        "split_sources": dict(sorted(split_counter.items())),
        "class_family_global": dict(sorted(family_counter.items())),
        "class_coarse": dict(sorted(coarse_counter.items())),
        "class_fine_top50": dict(sorted(fine_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:50]),
    }

    ensure_dir(out_stats_path.parent)
    with out_stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[DONE] T1 source pool merged.", file=sys.stderr)
    print(f"  sources      : {len(source_dirs)}", file=sys.stderr)
    print(f"  images       : {len(merged_records)}", file=sys.stderr)
    print(f"  instances    : {stats['num_instances']}", file=sys.stderr)
    print(f"  queryable    : {stats['num_queryable_instances']}", file=sys.stderr)
    print(f"  out_root     : {out_root}", file=sys.stderr)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    merge_sources(
        source_dirs=args.source_dirs,
        out_root=args.out_root,
        transfer=args.transfer,
        overwrite=args.overwrite,
        strict=args.strict,
    )


if __name__ == "__main__":
    main()
