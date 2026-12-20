
#!/usr/bin/env python3
"""
Sample a balanced T1 benchmark subset from a merged T1 source pool.

This script is designed to run *after*:
  1) merge_t1_source.py
  2) build_t1_audit_table.py

Inputs
------
- merged T1 source-pool root containing:
    annotations.jsonl
    images/
- audit_table.csv produced by build_t1_audit_table.py

Outputs
-------
<out_root>/
  images/                     # symlink/copy/hardlink of selected images
  annotations.jsonl           # subset annotations in the same minimal T1 schema
  sampled_audit_table.csv     # selected image-level audit rows
  sample_policy.json          # exact quotas / settings used
  sample_stats.json           # summary stats of the selected subset

Default policy
--------------
The default candidate target is 8000 images. With the base source weights below,
this keeps the pool roughly family-balanced across 6 scene families:
  crop_weed           1334
  fruit               1334
  pest                1333
  plant_disease       1333
  wheat_head          1333
  forest_tree_cover   1333

Base source weights (equal split inside multi-source families):
  cropandweed      550
  phenobench       550
  acfr             550
  minneapple       550
  ip102_detection 1100
  gwhd2021         1100
  oam_tcd          1100
  plantseg         1100

Natural-empty images are excluded by default. You can include them with
--include-natural-empty, but for T1 this is usually unnecessary because empty
queries can later be generated from class-conditional absence on positive images.

Typical usage
-------------
python sample_t1_benchmark.py \
  --source-pool-root /path/to/t1_source_pool \
  --audit-csv /path/to/t1_source_pool/audit/audit_table.csv \
  --out-root /path/to/t1_benchmark_8000_candidate \
  --target-total 8000 \
  --transfer symlink \
  --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------
# Default policies
# ---------------------------------------------------------------------

DEFAULT_SOURCE_BASE_WEIGHTS: Dict[str, int] = {
    "cropandweed": 550,
    "phenobench": 550,
    "acfr": 550,
    "minneapple": 550,
    "ip102_detection": 1100,
    "gwhd2021": 1100,
    "oam_tcd": 1100,
    "plantseg": 1100,
}

DEFAULT_SOURCE_TO_FAMILY: Dict[str, str] = {
    "cropandweed": "crop_weed",
    "phenobench": "crop_weed",
    "acfr": "fruit",
    "minneapple": "fruit",
    "ip102_detection": "pest",
    "gwhd2021": "wheat_head",
    "oam_tcd": "forest_tree_cover",
    "plantseg": "plant_disease",
}

DEFAULT_MULTI_FRACTION: Dict[str, float] = {
    "cropandweed": 0.60,
    "phenobench": 0.60,
    "acfr": 0.55,
    "minneapple": 0.70,
    "ip102_detection": 0.20,
    "gwhd2021": 0.90,
    "oam_tcd": 0.80,
    "plantseg": 0.50,
}

DEFAULT_BUCKET_POLICY: Dict[str, Dict[str, List[str]]] = {
    "cropandweed": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
    "phenobench": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
    "acfr": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
    "minneapple": {
        "preferred": ["2-5", "6-20", "21-50", "51-100"],
        "fallback": ["1", ">100", "0"],
    },
    "ip102_detection": {
        "preferred": ["1", "2-5", "6-20"],
        "fallback": ["21-50", "51-100", ">100", "0"],
    },
    "gwhd2021": {
        "preferred": ["2-5", "6-20", "21-50", "51-100"],
        "fallback": ["1", ">100", "0"],
    },
    "oam_tcd": {
        "preferred": ["2-5", "6-20", "21-50", "51-100"],
        "fallback": ["1", ">100", "0"],
    },
    "plantseg": {
        "preferred": ["1", "2-5", "6-20", "21-50"],
        "fallback": ["51-100", ">100", "0"],
    },
}

DENSITY_ORDER = ["0", "1", "2-5", "6-20", "21-50", "51-100", ">100"]


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample a balanced T1 benchmark subset.")
    p.add_argument("--source-pool-root", type=Path, default=Path("data/work/t1_source_pool"), help="Merged T1 source pool root")
    p.add_argument("--audit-csv", type=Path, default=Path("data/work/t1_source_pool/02_table/audit_table.csv"), help="audit_table.csv from build_t1_audit_table.py")
    p.add_argument(
        "--annotations-jsonl",
        type=Path,
        default=None,
        help="Optional path to source-pool annotations.jsonl. Defaults to <source-pool-root>/annotations.jsonl",
    )
    p.add_argument("--out-root", type=Path, default=Path("data/work/t1_source_pool/03_t1"), help="Output directory for the sampled subset")
    p.add_argument("--target-total", type=int, default=8000, help="Target number of images to sample")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--transfer",
        choices=["symlink", "copy", "hardlink"],
        default="symlink",
        help="How to materialize selected images into the sampled subset",
    )
    p.add_argument(
        "--include-natural-empty",
        action="store_true",
        help="Allow natural-empty images into the sampled subset (default: excluded)",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any source cannot satisfy its scaled quota after filtering",
    )
    return p.parse_args()


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def materialize_file(src: Path, dst: Path, mode: str) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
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


def load_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            rows.append(row)
        return rows


def load_jsonl_by_image_id(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            image_id = str(rec.get("image_id", ""))
            if not image_id:
                raise ValueError(f"Missing image_id on line {line_idx} of {path}")
            if image_id in out:
                raise ValueError(f"Duplicate image_id='{image_id}' in {path}")
            out[image_id] = rec
    return out


def parse_int(x: Any, default: int = 0) -> int:
    try:
        return int(str(x))
    except Exception:
        return default


def excluded_by_source_policy(row: Dict[str, Any]) -> bool:
    source = str(row.get("source", "")).strip().lower()
    if source != "acfr":
        return False
    image_id = str(row.get("image_id", "")).strip().lower()
    dominant_fine = str(row.get("dominant_fine_class", "")).strip().lower()
    return image_id.startswith("acfr_mangoes_") or dominant_fine == "mango"


def scale_source_targets(base_targets: Dict[str, int], target_total: int) -> Dict[str, int]:
    base_total = sum(base_targets.values())
    if base_total <= 0:
        raise ValueError("Base source targets sum to zero.")
    raw = {k: (v / base_total) * target_total for k, v in base_targets.items()}
    floor = {k: int(math.floor(v)) for k, v in raw.items()}
    remainder = target_total - sum(floor.values())
    frac_order = sorted(base_targets.keys(), key=lambda k: (raw[k] - floor[k]), reverse=True)
    scaled = dict(floor)
    for k in frac_order[:remainder]:
        scaled[k] += 1
    return scaled


def bucket_rows(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out = defaultdict(list)
    for r in rows:
        out[str(r["density_bucket"])].append(r)
    return out


def shuffle_rows(rows: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    rows = list(rows)
    rng.shuffle(rows)
    return rows


def group_aware_sample(rows: List[Dict[str, Any]], k: int, rng: random.Random) -> List[Dict[str, Any]]:
    """
    Sample rows while spreading picks across group_id when possible.
    """
    if k <= 0 or not rows:
        return []
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[str(r["group_id"])].append(r)
    groups = list(by_group.keys())
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(by_group[g])

    selected: List[Dict[str, Any]] = []
    active_groups = [g for g in groups if by_group[g]]

    while len(selected) < k and active_groups:
        rng.shuffle(active_groups)
        next_active = []
        for g in active_groups:
            if len(selected) >= k:
                break
            pool = by_group[g]
            if not pool:
                continue
            selected.append(pool.pop())
            if pool:
                next_active.append(g)
        active_groups = next_active

    return selected


def allocate_evenly(bucket_to_rows: Dict[str, List[Dict[str, Any]]], target: int, bucket_order: Sequence[str]) -> Dict[str, int]:
    """
    Evenly allocate target count across non-empty buckets in the given order.
    """
    quotas = {b: 0 for b in bucket_order}
    active = [b for b in bucket_order if len(bucket_to_rows.get(b, [])) > 0]
    if target <= 0 or not active:
        return quotas

    caps = {b: len(bucket_to_rows[b]) for b in active}
    remaining = target

    # round-robin one-by-one to keep buckets balanced
    while remaining > 0:
        progressed = False
        for b in active:
            if quotas[b] < caps[b]:
                quotas[b] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return quotas


def sample_from_bucket_policy(
    rows: List[Dict[str, Any]],
    k: int,
    policy: Dict[str, List[str]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    Sample k rows with preferred density buckets first, then fallback buckets if needed.
    """
    if k <= 0 or not rows:
        return []

    bucket_to_rows = bucket_rows(rows)

    preferred = [b for b in policy.get("preferred", []) if b in DENSITY_ORDER]
    fallback = [b for b in policy.get("fallback", []) if b in DENSITY_ORDER and b not in preferred]

    selected: List[Dict[str, Any]] = []
    remaining_ids = set()

    # Stage 1: preferred buckets
    pref_quota = allocate_evenly(bucket_to_rows, min(k, sum(len(bucket_to_rows.get(b, [])) for b in preferred)), preferred)
    for b in preferred:
        take = pref_quota.get(b, 0)
        if take <= 0:
            continue
        picked = group_aware_sample(bucket_to_rows.get(b, []), take, rng)
        selected.extend(picked)
        remaining_ids.update(r["image_id"] for r in picked)

    if len(selected) >= k:
        return selected[:k]

    # Stage 2: fallback buckets
    remaining_needed = k - len(selected)
    fallback_pool = []
    for b in fallback:
        for r in bucket_to_rows.get(b, []):
            if r["image_id"] not in remaining_ids:
                fallback_pool.append(r)
    if remaining_needed > 0 and fallback_pool:
        fb_bucket_to_rows = bucket_rows(fallback_pool)
        fb_quota = allocate_evenly(fb_bucket_to_rows, remaining_needed, fallback)
        for b in fallback:
            take = fb_quota.get(b, 0)
            if take <= 0:
                continue
            picked = group_aware_sample(fb_bucket_to_rows.get(b, []), take, rng)
            selected.extend(picked)

    return selected[:k]


def unique_by_image_id(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for r in rows:
        iid = r["image_id"]
        if iid in seen:
            continue
        seen.add(iid)
        out.append(r)
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write empty sampled audit table.")
    ensure_dir(path.parent)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def counter_to_sorted_dict(counter: Counter) -> Dict[str, int]:
    return {k: counter[k] for k in sorted(counter.keys())}


def summarize_sample(rows: List[Dict[str, Any]], policy: Dict[str, Any]) -> Dict[str, Any]:
    by_source = defaultdict(Counter)
    by_family = Counter()
    by_density = Counter()
    total = len(rows)
    num_empty = 0
    num_single_ready = 0
    num_multi_ready = 0

    for r in rows:
        src = r["source"]
        fam = r["scene_family"]
        bucket = r["density_bucket"]
        by_source[src]["num_images"] += 1
        by_source[src]["num_queryable_instances"] += parse_int(r.get("num_queryable_instances", 0))
        by_source[src]["num_empty"] += parse_int(r.get("is_empty", 0))
        by_source[src]["num_single_ready"] += parse_int(r.get("single_ready", 0))
        by_source[src]["num_multi_ready_any"] += parse_int(r.get("multi_ready_any", 0))
        by_source[src][f"density::{bucket}"] += 1

        by_family[fam] += 1
        by_density[bucket] += 1
        num_empty += parse_int(r.get("is_empty", 0))
        num_single_ready += parse_int(r.get("single_ready", 0))
        num_multi_ready += parse_int(r.get("multi_ready_any", 0))

    summary = {
        "num_images": total,
        "num_empty_images": num_empty,
        "num_single_ready": num_single_ready,
        "num_multi_ready_any": num_multi_ready,
        "by_scene_family": counter_to_sorted_dict(by_family),
        "by_density_bucket": counter_to_sorted_dict(by_density),
        "by_source": {},
        "policy": policy,
    }
    for src in sorted(by_source.keys()):
        c = by_source[src]
        summary["by_source"][src] = {
            "num_images": int(c["num_images"]),
            "num_queryable_instances": int(c["num_queryable_instances"]),
            "num_empty_images": int(c["num_empty"]),
            "num_single_ready": int(c["num_single_ready"]),
            "num_multi_ready_any": int(c["num_multi_ready_any"]),
            "density_buckets": {
                k.split("density::", 1)[1]: int(v)
                for k, v in sorted(c.items())
                if k.startswith("density::")
            },
        }
    return summary


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    source_pool_root = args.source_pool_root
    annotations_jsonl = args.annotations_jsonl or (source_pool_root / "annotations.jsonl")

    if not source_pool_root.exists():
        raise FileNotFoundError(f"source-pool root not found: {source_pool_root}")
    if not annotations_jsonl.exists():
        raise FileNotFoundError(f"annotations.jsonl not found: {annotations_jsonl}")
    if not args.audit_csv.exists():
        raise FileNotFoundError(f"audit csv not found: {args.audit_csv}")

    ensure_dir(args.out_root)
    out_images_dir = args.out_root / "images"

    source_targets = scale_source_targets(DEFAULT_SOURCE_BASE_WEIGHTS, args.target_total)

    audit_rows = load_csv_rows(args.audit_csv)
    if not audit_rows:
        raise ValueError(f"No rows found in audit csv: {args.audit_csv}")

    # Filter rows to sources covered by the sampling policy and exclude natural-empty by default.
    filtered_rows: List[Dict[str, Any]] = []
    source_policy_skip_counter = Counter()
    for r in audit_rows:
        source = str(r["source"])
        if source not in source_targets:
            continue
        if excluded_by_source_policy(r):
            source_policy_skip_counter[source] += 1
            continue
        if not args.include_natural_empty and parse_int(r.get("natural_empty", 0)) == 1:
            continue
        # Require at least one queryable instance unless natural-empty explicitly allowed.
        if not args.include_natural_empty and parse_int(r.get("num_queryable_instances", 0)) <= 0:
            continue
        filtered_rows.append(r)

    by_source_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in filtered_rows:
        by_source_rows[str(r["source"])].append(r)

    selected_rows: List[Dict[str, Any]] = []
    selection_log: Dict[str, Any] = {
        "target_total": args.target_total,
        "seed": args.seed,
        "include_natural_empty": bool(args.include_natural_empty),
        "source_targets": source_targets,
        "bucket_policy": DEFAULT_BUCKET_POLICY,
        "multi_fraction": DEFAULT_MULTI_FRACTION,
        "source_specific_exclusions": {
            "acfr": "exclude mango subset by image_id / dominant_fine_class",
        },
        "source_policy_skipped": dict(sorted(source_policy_skip_counter.items())),
    }

    for source, target in source_targets.items():
        source_rows = by_source_rows.get(source, [])
        if not source_rows:
            msg = f"No eligible rows for source={source}"
            if args.strict:
                raise RuntimeError(msg)
            print(f"[WARN] {msg}")
            continue

        multi_fraction = DEFAULT_MULTI_FRACTION.get(source, 0.5)
        multi_target = int(round(target * multi_fraction))

        # pools
        multi_pool = [r for r in source_rows if parse_int(r.get("multi_ready_any", 0)) == 1]
        general_pool = list(source_rows)

        policy = DEFAULT_BUCKET_POLICY.get(
            source,
            {"preferred": DENSITY_ORDER[:-1], "fallback": [DENSITY_ORDER[-1]]},
        )

        selected_multi = sample_from_bucket_policy(multi_pool, min(multi_target, len(multi_pool)), policy, rng)
        selected_multi = unique_by_image_id(selected_multi)
        selected_ids = {r["image_id"] for r in selected_multi}

        remaining_general_pool = [r for r in general_pool if r["image_id"] not in selected_ids]
        remaining_needed = max(0, target - len(selected_multi))
        selected_rest = sample_from_bucket_policy(remaining_general_pool, min(remaining_needed, len(remaining_general_pool)), policy, rng)
        selected_rest = unique_by_image_id(selected_rest)

        chosen = unique_by_image_id(selected_multi + selected_rest)

        if len(chosen) < target:
            msg = f"Source {source} could only provide {len(chosen)} / {target} samples after filtering."
            if args.strict:
                raise RuntimeError(msg)
            print(f"[WARN] {msg}")

        selected_rows.extend(chosen)

    # Deduplicate across sources just in case
    selected_rows = unique_by_image_id(selected_rows)

    # If total is still below target, try a final top-up from all remaining eligible rows
    if len(selected_rows) < args.target_total:
        selected_ids = {r["image_id"] for r in selected_rows}
        remaining_global = [r for r in filtered_rows if r["image_id"] not in selected_ids]
        remaining_needed = args.target_total - len(selected_rows)
        rng.shuffle(remaining_global)
        # simple balanced-ish top-up by preferring underrepresented sources
        counts = Counter(r["source"] for r in selected_rows)
        remaining_global.sort(key=lambda r: (counts[r["source"]], parse_int(r.get("num_queryable_instances", 0))))
        top_up = remaining_global[:remaining_needed]
        selected_rows.extend(top_up)
        selected_rows = unique_by_image_id(selected_rows)

    # If still above target due to rounding/overshoot, trim deterministically but preserve source balance as much as possible.
    if len(selected_rows) > args.target_total:
        by_source_sel = defaultdict(list)
        for r in selected_rows:
            by_source_sel[r["source"]].append(r)
        trimmed: List[Dict[str, Any]] = []
        for src in sorted(by_source_sel.keys()):
            rng.shuffle(by_source_sel[src])
        # take up to target source quotas first, then trim extras
        for src in source_targets:
            quota = min(source_targets[src], len(by_source_sel.get(src, [])))
            trimmed.extend(by_source_sel.get(src, [])[:quota])
        trimmed = unique_by_image_id(trimmed)
        if len(trimmed) > args.target_total:
            rng.shuffle(trimmed)
            trimmed = trimmed[:args.target_total]
        selected_rows = trimmed

    # Load full annotation records
    ann_by_id = load_jsonl_by_image_id(annotations_jsonl)

    # Materialize selected images and rewrite minimal annotations subset
    sampled_annotations: List[Dict[str, Any]] = []
    missing_ann = []
    for r in selected_rows:
        image_id = r["image_id"]
        rec = ann_by_id.get(image_id)
        if rec is None:
            missing_ann.append(image_id)
            continue
        rgb_relpath = str(rec["rgb_relpath"])
        src_img = source_pool_root / rgb_relpath
        dst_img = args.out_root / rgb_relpath
        if not src_img.exists():
            raise FileNotFoundError(f"Missing source image for image_id={image_id}: {src_img}")
        materialize_file(src_img, dst_img, args.transfer)
        sampled_annotations.append(rec)

    if missing_ann:
        raise RuntimeError(f"Missing {len(missing_ann)} annotation records in merged annotations.jsonl")

    # Sort outputs by image_id for reproducibility
    selected_rows = sorted(selected_rows, key=lambda x: x["image_id"])
    sampled_annotations = sorted(sampled_annotations, key=lambda x: x["image_id"])

    sampled_audit_csv = args.out_root / "sampled_audit_table.csv"
    sampled_ann_jsonl = args.out_root / "annotations.jsonl"
    sample_policy_json = args.out_root / "sample_policy.json"
    sample_stats_json = args.out_root / "sample_stats.json"

    write_csv(sampled_audit_csv, selected_rows)
    with sampled_ann_jsonl.open("w", encoding="utf-8") as f:
        for rec in sampled_annotations:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with sample_policy_json.open("w", encoding="utf-8") as f:
        json.dump(selection_log, f, ensure_ascii=False, indent=2)

    summary = summarize_sample(selected_rows, selection_log)
    with sample_stats_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Sampled benchmark subset written to: {args.out_root}")
    print(f"[INFO] selected images: {len(selected_rows)}")
    print(f"[INFO] sampled audit  : {sampled_audit_csv}")
    print(f"[INFO] annotations    : {sampled_ann_jsonl}")
    print(f"[INFO] stats          : {sample_stats_json}")


if __name__ == "__main__":
    main()
