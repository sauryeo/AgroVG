#!/usr/bin/env python3
"""Finalize a reviewed T2 candidate pool into a release-ready image pool."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

TOOL_ROOT = Path(__file__).resolve().parents[1]
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from t2_common import (
    choose_balanced_from_buckets,
    counter_to_sorted_dict,
    load_jsonl_by_image_id,
    materialize_file,
    parse_bool,
    parse_int,
    read_csv_rows,
    read_jsonl,
    write_csv_rows,
    write_json,
    write_jsonl,
    largest_remainder_allocation,
)


DEFAULT_SOURCE_POOL_ROOT = Path("data/work/t2_source_pool")
DEFAULT_CANDIDATE_ROOT = DEFAULT_SOURCE_POOL_ROOT / "03_t2_review_pool"
DEFAULT_OUT_ROOT = DEFAULT_SOURCE_POOL_ROOT / "04_t2_final"
DEFAULT_SOURCE_BASE_WEIGHTS: Dict[str, int] = {
    # Final-pool default: at target_total=3000 this maps to:
    #   crop_weed      = 1000 (phenobench 600 + cropandweed 400)
    #   fruit          = 1000 (blueberry 400 + peach 400 + acfr 200)
    #   plant_disease  = 1000 (plantseg 1000)
    "phenobench": 600,
    "cropandweed": 400,
    "plantseg": 1000,
    "magefruits_blueberry": 400,
    "magefruits_peach": 400,
    "acfr_apples": 200,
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
    parser = argparse.ArgumentParser(description="Build the final reviewed T2 benchmark pool and split it into dev/test.")
    parser.add_argument("--candidate-root", type=Path, default=DEFAULT_CANDIDATE_ROOT)
    parser.add_argument("--audit-csv", type=Path, default=None, help="Path to sampled_audit_table.csv")
    parser.add_argument("--review-csv", type=Path, default=None, help="Optional review_sheet.csv or decision CSV")
    parser.add_argument("--drop-ids-txt", type=Path, default=None, help="Optional newline-delimited image ids to drop")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--target-total", type=int, default=3000, help="Target number of final images")
    parser.add_argument("--dev-fraction", type=float, default=0.8, help="Fraction of images assigned to dev")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transfer", choices=["symlink", "copy", "hardlink"], default="hardlink")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def read_drop_ids(path: Optional[Path]) -> Set[str]:
    if path is None or not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_review_decisions(path: Optional[Path]) -> Tuple[Optional[Set[str]], Set[str], Dict[str, str]]:
    if path is None or not path.exists():
        return None, set(), {}

    rows = read_csv_rows(path)
    keep_ids: Set[str] = set()
    drop_ids: Set[str] = set()
    notes: Dict[str, str] = {}

    for row in rows:
        image_id = str(row.get("image_id", "")).strip()
        if not image_id:
            continue
        decision_raw = (
            row.get("review_decision")
            or row.get("decision")
            or row.get("keep")
            or row.get("is_keep")
            or ""
        )
        note = str(row.get("review_note") or row.get("note") or "").strip()
        if note:
            notes[image_id] = note

        text = str(decision_raw).strip().lower()
        if text in {"keep", "kept", "ok", "pass"} or parse_bool(decision_raw):
            keep_ids.add(image_id)
        elif text in {"drop", "reject", "bad", "remove"} or text == "0":
            drop_ids.add(image_id)

    if keep_ids:
        return keep_ids, drop_ids, notes
    if drop_ids:
        return None, drop_ids, notes
    return None, set(), notes


def unique_by_image_id(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for row in rows:
        image_id = str(row.get("image_id", ""))
        if image_id in seen:
            continue
        out.append(row)
        seen.add(image_id)
    return out


def choose_groups_for_target(group_to_ids: Dict[str, List[str]], target: int, rng: random.Random) -> Set[str]:
    if target <= 0 or not group_to_ids:
        return set()
    items = list(group_to_ids.items())
    rng.shuffle(items)
    items.sort(key=lambda item: len(item[1]), reverse=True)

    selected: Set[str] = set()
    current = 0
    for group_id, ids in items:
        size = len(ids)
        if current >= target:
            break
        if current + size <= target:
            selected.add(group_id)
            current += size
            continue
        current_gap = abs(target - current)
        new_gap = abs(target - (current + size))
        if new_gap <= current_gap or current == 0:
            selected.add(group_id)
            current += size
    return selected


def assign_groups_to_dev_test(
    kept_ids: List[str],
    audit_by_id: Dict[str, Dict[str, Any]],
    dev_fraction: float,
    rng: random.Random,
) -> Dict[str, str]:
    by_source: Dict[str, List[str]] = defaultdict(list)
    for image_id in kept_ids:
        by_source[str(audit_by_id[image_id]["source"])].append(image_id)

    split_by_id: Dict[str, str] = {}
    for source, ids in by_source.items():
        source_ids = list(ids)
        dev_target = int(round(len(source_ids) * dev_fraction))
        group_to_ids: Dict[str, List[str]] = defaultdict(list)
        for image_id in source_ids:
            group_to_ids[str(audit_by_id[image_id]["group_id"])].append(image_id)
        selected_groups = choose_groups_for_target(group_to_ids, dev_target, rng)
        dev_ids = {image_id for group_id in selected_groups for image_id in group_to_ids[group_id]}

        if len(dev_ids) > dev_target:
            overflow = len(dev_ids) - dev_target
            removable = list(dev_ids)
            rng.shuffle(removable)
            for image_id in removable[:overflow]:
                dev_ids.remove(image_id)
        elif len(dev_ids) < dev_target:
            remaining = [image_id for image_id in source_ids if image_id not in dev_ids]
            rng.shuffle(remaining)
            dev_ids.update(remaining[: dev_target - len(dev_ids)])

        for image_id in source_ids:
            split_by_id[image_id] = "dev" if image_id in dev_ids else "test"
    return split_by_id


def build_summary(rows: List[Dict[str, Any]]) -> dict:
    by_source = defaultdict(Counter)
    by_scene = Counter()
    by_density = Counter()
    by_split = Counter()
    for row in rows:
        source = str(row["source"])
        scene = str(row["scene_family"])
        density = str(row["density_bucket"])
        split = str(row.get("benchmark_split", "unspecified"))
        by_source[source]["num_images"] += 1
        by_source[source]["num_queryable_instances"] += parse_int(row.get("num_queryable_instances", 0))
        by_source[source][f"split::{split}"] += 1
        by_scene[scene] += 1
        by_density[density] += 1
        by_split[split] += 1

    summary = {
        "num_images": len(rows),
        "by_scene_family": counter_to_sorted_dict(by_scene),
        "by_density_bucket": counter_to_sorted_dict(by_density),
        "by_benchmark_split": counter_to_sorted_dict(by_split),
        "by_source": {},
    }
    for source in sorted(by_source):
        counter = by_source[source]
        summary["by_source"][source] = {
            "num_images": int(counter["num_images"]),
            "num_queryable_instances": int(counter["num_queryable_instances"]),
            "split_hist": counter_to_sorted_dict(Counter({
                key.split("::", 1)[1]: counter[key] for key in counter if key.startswith("split::")
            })),
        }
    return summary


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    candidate_root = args.candidate_root
    ann_path = candidate_root / "annotations.jsonl"
    audit_csv = args.audit_csv or (candidate_root / "sampled_audit_table.csv")
    review_csv = args.review_csv or (candidate_root / "review_sheet.csv")

    annotations_by_id = load_jsonl_by_image_id(ann_path)
    audit_rows = read_csv_rows(audit_csv)
    audit_by_id = {str(row["image_id"]): row for row in audit_rows}
    candidate_ids = set(annotations_by_id.keys()) & set(audit_by_id.keys())
    if len(candidate_ids) != len(annotations_by_id) or len(candidate_ids) != len(audit_by_id):
        raise ValueError("annotations.jsonl and audit_table.csv have mismatched image_ids")

    keep_ids, review_drop_ids, review_notes = load_review_decisions(review_csv)
    explicit_drop_ids = read_drop_ids(args.drop_ids_txt)

    valid_ids = set(candidate_ids)
    if keep_ids is not None:
        valid_ids &= keep_ids
    valid_ids -= review_drop_ids
    valid_ids -= explicit_drop_ids

    valid_rows = [audit_by_id[image_id] for image_id in sorted(valid_ids)]
    if not valid_rows:
        raise ValueError("No images remain after review/drop filtering.")

    if args.target_total > 0 and len(valid_rows) > args.target_total:
        source_weights = {source: DEFAULT_SOURCE_BASE_WEIGHTS.get(source, 1) for source in sorted({str(row["source"]) for row in valid_rows})}
        source_targets = largest_remainder_allocation(args.target_total, source_weights)
        by_source_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in valid_rows:
            by_source_rows[str(row["source"])].append(row)

        kept_rows: List[Dict[str, Any]] = []
        for source, target in source_targets.items():
            source_rows = by_source_rows.get(source, [])
            if not source_rows:
                continue
            policy = DEFAULT_BUCKET_POLICY.get(source, {"preferred": ["1", "2-5", "6-20"], "fallback": ["21-50", "51-100", ">100", "0"]})
            multi_fraction = float(DEFAULT_MULTI_FRACTION.get(source, 0.5))
            multi_target = int(round(target * multi_fraction))
            multi_pool = [row for row in source_rows if parse_int(row.get("multi_ready_any", 0)) == 1]

            chosen_multi = choose_balanced_from_buckets(
                multi_pool,
                min(len(multi_pool), multi_target),
                policy["preferred"],
                policy["fallback"],
                rng,
            )
            chosen_ids = {str(row["image_id"]) for row in chosen_multi}
            remaining_pool = [row for row in source_rows if str(row["image_id"]) not in chosen_ids]
            chosen_rest = choose_balanced_from_buckets(
                remaining_pool,
                min(len(remaining_pool), max(0, target - len(chosen_multi))),
                policy["preferred"],
                policy["fallback"],
                rng,
            )
            kept_rows.extend(unique_by_image_id(chosen_multi + chosen_rest))

        kept_rows = unique_by_image_id(kept_rows)
        if len(kept_rows) < args.target_total:
            remaining = [row for row in valid_rows if str(row["image_id"]) not in {str(r["image_id"]) for r in kept_rows}]
            topup = choose_balanced_from_buckets(
                remaining,
                min(len(remaining), args.target_total - len(kept_rows)),
                ["1", "2-5", "6-20", "21-50"],
                ["51-100", ">100", "0"],
                rng,
            )
            kept_rows = unique_by_image_id(kept_rows + topup)
        if len(kept_rows) > args.target_total:
            kept_rows = choose_balanced_from_buckets(
                kept_rows,
                args.target_total,
                ["1", "2-5", "6-20", "21-50"],
                ["51-100", ">100", "0"],
                rng,
            )
    else:
        kept_rows = list(valid_rows)

    kept_rows.sort(key=lambda row: str(row["image_id"]))
    kept_ids = [str(row["image_id"]) for row in kept_rows]
    split_by_id = assign_groups_to_dev_test(kept_ids, audit_by_id, args.dev_fraction, rng)

    kept_records: List[dict] = []
    dev_records: List[dict] = []
    test_records: List[dict] = []
    final_audit_rows: List[dict] = []
    kept_id_set = set(kept_ids)

    for image_id in kept_ids:
        rec = dict(annotations_by_id[image_id])
        split = split_by_id[image_id]
        rec["benchmark_split"] = split
        if review_notes.get(image_id):
            meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            meta = dict(meta)
            meta["review_note"] = review_notes[image_id]
            rec["meta"] = meta
        kept_records.append(rec)
        if split == "dev":
            dev_records.append(rec)
        else:
            test_records.append(rec)

        row = dict(audit_by_id[image_id])
        row["benchmark_split"] = split
        final_audit_rows.append(row)

        src_img = candidate_root / str(rec["rgb_relpath"])
        src_mask = candidate_root / str(rec["mask_relpath"])
        dst_img = args.out_root / str(rec["rgb_relpath"])
        dst_mask = args.out_root / str(rec["mask_relpath"])
        materialize_file(src_img, dst_img, args.transfer, overwrite=True)
        materialize_file(src_mask, dst_mask, args.transfer, overwrite=True)

    dropped_ids = sorted(candidate_ids - kept_id_set)
    final_audit_rows.sort(key=lambda row: str(row["image_id"]))

    write_jsonl(args.out_root / "annotations.jsonl", kept_records)
    write_jsonl(args.out_root / "dev.jsonl", dev_records)
    write_jsonl(args.out_root / "test.jsonl", test_records)
    write_csv_rows(args.out_root / "final_audit_table.csv", final_audit_rows, final_audit_rows[0].keys() if final_audit_rows else [])
    write_json(args.out_root / "final_stats.json", build_summary(final_audit_rows))
    write_json(
        args.out_root / "split_stats.json",
        {
            "dev": build_summary([row for row in final_audit_rows if row["benchmark_split"] == "dev"]),
            "test": build_summary([row for row in final_audit_rows if row["benchmark_split"] == "test"]),
        },
    )
    write_json(
        args.out_root / "policy.json",
        {
            "target_total": args.target_total,
            "dev_fraction": args.dev_fraction,
            "seed": args.seed,
            "transfer": args.transfer,
            "review_csv": str(review_csv) if review_csv and review_csv.exists() else None,
            "drop_ids_txt": str(args.drop_ids_txt) if args.drop_ids_txt else None,
            "review_mode": "keep_only" if keep_ids is not None else "drop_only_or_none",
        },
    )
    (args.out_root / "kept_ids.txt").write_text("\n".join(kept_ids) + ("\n" if kept_ids else ""), encoding="utf-8")
    (args.out_root / "dropped_ids.txt").write_text("\n".join(dropped_ids) + ("\n" if dropped_ids else ""), encoding="utf-8")

    print("[DONE] built final T2 split")
    print(f"  kept : {len(kept_records)}")
    print(f"  dev  : {len(dev_records)}")
    print(f"  test : {len(test_records)}")
    print(f"  out  : {args.out_root}")


if __name__ == "__main__":
    main()
