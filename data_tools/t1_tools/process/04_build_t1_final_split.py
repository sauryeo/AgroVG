
#!/usr/bin/env python3
"""
Finalize a sampled T1 candidate pool into a release-ready image pool and split it
into public-dev / hidden-test while preserving balance across scene families.

Expected input
--------------
<candidate_root>/
    images/
    annotations.jsonl
    sampled_audit_table.csv     # optional if not passed explicitly
    sample_stats.json           # optional, only for provenance

Expected record format in annotations.jsonl
------------------------------------------
One JSON object per line, image-centric, minimally containing:
    image_id, source, scene_family, group_id, rgb_relpath, width, height, instances

This script does NOT generate queries yet.
It only:
  1) optionally drops bad image_ids from a provided drop list
  2) keeps up to target_total images while preserving
     family -> source -> density balance and multi-ready capacity
  3) creates group-aware dev/test splits
  4) materializes the final image pool

Output
------
<out_root>/
    images/
    annotations.jsonl          # all kept images, with benchmark_split added
    dev.jsonl
    test.jsonl
    final_audit_table.csv
    final_stats.json
    split_stats.json
    policy.json
    kept_ids.txt
    dropped_ids.txt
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
from typing import Dict, List, Tuple, Iterable, Optional, Set


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{ln}: {e}") from e
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_csv_dicts(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def write_csv_dicts(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    s = str(v).strip().lower()
    return s in {"1", "true", "yes", "y", "t"}


def parse_int(v, default=0) -> int:
    if v is None or v == "":
        return default
    try:
        return int(v)
    except Exception:
        try:
            return int(float(v))
        except Exception:
            return default


def excluded_by_source_policy(image_id: str, source: str, rec: Optional[dict] = None, audit_row: Optional[dict] = None) -> bool:
    source = str(source).strip().lower()
    image_id_norm = str(image_id).strip().lower()
    if source != "acfr":
        return False
    if image_id_norm.startswith("acfr_mangoes_"):
        return True
    if audit_row is not None:
        dominant_fine = str(audit_row.get("dominant_fine_class", "")).strip().lower()
        if dominant_fine == "mango":
            return True
    if rec is not None:
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        fruit_subset = str(meta.get("fruit_subset", "")).strip().lower()
        if fruit_subset == "mangoes":
            return True
        for ins in rec.get("instances", []):
            if str(ins.get("class_fine", "")).strip().lower() == "mango":
                return True
    return False


def materialize_file(src: Path, dst: Path, mode: str, overwrite: bool = False) -> None:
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


def alloc_equal(total: int, labels: List[str]) -> Dict[str, int]:
    if total < 0:
        raise ValueError("total must be >= 0")
    labels = list(labels)
    if not labels:
        return {}
    base = total // len(labels)
    rem = total % len(labels)
    out = {lab: base for lab in labels}
    for lab in sorted(labels)[:rem]:
        out[lab] += 1
    return out


def largest_remainder_allocation(total: int, weights: Dict[str, int]) -> Dict[str, int]:
    keys = list(weights.keys())
    if total <= 0 or not keys:
        return {k: 0 for k in keys}
    positive = {k: max(0, int(v)) for k, v in weights.items()}
    s = sum(positive.values())
    if s == 0:
        return alloc_equal(total, keys)
    raw = {k: total * positive[k] / s for k in keys}
    floors = {k: int(math.floor(v)) for k, v in raw.items()}
    rem = total - sum(floors.values())
    remainders = sorted(keys, key=lambda k: (raw[k] - floors[k], positive[k], k), reverse=True)
    out = dict(floors)
    for k in remainders[:rem]:
        out[k] += 1
    return out


def equal_first_capacity_allocation(total: int, capacities: Dict[str, int]) -> Dict[str, int]:
    """
    Allocate as evenly as possible across labels, while respecting per-label capacity.
    """
    labels = sorted(k for k, v in capacities.items() if int(v) > 0)
    out = {k: 0 for k in capacities}
    if total <= 0 or not labels:
        return out

    remaining = total
    while remaining > 0:
        active = [k for k in labels if out[k] < int(capacities[k])]
        if not active:
            break
        step = alloc_equal(remaining, active)
        progressed = 0
        for k in active:
            spare = int(capacities[k]) - out[k]
            take = min(spare, step.get(k, 0))
            if take <= 0:
                continue
            out[k] += take
            progressed += take
        if progressed <= 0:
            break
        remaining -= progressed
    return out


def stratified_sample_ids(
    ids: List[str],
    bucket_of: Dict[str, str],
    target_n: int,
    rng: random.Random,
) -> List[str]:
    """Proportional allocation across density buckets."""
    if target_n >= len(ids):
        chosen = ids[:]
        rng.shuffle(chosen)
        return chosen
    by_bucket: Dict[str, List[str]] = defaultdict(list)
    for iid in ids:
        by_bucket[bucket_of[iid]].append(iid)
    weights = {b: len(v) for b, v in by_bucket.items()}
    alloc = largest_remainder_allocation(target_n, weights)

    chosen: List[str] = []
    leftovers: List[str] = []
    for b, bucket_ids in by_bucket.items():
        local = bucket_ids[:]
        rng.shuffle(local)
        take = min(len(local), alloc.get(b, 0))
        chosen.extend(local[:take])
        leftovers.extend(local[take:])

    if len(chosen) < target_n:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: target_n - len(chosen)])

    rng.shuffle(chosen)
    return chosen[:target_n]


def sample_with_multi_preference(
    ids: List[str],
    target_n: int,
    multi_ready: Dict[str, bool],
    desired_multi_fraction: float,
    bucket_of: Dict[str, str],
    rng: random.Random,
) -> List[str]:
    """
    Try to preserve enough multi-ready images for later query generation.
    """
    if target_n >= len(ids):
        chosen = ids[:]
        rng.shuffle(chosen)
        return chosen

    multi_ids = [iid for iid in ids if multi_ready.get(iid, False)]
    non_multi_ids = [iid for iid in ids if not multi_ready.get(iid, False)]

    desired_multi_n = int(round(target_n * desired_multi_fraction))
    desired_multi_n = min(desired_multi_n, len(multi_ids))
    desired_non_multi_n = target_n - desired_multi_n
    if desired_non_multi_n > len(non_multi_ids):
        spill = desired_non_multi_n - len(non_multi_ids)
        desired_non_multi_n = len(non_multi_ids)
        desired_multi_n = min(target_n - desired_non_multi_n, len(multi_ids))

    chosen_multi = stratified_sample_ids(multi_ids, bucket_of, desired_multi_n, rng)
    chosen_non = stratified_sample_ids(non_multi_ids, bucket_of, desired_non_multi_n, rng)

    chosen = chosen_multi + chosen_non
    if len(chosen) < target_n:
        rest = [iid for iid in ids if iid not in set(chosen)]
        rng.shuffle(rest)
        chosen.extend(rest[: target_n - len(chosen)])
    rng.shuffle(chosen)
    return chosen[:target_n]


def build_split_group_map(
    kept_ids: List[str],
    group_of: Dict[str, str],
) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    for iid in kept_ids:
        groups[group_of[iid]].append(iid)
    return groups


def choose_groups_for_target(
    group_to_ids: Dict[str, List[str]],
    target: int,
    rng: random.Random,
) -> Tuple[Set[str], int]:
    """
    Greedy best-fit selection of whole groups toward a target count.
    Returns (selected_group_ids, selected_image_count).
    """
    items = [(gid, len(ids)) for gid, ids in group_to_ids.items()]
    rng.shuffle(items)
    items.sort(key=lambda x: x[1])

    selected: Set[str] = set()
    selected_count = 0
    remaining = items[:]

    while True:
        can_fit = [it for it in remaining if selected_count + it[1] <= target]
        if not can_fit:
            break
        gid, size = max(can_fit, key=lambda x: x[1])
        selected.add(gid)
        selected_count += size
        remaining = [it for it in remaining if it[0] != gid]

    if selected_count < target and remaining:
        best = min(remaining, key=lambda x: abs((selected_count + x[1]) - target))
        if abs((selected_count + best[1]) - target) < abs(selected_count - target):
            selected.add(best[0])
            selected_count += best[1]

    return selected, selected_count


def assign_groups_to_dev_test(
    kept_ids: List[str],
    source_of: Dict[str, str],
    group_of: Dict[str, str],
    dev_fraction: float,
    rng: random.Random,
) -> Tuple[Dict[str, str], Dict[str, int], Dict[str, int], Dict[str, bool]]:
    """
    Split dev/test with exact per-source dev targets.
    Prefer whole-group assignment inside each source, then fall back to
    image-level selection within that source when groups do not fit exactly.
    """
    total = len(kept_ids)
    dev_target_total = int(round(total * dev_fraction))
    source_counts = Counter(source_of[i] for i in kept_ids)
    source_dev_targets = largest_remainder_allocation(dev_target_total, source_counts)

    dev_ids: Set[str] = set()
    fallback_used: Dict[str, bool] = {}
    source_actual_dev: Dict[str, int] = {}

    for source in sorted(source_counts.keys()):
        source_ids = [iid for iid in kept_ids if source_of[iid] == source]
        target = source_dev_targets[source]
        group_to_ids = build_split_group_map(source_ids, group_of)
        for gid in group_to_ids:
            rng.shuffle(group_to_ids[gid])

        selected_groups, _ = choose_groups_for_target(group_to_ids, target, rng)
        chosen_ids: List[str] = []
        for gid in selected_groups:
            chosen_ids.extend(group_to_ids[gid])

        fallback_used[source] = False
        if len(chosen_ids) != target:
            fallback_used[source] = True
            pool = list(source_ids)
            rng.shuffle(pool)
            if len(chosen_ids) > target:
                rng.shuffle(chosen_ids)
                chosen_ids = chosen_ids[:target]
            else:
                chosen_set = set(chosen_ids)
                needed = target - len(chosen_ids)
                extras = [iid for iid in pool if iid not in chosen_set][:needed]
                chosen_ids.extend(extras)

        source_actual_dev[source] = len(chosen_ids)
        dev_ids.update(chosen_ids)

    if len(dev_ids) != dev_target_total:
        all_ids = set(kept_ids)
        if len(dev_ids) > dev_target_total:
            removable = list(dev_ids)
            rng.shuffle(removable)
            for iid in removable[: len(dev_ids) - dev_target_total]:
                dev_ids.remove(iid)
        else:
            remaining = list(all_ids - dev_ids)
            rng.shuffle(remaining)
            for iid in remaining[: dev_target_total - len(dev_ids)]:
                dev_ids.add(iid)

    source_actual_dev = dict(sorted(Counter(source_of[iid] for iid in dev_ids).items()))
    split_by_id = {iid: ("dev" if iid in dev_ids else "test") for iid in kept_ids}
    return split_by_id, dict(sorted(source_dev_targets.items())), dict(sorted(source_actual_dev.items())), fallback_used


def load_drop_ids(path: Optional[Path]) -> Set[str]:
    if path is None:
        return set()
    if not path.exists():
        raise FileNotFoundError(f"drop-ids file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    # JSON list or newline text
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return {str(x).strip() for x in obj if str(x).strip()}
        if isinstance(obj, dict):
            return {str(k).strip() for k, v in obj.items() if parse_bool(v)}
    except json.JSONDecodeError:
        pass
    return {ln.strip() for ln in text.splitlines() if ln.strip()}


def parse_args():
    ap = argparse.ArgumentParser(description="Finalize sampled T1 candidate pool into balanced benchmark split.")
    ap.add_argument("--candidate-root", type=Path, default=Path("data/work/t1_source_pool/03_t1"), help="Path to sampled T1 candidate pool")
    ap.add_argument("--audit-csv", type=Path, default=None, help="Path to sampled_audit_table.csv (defaults to candidate-root/sampled_audit_table.csv)")
    ap.add_argument("--out-root", type=Path, default=Path("data/work/t1_source_pool/04_build"), help="Output directory")
    ap.add_argument("--target-total", type=int, default=8000, help="Final target number of images")
    ap.add_argument("--dev-fraction", type=float, default=0.8, help="Fraction of images assigned to public dev split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--transfer", choices=["symlink", "copy", "hardlink"], default="symlink")
    ap.add_argument("--drop-ids", type=Path, default=Path("data/work/t1_source_pool/bad_ids.txt"), help="Optional text/json file listing image_ids to exclude")
    ap.add_argument("--family-targets-json", type=Path, default=None, help="Optional JSON dict overriding family targets")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    candidate_root = args.candidate_root
    ann_path = candidate_root / "annotations.jsonl"
    audit_csv = args.audit_csv or (candidate_root / "sampled_audit_table.csv")
    img_root = candidate_root / "images"

    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotations.jsonl: {ann_path}")
    if not audit_csv.exists():
        raise FileNotFoundError(f"Missing audit csv: {audit_csv}")
    if not img_root.exists():
        raise FileNotFoundError(f"Missing images directory: {img_root}")

    out_root = args.out_root
    if out_root.exists() and not args.overwrite:
        raise FileExistsError(f"{out_root} already exists. Pass --overwrite to replace.")
    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)
    ensure_dir(out_root)

    records = load_jsonl(ann_path)
    rec_by_id = {rec["image_id"]: rec for rec in records}
    audit_rows = load_csv_dicts(audit_csv)
    audit_by_id = {row["image_id"]: row for row in audit_rows}

    if set(rec_by_id) != set(audit_by_id):
        only_ann = sorted(set(rec_by_id) - set(audit_by_id))[:10]
        only_audit = sorted(set(audit_by_id) - set(rec_by_id))[:10]
        raise ValueError(
            f"annotations.jsonl and audit_table.csv have mismatched image_ids.\n"
            f"Only in annotations (first 10): {only_ann}\n"
            f"Only in audit (first 10): {only_audit}"
        )

    drop_ids = load_drop_ids(args.drop_ids)
    valid_ids = [iid for iid in rec_by_id if iid not in drop_ids]
    policy_excluded_ids = {
        iid for iid in valid_ids
        if excluded_by_source_policy(
            image_id=iid,
            source=rec_by_id[iid].get("source", ""),
            rec=rec_by_id[iid],
            audit_row=audit_by_id[iid],
        )
    }
    valid_ids = [iid for iid in valid_ids if iid not in policy_excluded_ids]

    # Basic sanity filters: keep only queryable images.
    valid_ids = [
        iid for iid in valid_ids
        if parse_int(audit_by_id[iid].get("num_queryable_instances"), 0) > 0
        and parse_bool(audit_by_id[iid].get("single_ready"))
    ]

    family_of = {iid: audit_by_id[iid]["scene_family"] for iid in valid_ids}
    source_of = {iid: audit_by_id[iid]["source"] for iid in valid_ids}
    group_of = {iid: audit_by_id[iid]["group_id"] for iid in valid_ids}
    bucket_of = {iid: audit_by_id[iid]["density_bucket"] for iid in valid_ids}
    multi_ready_of = {iid: parse_bool(audit_by_id[iid].get("multi_ready_any")) for iid in valid_ids}

    families_present = sorted(set(family_of.values()))
    if args.family_targets_json:
        family_targets = json.loads(args.family_targets_json.read_text(encoding="utf-8"))
        family_targets = {str(k): int(v) for k, v in family_targets.items()}
    else:
        family_targets = alloc_equal(args.target_total, families_present)

    # If available images in a family are less than desired, clip.
    family_counts = Counter(family_of[iid] for iid in valid_ids)
    for fam in list(family_targets.keys()):
        if family_targets[fam] > family_counts.get(fam, 0):
            family_targets[fam] = family_counts.get(fam, 0)

    # Re-distribute any leftover due to clipping
    current_total = sum(family_targets.values())
    if current_total < args.target_total:
        deficit = args.target_total - current_total
        spare = {fam: family_counts[fam] - family_targets.get(fam, 0) for fam in families_present}
        extra = largest_remainder_allocation(deficit, spare)
        for fam, n in extra.items():
            family_targets[fam] = family_targets.get(fam, 0) + n

    # Keep families balanced first; within a family, spread images across sources
    # as evenly as capacities allow.
    multi_fraction_default = {
        "cropandweed": 0.6,
        "phenobench": 0.6,
        "acfr": 0.55,
        "minneapple": 0.7,
        "ip102_detection": 0.2,
        "gwhd2021": 0.9,
        "oam_tcd": 0.8,
        "plantseg": 0.5,
    }

    kept_ids: List[str] = []
    per_family_source_targets: Dict[str, Dict[str, int]] = {}

    for fam in families_present:
        fam_ids = [iid for iid in valid_ids if family_of[iid] == fam]
        fam_target = family_targets.get(fam, 0)
        if fam_target <= 0:
            continue

        source_counts = Counter(source_of[iid] for iid in fam_ids)
        source_targets = equal_first_capacity_allocation(fam_target, source_counts)
        per_family_source_targets[fam] = source_targets

        for src, src_target in source_targets.items():
            src_ids = [iid for iid in fam_ids if source_of[iid] == src]
            selected = sample_with_multi_preference(
                ids=src_ids,
                target_n=src_target,
                multi_ready=multi_ready_of,
                desired_multi_fraction=multi_fraction_default.get(src, 0.5),
                bucket_of=bucket_of,
                rng=rng,
            )
            kept_ids.extend(selected)

    # De-duplicate just in case; then trim or backfill to exact target_total.
    kept_ids = list(dict.fromkeys(kept_ids))
    if len(kept_ids) > args.target_total:
        # Trim globally but preserve family/source proportions as much as possible.
        excess = len(kept_ids) - args.target_total
        # Drop from families with largest over-allocation relative to target.
        while excess > 0:
            fam_kept = Counter(family_of[i] for i in kept_ids)
            # choose family with largest surplus
            fam_surplus = {
                fam: fam_kept.get(fam, 0) - family_targets.get(fam, 0)
                for fam in fam_kept
            }
            fam = max(fam_surplus, key=lambda x: fam_surplus[x])
            fam_ids = [iid for iid in kept_ids if family_of[iid] == fam]
            # Prefer dropping from densest tail and non-multi images.
            fam_ids_sorted = sorted(
                fam_ids,
                key=lambda iid: (
                    multi_ready_of[iid],                          # False first
                    ["1","2-5","6-20","21-50","51-100",">100","0"].index(bucket_of[iid]) if bucket_of[iid] in ["1","2-5","6-20","21-50","51-100",">100","0"] else 999,
                    iid,
                ),
                reverse=True,
            )
            # Actually we want densest and non-multi first to drop.
            fam_ids_sorted = sorted(
                fam_ids,
                key=lambda iid: (
                    multi_ready_of[iid],  # False first
                    {"0":0, "1":1, "2-5":2, "6-20":3, "21-50":4, "51-100":5, ">100":6}.get(bucket_of[iid], 99)
                )
            )
            drop_id = fam_ids_sorted[-1] if fam_ids_sorted else None
            if drop_id is None:
                break
            kept_ids.remove(drop_id)
            excess -= 1
    elif len(kept_ids) < args.target_total:
        missing = args.target_total - len(kept_ids)
        pool_rest = [iid for iid in valid_ids if iid not in set(kept_ids)]
        rng.shuffle(pool_rest)
        kept_ids.extend(pool_rest[:missing])

    # Group-aware split
    split_by_id, source_dev_targets, source_actual_dev, fallback_used = assign_groups_to_dev_test(
        kept_ids=kept_ids,
        source_of=source_of,
        group_of=group_of,
        dev_fraction=args.dev_fraction,
        rng=rng,
    )

    # Materialize output images and records
    out_images_root = out_root / "images"
    kept_records: List[dict] = []
    dev_records: List[dict] = []
    test_records: List[dict] = []

    kept_set = set(kept_ids)
    for iid in kept_ids:
        rec = dict(rec_by_id[iid])  # shallow copy
        split = split_by_id[iid]
        rec["benchmark_split"] = split

        src = rec["source"]
        rel = rec["rgb_relpath"]
        src_img = candidate_root / rel
        dst_img = out_images_root / src / Path(rel).name
        materialize_file(src_img, dst_img, args.transfer, overwrite=True)
        rec["rgb_relpath"] = str(dst_img.relative_to(out_root)).replace(os.sep, "/")

        kept_records.append(rec)
        if split == "dev":
            dev_records.append(rec)
        else:
            test_records.append(rec)

    # Final audit table
    final_audit_rows = [audit_by_id[iid] for iid in kept_ids]
    final_audit_fields = list(final_audit_rows[0].keys()) if final_audit_rows else []
    write_csv_dicts(out_root / "final_audit_table.csv", final_audit_rows, final_audit_fields)
    write_jsonl(out_root / "annotations.jsonl", kept_records)
    write_jsonl(out_root / "dev.jsonl", dev_records)
    write_jsonl(out_root / "test.jsonl", test_records)

    kept_ids_sorted = sorted(kept_ids)
    dropped_ids_sorted = sorted(set(rec_by_id.keys()) - kept_set)
    (out_root / "kept_ids.txt").write_text("\n".join(kept_ids_sorted) + ("\n" if kept_ids_sorted else ""), encoding="utf-8")
    (out_root / "dropped_ids.txt").write_text("\n".join(dropped_ids_sorted) + ("\n" if dropped_ids_sorted else ""), encoding="utf-8")

    # Stats
    def summarize(records: List[dict]) -> dict:
        by_source = Counter(r["source"] for r in records)
        by_family = Counter(r.get("scene_family", "unknown") for r in records)
        by_split_source = Counter(r.get("split_source", "unspecified") for r in records)
        return {
            "num_images": len(records),
            "by_source": dict(sorted(by_source.items())),
            "by_scene_family": dict(sorted(by_family.items())),
            "by_split_source": dict(sorted(by_split_source.items())),
        }

    split_stats = {
        "dev": summarize(dev_records),
        "test": summarize(test_records),
        "source_dev_targets": source_dev_targets,
        "source_dev_actual": source_actual_dev,
        "fallback_used": fallback_used,
    }

    final_stats = summarize(kept_records)
    final_stats["num_multi_ready_any"] = sum(parse_bool(audit_by_id[iid].get("multi_ready_any")) for iid in kept_ids)
    final_stats["num_empty_images"] = sum(parse_bool(audit_by_id[iid].get("is_empty")) for iid in kept_ids)
    final_stats["by_density_bucket"] = dict(sorted(Counter(bucket_of[iid] for iid in kept_ids).items()))
    final_stats["source_targets_realized"] = dict(sorted(Counter(source_of[iid] for iid in kept_ids).items()))
    final_stats["family_targets_realized"] = dict(sorted(Counter(family_of[iid] for iid in kept_ids).items()))
    final_stats["dropped_manual_count"] = len(drop_ids)
    final_stats["dropped_total_count"] = len(dropped_ids_sorted)

    policy = {
        "input_candidate_root": str(candidate_root),
        "audit_csv": str(audit_csv),
        "target_total": args.target_total,
        "dev_fraction": args.dev_fraction,
        "seed": args.seed,
        "transfer": args.transfer,
        "drop_ids_file": str(args.drop_ids) if args.drop_ids else None,
        "source_specific_exclusions": {
            "acfr": "exclude mango subset by image_id / dominant_fine_class / meta.fruit_subset / class_fine",
        },
        "policy_excluded_count": len(policy_excluded_ids),
        "family_targets": family_targets,
        "per_family_source_targets": per_family_source_targets,
        "multi_fraction_default": multi_fraction_default,
    }

    (out_root / "final_stats.json").write_text(json.dumps(final_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "split_stats.json").write_text(json.dumps(split_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[DONE] Finalized T1 image pool.")
    print(f"  kept images  : {len(kept_records)}")
    print(f"  dev images   : {len(dev_records)}")
    print(f"  test images  : {len(test_records)}")
    print(f"  out root     : {out_root}")


if __name__ == "__main__":
    main()
