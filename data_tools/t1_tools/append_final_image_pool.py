#!/usr/bin/env python3
"""
Append a delta final image pool onto an existing finalized T1 image pool
without changing the already selected base images.

Typical use case
----------------
You already finalized a benchmark image pool with 04_build_t1_final_split.py.
Later, you create a small extra pool from a new source (for example Dumortier)
and want to add those images on top of the old final pool, instead of rerunning
the whole 01-04 pipeline and changing the original sampled images.

Inputs
------
<base_final_root>/
  images/
  annotations.jsonl
  dev.jsonl
  test.jsonl

<delta_final_root>/
  images/
  annotations.jsonl
  dev.jsonl
  test.jsonl

Output
------
<out_root>/
  images/
  annotations.jsonl
  dev.jsonl
  test.jsonl
  final_audit_table.csv      # merged if available in inputs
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
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{ln}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_csv_dicts(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def materialize_file(src: Path, dst: Path, mode: str, overwrite: bool = False) -> None:
    ensure_dir(dst.parent)
    src_real = Path(os.path.realpath(src))
    if dst.exists() or dst.is_symlink():
        if overwrite:
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        else:
            return
    if mode == "copy":
        shutil.copy2(src_real, dst)
        return
    if mode == "hardlink":
        try:
            os.link(src_real, dst)
            return
        except OSError:
            shutil.copy2(src_real, dst)
            return
    try:
        os.symlink(os.path.abspath(src_real), dst)
    except OSError:
        shutil.copy2(src_real, dst)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Append a delta final image pool to a frozen finalized pool.")
    p.add_argument("--base-final-root", type=Path, required=True, help="Existing frozen final pool from step 04")
    p.add_argument("--delta-final-root", type=Path, required=True, help="Extra finalized pool to append")
    p.add_argument("--out-root", type=Path, required=True, help="Output root for the merged final pool")
    p.add_argument("--transfer", choices=["symlink", "copy", "hardlink"], default="symlink")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def validate_final_root(root: Path) -> None:
    required = [
        root / "annotations.jsonl",
        root / "dev.jsonl",
        root / "test.jsonl",
        root / "images",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files under {root}: {missing}")


def merge_annotations(base_rows: List[dict], delta_rows: List[dict]) -> List[dict]:
    seen = set()
    merged: List[dict] = []
    for row in list(base_rows) + list(delta_rows):
        image_id = str(row.get("image_id", "")).strip()
        if not image_id:
            raise ValueError("Found annotation row without image_id")
        if image_id in seen:
            raise ValueError(f"Duplicate image_id while merging final pools: {image_id}")
        seen.add(image_id)
        merged.append(row)
    return merged


def union_fieldnames(rows_a: List[dict], rows_b: List[dict]) -> List[str]:
    fields: List[str] = []
    for rows in (rows_a, rows_b):
        for row in rows:
            for key in row.keys():
                if key not in fields:
                    fields.append(key)
    return fields


def summarize(records: List[dict]) -> dict:
    by_source = Counter(str(r.get("source", "unknown")) for r in records)
    by_family = Counter(str(r.get("scene_family", "unknown")) for r in records)
    by_split_source = Counter(str(r.get("split_source", "unspecified")) for r in records)
    return {
        "num_images": len(records),
        "by_source": dict(sorted(by_source.items())),
        "by_scene_family": dict(sorted(by_family.items())),
        "by_split_source": dict(sorted(by_split_source.items())),
    }


def main() -> None:
    args = parse_args()

    validate_final_root(args.base_final_root)
    validate_final_root(args.delta_final_root)

    out_root = args.out_root
    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_root} already exists. Pass --overwrite to replace.")
        shutil.rmtree(out_root)
    ensure_dir(out_root)

    base_annotations = load_jsonl(args.base_final_root / "annotations.jsonl")
    base_dev = load_jsonl(args.base_final_root / "dev.jsonl")
    base_test = load_jsonl(args.base_final_root / "test.jsonl")

    delta_annotations = load_jsonl(args.delta_final_root / "annotations.jsonl")
    delta_dev = load_jsonl(args.delta_final_root / "dev.jsonl")
    delta_test = load_jsonl(args.delta_final_root / "test.jsonl")

    merged_annotations = merge_annotations(base_annotations, delta_annotations)
    merged_dev = merge_annotations(base_dev, delta_dev)
    merged_test = merge_annotations(base_test, delta_test)

    # Materialize images using each record's existing rgb_relpath.
    for root, rows in (
        (args.base_final_root, base_annotations),
        (args.delta_final_root, delta_annotations),
    ):
        for row in rows:
            rel = Path(str(row["rgb_relpath"]))
            src_img = root / rel
            dst_img = out_root / rel
            if not src_img.exists():
                raise FileNotFoundError(f"Missing image referenced by {root}: {src_img}")
            materialize_file(src_img, dst_img, args.transfer, overwrite=False)

    write_jsonl(out_root / "annotations.jsonl", merged_annotations)
    write_jsonl(out_root / "dev.jsonl", merged_dev)
    write_jsonl(out_root / "test.jsonl", merged_test)

    base_audit = args.base_final_root / "final_audit_table.csv"
    delta_audit = args.delta_final_root / "final_audit_table.csv"
    if base_audit.exists() or delta_audit.exists():
        rows_a = load_csv_dicts(base_audit) if base_audit.exists() else []
        rows_b = load_csv_dicts(delta_audit) if delta_audit.exists() else []
        fieldnames = union_fieldnames(rows_a, rows_b)
        write_csv_dicts(out_root / "final_audit_table.csv", rows_a + rows_b, fieldnames)

    kept_ids = sorted(str(r["image_id"]) for r in merged_annotations)
    (out_root / "kept_ids.txt").write_text("\n".join(kept_ids) + ("\n" if kept_ids else ""), encoding="utf-8")
    (out_root / "dropped_ids.txt").write_text("", encoding="utf-8")

    final_stats = summarize(merged_annotations)
    final_stats["source_targets_realized"] = dict(sorted(Counter(str(r.get("source", "unknown")) for r in merged_annotations).items()))
    final_stats["family_targets_realized"] = dict(sorted(Counter(str(r.get("scene_family", "unknown")) for r in merged_annotations).items()))

    split_stats = {
        "dev": summarize(merged_dev),
        "test": summarize(merged_test),
        "source_dev_actual": dict(sorted(Counter(str(r.get("source", "unknown")) for r in merged_dev).items())),
    }

    policy = {
        "mode": "append_final_image_pool",
        "base_final_root": str(args.base_final_root),
        "delta_final_root": str(args.delta_final_root),
        "transfer": args.transfer,
        "base_num_images": len(base_annotations),
        "delta_num_images": len(delta_annotations),
        "merged_num_images": len(merged_annotations),
        "note": "Base final pool is kept unchanged; delta pool is appended on top.",
    }

    (out_root / "final_stats.json").write_text(json.dumps(final_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "split_stats.json").write_text(json.dumps(split_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[DONE] Appended final image pools.")
    print(f"  base images  : {len(base_annotations)}")
    print(f"  delta images : {len(delta_annotations)}")
    print(f"  merged images: {len(merged_annotations)}")
    print(f"  out root     : {out_root}")


if __name__ == "__main__":
    main()
