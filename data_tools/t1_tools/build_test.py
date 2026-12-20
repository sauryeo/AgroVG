#!/usr/bin/env python3
"""
Build a lightweight QC gallery for a T1 benchmark candidate pool.

What it does
------------
Given a T1 candidate subset with:
  - images/
  - annotations.jsonl

this script will:
  1) render one bbox overlay image per sample;
  2) compute image-level QC statistics;
  3) generate a review.csv for manual inspection / filtering;
  4) generate a small review_stats.json summary.

Recommended use
---------------
Run this AFTER `sample_t1_benchmark.py` on the 6600-image candidate set.
Then manually inspect high-priority images first and mark `manual_decision`
in review.csv before any optional manual filtering.

Input schema assumption
-----------------------
Each line in annotations.jsonl is one image record like:
{
  "image_id": ...,
  "source": ...,
  "sensor_type": ...,
  "scene_family": ...,
  "rgb_relpath": "images/...",
  "width": ...,
  "height": ...,
  "group_id": ...,
  "split_source": ...,
  "meta": {...},
  "instances": [
    {
      "object_id": ...,
      "class_family_global": ...,
      "class_coarse": ...,
      "class_fine": ...,
      "bbox_xyxy": [x1, y1, x2, y2],
      "ignore_for_query_generation": false,
      ...
    }
  ]
}

Output
------
<out_root>/
  overlays/
    <source>/
      <image_id>.png
  review.csv
  review_stats.json

Typical usage
-------------
python build_t1_qc_gallery.py \
  --benchmark-root /path/to/t1_benchmark_6600_candidate \
  --out-root /path/to/t1_benchmark_6600_qc \
  --max-render-side 1600
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from PIL import Image, ImageDraw, ImageFont

REQUIRED_IMAGE_KEYS = {
    "image_id",
    "source",
    "sensor_type",
    "scene_family",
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
}

COLOR_MAP = {
    "crop": (50, 205, 50),
    "weed": (255, 69, 0),
    "fruit": (255, 165, 0),
    "pest": (186, 85, 211),
    "disease": (255, 215, 0),
    "wheat_head": (0, 191, 255),
    "tree": (34, 139, 34),
    "unknown": (255, 255, 255),
}
IGNORED_COLOR = (160, 160, 160)

DENSITY_BUCKETS = [
    (0, 0, "0"),
    (1, 1, "1"),
    (2, 5, "2-5"),
    (6, 20, "6-20"),
    (21, 50, "21-50"),
    (51, 100, "51-100"),
    (101, 10**12, ">100"),
]

SIZE_BUCKETS = [
    (0.0, 0.0005, "tiny"),
    (0.0005, 0.005, "small"),
    (0.005, 0.05, "medium"),
    (0.05, 1.0, "large"),
]

FULL_FAMILY_SET = {"crop", "weed", "fruit", "pest", "disease", "wheat_head", "tree"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build bbox overlay QC gallery for a T1 candidate subset.")
    parser.add_argument("--benchmark-root", type=Path, default=Path("data/work/t1_source_pool/03_t1"), help="Directory containing images/ and annotations.jsonl")
    parser.add_argument("--out-root", type=Path, default=Path("data/work/t1_source_pool/03_t1/test"), help="Output QC directory")
    parser.add_argument("--max-render-side", type=int, default=1600, help="Resize longest side to this for overlays")
    parser.add_argument("--line-width", type=int, default=2, help="Bounding box line width")
    parser.add_argument("--max-box-labels", type=int, default=30, help="Max per-box labels to render per image")
    parser.add_argument("--show-ignored", action="store_true", help="Also draw ignored objects in gray")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing overlays/review outputs")
    parser.add_argument("--strict", action="store_true", help="Fail on malformed records/images instead of skipping")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> List[dict]:
    out: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Malformed JSON in {path} line {line_no}: {e}") from e
    return out


def write_csv(path: Path, rows: List[dict]) -> None:
    ensure_dir(path.parent)
    if not rows:
        raise ValueError("No rows to write")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def bbox_valid_xyxy(bbox: List[int], width: int, height: int) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except Exception:
        return False
    if x2 <= x1 or y2 <= y1:
        return False
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return False
    return True


def density_bucket(n: int) -> str:
    for lo, hi, name in DENSITY_BUCKETS:
        if lo <= n <= hi:
            return name
    return ">100"


def size_bucket(v: float) -> str:
    for lo, hi, name in SIZE_BUCKETS:
        if lo <= v < hi or (name == "large" and v <= hi):
            return name
    return "large"


def mean_or_zero(vals: List[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def median_or_zero(vals: List[float]) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    m = len(vals) // 2
    if len(vals) % 2 == 1:
        return float(vals[m])
    return float((vals[m - 1] + vals[m]) / 2.0)


def summarize_counter(counter: Counter) -> str:
    if not counter:
        return ""
    return ";".join(f"{k}:{counter[k]}" for k in sorted(counter))


def dominant_label(counter: Counter) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]


def topk_labels(counter: Counter, k: int = 3) -> str:
    if not counter:
        return ""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[:k]
    return ";".join(f"{kk}:{vv}" for kk, vv in items)


def validate_record(record: dict) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    missing = [k for k in REQUIRED_IMAGE_KEYS if k not in record]
    if missing:
        errors.append(f"missing image-level keys: {missing}")
        return False, errors

    width = record.get("width")
    height = record.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        errors.append(f"invalid size: width={width}, height={height}")
        return False, errors

    instances = record.get("instances")
    if not isinstance(instances, list):
        errors.append("instances must be a list")
        return False, errors

    seen_obj_ids = set()
    for idx, ins in enumerate(instances):
        miss = [k for k in REQUIRED_INSTANCE_KEYS if k not in ins]
        if miss:
            errors.append(f"instance[{idx}] missing keys: {miss}")
            continue
        obj_id = ins.get("object_id")
        if obj_id in seen_obj_ids:
            errors.append(f"duplicate object_id within image: {obj_id}")
        seen_obj_ids.add(obj_id)
        bbox = ins.get("bbox_xyxy")
        if not bbox_valid_xyxy(bbox, width, height):
            errors.append(f"invalid bbox for object_id={obj_id}: {bbox}")

    return len(errors) == 0, errors


def compute_image_features(record: dict) -> dict:
    width = int(record["width"])
    height = int(record["height"])
    image_area = float(width * height)

    instances = record["instances"]
    queryable = [x for x in instances if not bool(x.get("ignore_for_query_generation", False))]
    ignored = [x for x in instances if bool(x.get("ignore_for_query_generation", False))]

    fam_all = Counter(x.get("class_family_global", "") for x in instances)
    fam_q = Counter(x.get("class_family_global", "") for x in queryable)
    coarse_q = Counter(x.get("class_coarse", "") for x in queryable)
    fine_q = Counter(x.get("class_fine", "") for x in queryable)

    rel_areas = []
    for ins in queryable:
        x1, y1, x2, y2 = [float(v) for v in ins["bbox_xyxy"]]
        rel_areas.append(((x2 - x1) * (y2 - y1)) / image_area if image_area > 0 else 0.0)

    n_total = len(instances)
    n_queryable = len(queryable)
    n_ignore = len(ignored)
    ignore_ratio = (n_ignore / n_total) if n_total > 0 else 0.0
    med_rel = median_or_zero(rel_areas)
    mean_rel = mean_or_zero(rel_areas)
    max_rel = max(rel_areas) if rel_areas else 0.0
    min_rel = min(rel_areas) if rel_areas else 0.0
    present_fams = {k for k, v in fam_q.items() if v > 0 and k}
    absent_fams = sorted(FULL_FAMILY_SET - present_fams)

    auto_flags: List[str] = []
    if n_queryable == 0:
        auto_flags.append("no_queryable_instances")
    if density_bucket(n_queryable) in {"51-100", ">100"}:
        auto_flags.append("high_density")
    elif density_bucket(n_queryable) == "21-50":
        auto_flags.append("mid_high_density")
    if ignore_ratio >= 0.30:
        auto_flags.append("high_ignore_ratio")
    if max_rel >= 0.40:
        auto_flags.append("very_large_box")
    elif max_rel >= 0.20:
        auto_flags.append("large_box")
    if med_rel > 0 and med_rel < 0.0005:
        auto_flags.append("tiny_targets")
    elif med_rel > 0 and med_rel < 0.0015:
        auto_flags.append("small_targets")

    if "no_queryable_instances" in auto_flags or "high_density" in auto_flags or "very_large_box" in auto_flags:
        priority = "high"
    elif auto_flags:
        priority = "medium"
    else:
        priority = "low"

    return {
        "num_instances": n_total,
        "num_queryable_instances": n_queryable,
        "num_ignore_instances": n_ignore,
        "ignore_ratio": round(ignore_ratio, 6),
        "is_empty": int(n_queryable == 0),
        "density_bucket": density_bucket(n_queryable),
        "mean_box_area_ratio": round(mean_rel, 8),
        "median_box_area_ratio": round(med_rel, 8),
        "min_box_area_ratio": round(min_rel, 8),
        "max_box_area_ratio": round(max_rel, 8),
        "size_bucket_by_median_box": size_bucket(med_rel),
        "families_queryable": summarize_counter(fam_q),
        "coarse_queryable": summarize_counter(coarse_q),
        "top3_fine_queryable": topk_labels(fine_q, 3),
        "dominant_family_queryable": dominant_label(fam_q),
        "dominant_coarse_queryable": dominant_label(coarse_q),
        "present_family_set": ";".join(sorted(present_fams)),
        "absent_family_set": ";".join(absent_fams),
        "single_ready": int(n_queryable >= 1),
        "multi_ready_any": int(n_queryable >= 2),
        "class_conditional_empty_ready": int(len(absent_fams) > 0),
        "review_priority": priority,
        "auto_flags": ";".join(auto_flags),
    }


def choose_draw_color(ins: dict) -> Tuple[int, int, int]:
    fam = str(ins.get("class_family_global", ins.get("class_coarse", "unknown")))
    if bool(ins.get("ignore_for_query_generation", False)):
        return IGNORED_COLOR
    return COLOR_MAP.get(fam, COLOR_MAP["unknown"])


def fit_to_max_side(img: Image.Image, max_side: int) -> Tuple[Image.Image, float]:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR), scale


def try_load_font(size: int = 14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def draw_text_box(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, font, fill, bg):
    try:
        bbox = draw.textbbox(xy, text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except Exception:
        tw, th = draw.textlength(text, font=font), 12
    x, y = xy
    draw.rectangle([x, y, x + tw + 4, y + th + 4], fill=bg)
    draw.text((x + 2, y + 2), text, fill=fill, font=font)


def render_overlay(record: dict, src_image_path: Path, out_path: Path, max_render_side: int, line_width: int,
                   max_box_labels: int, show_ignored: bool) -> None:
    with Image.open(src_image_path) as im:
        im = im.convert("RGB")
        original_w, original_h = im.size
        im, scale = fit_to_max_side(im, max_render_side)

    draw = ImageDraw.Draw(im)
    font_small = try_load_font(14)
    font_header = try_load_font(16)

    features = compute_image_features(record)

    # Header strip
    header = (
        f"{record['image_id']} | src={record['source']} | fam={record['scene_family']} | "
        f"n={features['num_instances']} q={features['num_queryable_instances']} | "
        f"dens={features['density_bucket']} | prio={features['review_priority']}"
    )
    draw_text_box(draw, (6, 6), header, font_header, fill=(255, 255, 255), bg=(0, 0, 0))

    # Draw boxes; label only the largest few queryable objects to avoid clutter.
    instances = list(record.get("instances", []))
    labeled_candidates = []
    for ins in instances:
        if bool(ins.get("ignore_for_query_generation", False)):
            continue
        x1, y1, x2, y2 = [float(v) for v in ins["bbox_xyxy"]]
        area = (x2 - x1) * (y2 - y1)
        labeled_candidates.append((area, ins))
    labeled_candidates.sort(key=lambda x: x[0], reverse=True)
    labeled_ids = {ins["object_id"] for _, ins in labeled_candidates[:max_box_labels]}

    for ins in instances:
        is_ignored = bool(ins.get("ignore_for_query_generation", False))
        if is_ignored and not show_ignored:
            continue
        x1, y1, x2, y2 = [float(v) for v in ins["bbox_xyxy"]]
        sx1, sy1, sx2, sy2 = [v * scale for v in (x1, y1, x2, y2)]
        color = choose_draw_color(ins)
        for t in range(max(1, line_width)):
            draw.rectangle([sx1 - t, sy1 - t, sx2 + t, sy2 + t], outline=color)
        if ins["object_id"] in labeled_ids:
            label = str(ins.get("class_fine") or ins.get("class_coarse") or "obj")
            if is_ignored:
                label += " *"
            draw_text_box(draw, (int(sx1), max(0, int(sy1) - 18)), label, font_small, fill=(0, 0, 0), bg=color)

    ensure_dir(out_path.parent)
    im.save(out_path)


def build_review_row(record: dict, features: dict, overlay_relpath: str) -> dict:
    row = {
        "image_id": record["image_id"],
        "source": record["source"],
        "scene_family": record["scene_family"],
        "sensor_type": record["sensor_type"],
        "split_source": record.get("split_source", "unspecified"),
        "group_id": record["group_id"],
        "rgb_relpath": record["rgb_relpath"],
        "overlay_relpath": overlay_relpath,
        "width": record["width"],
        "height": record["height"],
        **features,
        "manual_decision": "pending",
        "manual_reason": "",
        "manual_notes": "",
        "reviewer": "",
    }
    return row


def main() -> None:
    args = parse_args()
    bench_root = args.benchmark_root
    ann_path = bench_root / "annotations.jsonl"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotations.jsonl under {bench_root}")

    ensure_dir(args.out_root)
    overlays_root = args.out_root / "overlays"
    ensure_dir(overlays_root)

    review_csv = args.out_root / "review.csv"
    review_stats_json = args.out_root / "review_stats.json"
    if (review_csv.exists() or review_stats_json.exists()) and not args.overwrite:
        raise FileExistsError(f"Review outputs already exist under {args.out_root}; use --overwrite")

    records = read_jsonl(ann_path)

    rows: List[dict] = []
    bad_records = 0
    by_priority = Counter()
    by_source_priority = defaultdict(Counter)
    by_auto_flag = Counter()

    for idx, rec in enumerate(records, start=1):
        ok, errors = validate_record(rec)
        if not ok:
            if args.strict:
                raise ValueError(f"Malformed record image_id={rec.get('image_id')}: {'; '.join(errors)}")
            bad_records += 1
            continue

        img_path = bench_root / rec["rgb_relpath"]
        if not img_path.exists():
            if args.strict:
                raise FileNotFoundError(f"Missing image file for image_id={rec['image_id']}: {img_path}")
            bad_records += 1
            continue

        overlay_relpath = Path("overlays") / rec["source"] / f"{rec['image_id']}.png"
        overlay_abs = args.out_root / overlay_relpath
        render_overlay(
            rec,
            img_path,
            overlay_abs,
            max_render_side=args.max_render_side,
            line_width=args.line_width,
            max_box_labels=args.max_box_labels,
            show_ignored=args.show_ignored,
        )

        features = compute_image_features(rec)
        row = build_review_row(rec, features, str(overlay_relpath).replace(os.sep, "/"))
        rows.append(row)

        by_priority[features["review_priority"]] += 1
        by_source_priority[rec["source"]][features["review_priority"]] += 1
        flags = [x for x in features["auto_flags"].split(";") if x]
        for f in flags:
            by_auto_flag[f] += 1

        if idx % 500 == 0:
            print(f"[INFO] rendered {idx}/{len(records)} overlays", flush=True)

    # Sort review rows: high priority first, then source, then more queryable instances.
    prio_order = {"high": 0, "medium": 1, "low": 2}
    rows.sort(key=lambda r: (prio_order.get(r["review_priority"], 99), r["source"], -int(r["num_queryable_instances"]), r["image_id"]))

    write_csv(review_csv, rows)

    stats = {
        "num_images": len(rows),
        "num_bad_records_skipped": bad_records,
        "by_priority": {k: by_priority[k] for k in sorted(by_priority)},
        "by_source_priority": {
            src: {k: by_source_priority[src][k] for k in sorted(by_source_priority[src])}
            for src in sorted(by_source_priority)
        },
        "by_auto_flag": {k: by_auto_flag[k] for k in sorted(by_auto_flag)},
        "render": {
            "max_render_side": args.max_render_side,
            "line_width": args.line_width,
            "max_box_labels": args.max_box_labels,
            "show_ignored": args.show_ignored,
        },
    }
    review_stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[DONE] QC gallery built.")
    print(f"  overlays dir : {overlays_root}")
    print(f"  review.csv   : {review_csv}")
    print(f"  stats.json   : {review_stats_json}")
    print(f"  images       : {len(rows)}")
    print(f"  skipped      : {bad_records}")


if __name__ == "__main__":
    main()
