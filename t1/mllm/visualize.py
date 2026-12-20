#!/usr/bin/env python3
"""
Visualize AgroVG grounding predictions.

For each selected query, this script renders a side-by-side comparison:
  - left : ground-truth target boxes
  - right: model predicted boxes

Inputs:
  - query JSONL from AgroVG query generation
  - prediction JSONL from eval.py

Outputs:
  <out_root>/
    0001_<qid>.jpg
    0002_<qid>.jpg
    ...
"""

from __future__ import annotations

import argparse
import os
import random
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

from evaluate_grounding_predictions import (
    get_qid,
    load_jsonl,
    normalize_pred_boxes,
    per_query_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_ROOT = Path(os.environ.get("AGROVG_T1_ROOT", "data/t1"))

GT_COLOR = (46, 204, 113)
PRED_COLOR = (231, 76, 60)
TEXT_COLOR = (20, 20, 20)
BG_COLOR = (255, 255, 255)
PANEL_BG = (248, 248, 248)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render side-by-side GT vs prediction visuals for AgroVG.")
    ap.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    ap.add_argument("--queries-jsonl", type=Path, required=True)
    ap.add_argument("--predictions-jsonl", type=Path, required=True)
    ap.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Directory to write visualizations. Defaults to <predictions-jsonl parent>/visualized",
    )
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    ap.add_argument("--default-coord-system", choices=["auto", "pixel", "norm1", "norm1000"], default="auto")
    ap.add_argument("--default-box-format", choices=["xyxy", "xywh", "cxcywh"], default="xyxy")
    ap.add_argument("--max-images", type=int, default=50)
    ap.add_argument("--sample-mode", choices=["first", "random", "worst", "best"], default="first")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=1200, help="Resize each panel so the longest side is at most this")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def resolve_image_path(benchmark_root: Path, q: Dict[str, Any]) -> Path:
    rel = q.get("rgb_relpath") or q.get("image_path")
    if not rel:
        raise KeyError(f"Query {get_qid(q) or '<unknown>'} missing rgb_relpath/image_path")
    rel_path = Path(str(rel))
    if rel_path.is_absolute():
        return rel_path
    return benchmark_root / rel_path


def build_prediction_map(preds: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    pred_map: Dict[str, Dict[str, Any]] = {}
    for rec in preds:
        qid = get_qid(rec)
        if qid is not None:
            pred_map[str(qid)] = rec
    return pred_map


def fit_size(width: int, height: int, max_side: int) -> Tuple[int, int, float]:
    side = max(width, height)
    if side <= max_side:
        return width, height, 1.0
    scale = max_side / float(side)
    return int(round(width * scale)), int(round(height * scale)), scale


def scale_box(box: List[float], scale: float) -> List[float]:
    return [v * scale for v in box]


def draw_boxes(image: Image.Image, boxes: List[List[float]], color: Tuple[int, int, int], width: int = 4) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for b in boxes:
        if len(b) != 4:
            continue
        draw.rectangle(b, outline=color, width=width)
    return out


def panel_with_label(image: Image.Image, label: str, font: ImageFont.ImageFont) -> Image.Image:
    bar_h = 42
    canvas = Image.new("RGB", (image.width, image.height + bar_h), PANEL_BG)
    canvas.paste(image, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), label, fill=TEXT_COLOR, font=font)
    return canvas


def make_header(width: int, text_lines: List[str], font: ImageFont.ImageFont) -> Image.Image:
    line_h = 24
    pad = 12
    header_h = pad * 2 + line_h * len(text_lines)
    header = Image.new("RGB", (width, header_h), BG_COLOR)
    draw = ImageDraw.Draw(header)
    y = pad
    for line in text_lines:
        draw.text((pad, y), line, fill=TEXT_COLOR, font=font)
        y += line_h
    return header


def render_row(
    q: Dict[str, Any],
    pred_boxes: List[List[float]],
    image_path: Path,
    score: float,
    thr: float,
    max_side: int,
) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    new_w, new_h, scale = fit_size(img.width, img.height, max_side)
    if scale != 1.0:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    gt_boxes = [scale_box([float(v) for v in b], scale) for b in q.get("target_boxes", [])]
    pred_boxes_scaled = [scale_box([float(v) for v in b], scale) for b in pred_boxes]

    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
        small_font = font

    left = panel_with_label(draw_boxes(img, gt_boxes, GT_COLOR), "GT / Label", font)
    right = panel_with_label(draw_boxes(img, pred_boxes_scaled, PRED_COLOR), "Prediction", font)

    gap = 16
    pair = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), BG_COLOR)
    pair.paste(left, (0, 0))
    pair.paste(right, (left.width + gap, 0))

    query = str(q.get("query", ""))
    wrapped = textwrap.wrap(query, width=90) or [query]
    header_lines = [
        f"qid={get_qid(q)} | source={q.get('source')} | scene={q.get('scene_family')} | type={q.get('query_type')} | program={q.get('program_type')}",
        f"IoU-thr={thr:.2f} | F1={score:.3f} | GT={len(gt_boxes)} | Pred={len(pred_boxes_scaled)}",
        *[f"query: {line}" if idx == 0 else f"       {line}" for idx, line in enumerate(wrapped[:3])],
    ]
    header = make_header(pair.width, header_lines, small_font)

    canvas = Image.new("RGB", (pair.width, header.height + pair.height), BG_COLOR)
    canvas.paste(header, (0, 0))
    canvas.paste(pair, (0, header.height))
    return canvas


def select_rows(rows: List[Dict[str, Any]], max_images: int, sample_mode: str, sample_seed: int) -> List[Dict[str, Any]]:
    if max_images <= 0 or len(rows) <= max_images:
        return rows
    if sample_mode == "random":
        rng = random.Random(sample_seed)
        idxs = sorted(rng.sample(range(len(rows)), max_images))
        return [rows[i] for i in idxs]
    if sample_mode == "worst":
        return sorted(rows, key=lambda r: (r["score"], str(r["qid"])))[:max_images]
    if sample_mode == "best":
        return sorted(rows, key=lambda r: (-r["score"], str(r["qid"])))[:max_images]
    return rows[:max_images]


def main() -> None:
    args = parse_args()
    out_root = args.out_root or (args.predictions_jsonl.resolve().parent / "visualized")
    out_root.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and any(out_root.iterdir()):
        raise FileExistsError(f"{out_root} already contains files. Pass --overwrite to replace.")

    queries = load_jsonl(args.queries_jsonl)
    pred_map = build_prediction_map(load_jsonl(args.predictions_jsonl))

    rows: List[Dict[str, Any]] = []
    for q in queries:
        qid = get_qid(q)
        if qid is None:
            raise KeyError("Query record has no query_id/qid/id")
        pred_rec = pred_map.get(qid, {})
        pred_boxes, _ = normalize_pred_boxes(
            pred_rec,
            width=int(q["width"]),
            height=int(q["height"]),
            default_coord_system=args.default_coord_system,
            default_box_format=args.default_box_format,
        )
        metrics = per_query_metrics(
            [[float(v) for v in b] for b in q.get("target_boxes", [])],
            pred_boxes,
            args.iou_threshold,
        )
        rows.append(
            {
                "qid": qid,
                "query": q,
                "pred_boxes": pred_boxes,
                "score": float(metrics["f1"]),
                "image_path": resolve_image_path(args.benchmark_root, q),
            }
        )

    rows = select_rows(rows, args.max_images, args.sample_mode, args.sample_seed)
    if args.overwrite:
        for p in out_root.glob("*.jpg"):
            p.unlink()

    for idx, row in enumerate(rows, start=1):
        canvas = render_row(
            row["query"],
            row["pred_boxes"],
            row["image_path"],
            row["score"],
            args.iou_threshold,
            args.max_side,
        )
        out_path = out_root / f"{idx:04d}_{row['qid']}.jpg"
        canvas.save(out_path, quality=95)

    print(f"[DONE] Rendered {len(rows)} visualizations to {out_root}")


if __name__ == "__main__":
    main()
