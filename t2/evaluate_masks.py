#!/usr/bin/env python3
"""Evaluate AgroVG T2 grounding-mask predictions.

T2 ground truth is stored as one instance-id PNG per image plus query-level
``target_instance_local_ids``. For each query, the GT binary mask is:

    np.isin(instance_map, target_instance_local_ids)

Predictions are JSONL records keyed by ``query_id`` or ``qid``. The primary
format expected by this evaluator is:

    {"query_id": "...", "mask_path": "pred_masks/....png"}

The mask image is treated as foreground where pixel value > --pred-threshold.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AgroVG T2 mask predictions.")
    parser.add_argument(
        "--queries-jsonl",
        type=Path,
        required=True,
        help="T2 queries_dev.jsonl or queries_test.jsonl.",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        required=True,
        help="T2 root containing images/, instance_maps/, and queries/.",
    )
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        required=True,
        help="Prediction JSONL with query_id/qid and mask_path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for summary.json and per_query_results.jsonl.",
    )
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=None,
        help="Optional root joined with relative mask_path values.",
    )
    parser.add_argument(
        "--pred-threshold",
        type=int,
        default=0,
        help="Foreground threshold for predicted mask PNGs.",
    )
    parser.add_argument(
        "--empty-area-tolerance",
        type=int,
        default=0,
        help="Predicted foreground pixels allowed while still counting as empty.",
    )
    parser.add_argument(
        "--resize-predictions",
        action="store_true",
        default=True,
        help="Resize prediction masks to GT size with nearest-neighbor if needed.",
    )
    parser.add_argument(
        "--no-resize-predictions",
        dest="resize_predictions",
        action="store_false",
        help="Fail a prediction when its mask size differs from GT.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_lines(path: Path, rows: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(str(row) + "\n")


def get_qid(row: Dict[str, Any]) -> Optional[str]:
    for key in ("query_id", "qid", "id"):
        value = row.get(key)
        if value is not None:
            return str(value)
    return None


def resolve_benchmark_path(root: Path, rel: str) -> Path:
    rel_path = Path(str(rel))
    if rel_path.is_absolute():
        return rel_path
    return root / rel_path


def resolve_prediction_mask_path(
    mask_path: Any,
    predictions_jsonl: Path,
    prediction_root: Optional[Path],
    benchmark_root: Path,
) -> Optional[Path]:
    if mask_path is None:
        return None
    raw = str(mask_path).strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path if path.exists() else path

    candidates: List[Path] = []
    if prediction_root is not None:
        candidates.append(prediction_root / path)
    candidates.append(predictions_jsonl.parent / path)
    candidates.append(benchmark_root / path)

    seen = set()
    deduped: List[Path] = []
    for cand in candidates:
        resolved = cand.resolve()
        if resolved not in seen:
            deduped.append(resolved)
            seen.add(resolved)

    for cand in deduped:
        if cand.exists():
            return cand
    return deduped[0] if deduped else None


def load_gt_mask(root: Path, item: Dict[str, Any]) -> np.ndarray:
    mask_relpath = item.get("mask_relpath")
    if not mask_relpath:
        raise KeyError(f"Query {get_qid(item)} has no mask_relpath")
    mask_path = resolve_benchmark_path(root, str(mask_relpath))
    arr = np.array(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    target_ids = [int(v) for v in item.get("target_instance_local_ids", [])]
    if not target_ids:
        return np.zeros(arr.shape, dtype=bool)
    return np.isin(arr, target_ids)


def load_pred_mask(
    path: Optional[Path],
    shape: Tuple[int, int],
    threshold: int,
    resize: bool,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    info: Dict[str, Any] = {}
    if path is None:
        info["status"] = "missing_mask_path"
        return np.zeros(shape, dtype=bool), info
    if not path.exists():
        info["status"] = "missing_mask_file"
        info["path"] = str(path)
        return np.zeros(shape, dtype=bool), info

    image = Image.open(path).convert("L")
    expected_size = (shape[1], shape[0])
    if image.size != expected_size:
        info["original_size"] = list(image.size)
        info["expected_size"] = list(expected_size)
        if resize:
            image = image.resize(expected_size, resample=Image.Resampling.NEAREST)
            info["resized"] = True
        else:
            info["status"] = "shape_mismatch"
            return np.zeros(shape, dtype=bool), info

    arr = np.array(image)
    info["status"] = "ok"
    return arr > threshold, info


def safe_div_or_none(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def score_masks(gt: np.ndarray, pred: np.ndarray, empty_area_tolerance: int) -> Dict[str, Any]:
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    inter = int(np.logical_and(gt, pred).sum())
    gt_area = int(gt.sum())
    pred_area = int(pred.sum())
    return score_counts(gt_area, pred_area, inter, empty_area_tolerance)


def score_counts(gt_area: int, pred_area: int, inter: int, empty_area_tolerance: int = 0) -> Dict[str, Any]:
    """Use saved per-query counts to recompute overlap scores without mask files."""
    if not 0 <= inter <= min(gt_area, pred_area):
        raise ValueError("Intersection must be between zero and the smaller area.")
    union = gt_area + pred_area - inter
    gt_empty = gt_area == 0
    pred_empty = pred_area <= empty_area_tolerance

    if union == 0:
        iou = 1.0
    else:
        iou = inter / union
    denom = gt_area + pred_area
    dice = 1.0 if denom == 0 else (2.0 * inter / denom)

    return {
        "gt_area": gt_area,
        "pred_area": pred_area,
        "intersection": inter,
        "union": union,
        "iou": float(iou),
        "dice": float(dice),
        "gt_empty": gt_empty,
        "pred_empty": pred_empty,
        "empty_correct": bool(gt_empty and pred_empty),
        "false_positive_empty": bool(gt_empty and not pred_empty),
        "hit_iou_50": bool(iou >= 0.5),
        "hit_iou_75": bool(iou >= 0.75),
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "mIoU": None,
            "mDice": None,
            "cIoU": None,
            "cDice": None,
            "IoU@0.5": None,
            "IoU@0.75": None,
            "empty_acc": None,
            "empty_fpr": None,
        }

    count = len(rows)
    inter = sum(int(r["intersection"]) for r in rows)
    union = sum(int(r["union"]) for r in rows)
    gt_area = sum(int(r["gt_area"]) for r in rows)
    pred_area = sum(int(r["pred_area"]) for r in rows)
    empty_rows = [r for r in rows if bool(r["gt_empty"])]

    out = {
        "count": count,
        "mIoU": float(sum(float(r["iou"]) for r in rows) / count),
        "mDice": float(sum(float(r["dice"]) for r in rows) / count),
        "cIoU": safe_div_or_none(inter, union),
        "cDice": safe_div_or_none(2.0 * inter, gt_area + pred_area),
        "IoU@0.5": float(sum(1 for r in rows if r["hit_iou_50"]) / count),
        "IoU@0.75": float(sum(1 for r in rows if r["hit_iou_75"]) / count),
        "mean_gt_area": float(gt_area / count),
        "mean_pred_area": float(pred_area / count),
        "total_intersection": int(inter),
        "total_union": int(union),
    }
    if empty_rows:
        out["empty_acc"] = float(sum(1 for r in empty_rows if r["empty_correct"]) / len(empty_rows))
        out["empty_fpr"] = float(sum(1 for r in empty_rows if r["false_positive_empty"]) / len(empty_rows))
    else:
        out["empty_acc"] = None
        out["empty_fpr"] = None
    return out


def grouped_summary(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is None:
            value = "<missing>"
        groups[str(value)].append(row)
    return {name: summarize(group_rows) for name, group_rows in sorted(groups.items())}


def paper_metrics(positive, empty, positive_by_family):
    """Five positive-query metrics and one target-absent accuracy."""
    group_ious = [group["mIoU"] for group in positive_by_family.values()]
    return {
        "All-mIoU": positive["mIoU"],
        "Fam-mIoU": safe_div_or_none(sum(group_ious), len(group_ious)),
        "cIoU": positive["cIoU"],
        "IoU@.50": positive["IoU@0.5"],
        "IoU@.75": positive["IoU@0.75"],
        "E-Acc": empty["empty_acc"],
    }


def build_prediction_index(predictions: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    duplicate_counts: Counter[str] = Counter()
    malformed = 0
    for row in predictions:
        qid = get_qid(row)
        if qid is None:
            malformed += 1
            continue
        if qid in index:
            duplicate_counts[qid] += 1
        index[qid] = row
    return index, {
        "num_prediction_rows": len(predictions),
        "num_indexed_predictions": len(index),
        "num_malformed_prediction_rows": malformed,
        "duplicate_qids": dict(duplicate_counts),
    }


def main() -> None:
    args = parse_args()
    queries_jsonl = args.queries_jsonl.resolve()
    benchmark_root = args.benchmark_root.resolve()
    predictions_jsonl = args.predictions_jsonl.resolve()
    prediction_root = args.prediction_root.resolve() if args.prediction_root else None
    out_dir = (args.out_dir or predictions_jsonl.parent / "eval").resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {out_dir}. Use --overwrite.")

    queries = load_jsonl(queries_jsonl)
    predictions = load_jsonl(predictions_jsonl)
    pred_index, pred_index_stats = build_prediction_index(predictions)

    per_query: List[Dict[str, Any]] = []
    missing_predictions: List[str] = []
    warnings: Counter[str] = Counter()
    warning_examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for item in queries:
        qid = get_qid(item)
        if qid is None:
            raise KeyError("Query record has no query_id/qid/id")

        gt_mask = load_gt_mask(benchmark_root, item)
        pred_row = pred_index.get(qid)
        if pred_row is None:
            missing_predictions.append(qid)
            pred_mask_path = None
        else:
            pred_mask_path = resolve_prediction_mask_path(
                pred_row.get("mask_path") or pred_row.get("pred_mask_path"),
                predictions_jsonl=predictions_jsonl,
                prediction_root=prediction_root,
                benchmark_root=benchmark_root,
            )

        pred_mask, mask_info = load_pred_mask(
            pred_mask_path,
            shape=gt_mask.shape,
            threshold=args.pred_threshold,
            resize=args.resize_predictions,
        )
        status = str(mask_info.get("status", "unknown"))
        if status != "ok":
            warnings[status] += 1
            if len(warning_examples[status]) < 10:
                warning_examples[status].append({"query_id": qid, **mask_info})
        elif mask_info.get("resized"):
            warnings["resized"] += 1
            if len(warning_examples["resized"]) < 10:
                warning_examples["resized"].append({"query_id": qid, **mask_info})

        scores = score_masks(gt_mask, pred_mask, args.empty_area_tolerance)
        per_query.append({
            "query_id": qid,
            "image_id": item.get("image_id"),
            "query": item.get("query"),
            "query_type": item.get("query_type"),
            "program_type": item.get("program_type"),
            "source": item.get("source"),
            "scene_family": item.get("scene_family"),
            "target_family": (item.get("meta") or {}).get("target_family"),
            "target_count": int(item.get("target_count", 0) or 0),
            "is_empty": bool(item.get("is_empty", scores["gt_empty"])),
            "mask_path": str(pred_mask_path) if pred_mask_path is not None else None,
            **scores,
        })

    positive_rows = [r for r in per_query if not bool(r["gt_empty"])]
    empty_rows = [r for r in per_query if bool(r["gt_empty"])]
    summary = {
        "queries_jsonl": str(queries_jsonl),
        "benchmark_root": str(benchmark_root),
        "predictions_jsonl": str(predictions_jsonl),
        "num_queries": len(queries),
        "num_predictions": len(predictions),
        "num_missing_predictions": len(missing_predictions),
        "overall": summarize(per_query),
        "positive": summarize(positive_rows),
        "empty": summarize(empty_rows),
        "by_query_type": grouped_summary(per_query, "query_type"),
        "by_program_type": grouped_summary(per_query, "program_type"),
        "by_source": grouped_summary(per_query, "source"),
        "by_scene_family": grouped_summary(per_query, "scene_family"),
        "by_target_family": grouped_summary(per_query, "target_family"),
        "prediction_index": pred_index_stats,
        "warnings": dict(warnings),
    }

    summary["positive_by_target_family"] = grouped_summary(positive_rows, "target_family")
    summary["paper_metrics"] = paper_metrics(
        summary["positive"], summary["empty"], summary["positive_by_target_family"]
    )
    write_json(out_dir / "summary.json", summary)
    write_jsonl(out_dir / "per_query_results.jsonl", per_query)
    write_lines(out_dir / "missing_predictions.txt", missing_predictions)
    write_json(out_dir / "parse_warnings.json", {
        "counts": dict(warnings),
        "examples": warning_examples,
    })

    if warnings:
        print(f"[WARN] Mask handling: {dict(warnings)}. Check parse_warnings.json.")
    print(json.dumps(summary["paper_metrics"], ensure_ascii=False, indent=2))
    print(f"[DONE] T2 mask evaluation saved to {out_dir}")


if __name__ == "__main__":
    main()
