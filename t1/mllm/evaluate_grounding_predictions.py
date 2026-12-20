#!/usr/bin/env python3
"""
Evaluate T1 Generalized Instance Grounding predictions.

Expected GT format
------------------
queries_*.jsonl produced by AgroVG query generation, where each record contains at least:
  - query_id or qid
  - image_id
  - width, height
  - query_type in {single, multi, empty}
  - target_boxes : list[[x1,y1,x2,y2], ...]
  - source, scene_family, program_type

Expected prediction format
--------------------------
JSONL with one record per query_id/qid. The evaluator is intentionally permissive.
Supported examples:

1) Native structured output
   {"qid": "dev_T1_000001", "boxes": [[10,20,30,40], [50,60,70,80]]}

2) Nested output
   {"qid": "...", "prediction": {"boxes": [[...], ...]}}
   {"qid": "...", "output": {"boxes": [[...], ...]}}

3) Text / raw response
   {"qid": "...", "response": "{\"boxes\": [[10,20,30,40]]}"}
   {"qid": "...", "text": "boxes: [[10,20,30,40], [50,60,70,80]]"}

Coordinate systems
------------------
Use per-record field `coord_system` when available, otherwise the evaluator falls back to
`--default-coord-system`.
Supported coordinate systems:
  - pixel    : coordinates are absolute image pixels
  - norm1    : coordinates are normalized to [0,1]
  - norm1000 : coordinates are normalized to [0,1000]
  - auto     : heuristic inference (works in many cases, but explicit is better)

Supported box formats:
  - xyxy     : [x1, y1, x2, y2]
  - xywh     : [x, y, w, h]
  - cxcywh   : [cx, cy, w, h]
Use per-record field `box_format` when available, otherwise `--default-box-format`.

Outputs
-------
<out_root>/
  summary.json               # overall, single, multi, empty + grouped breakdowns
  per_query_results.jsonl    # detailed per-query scores at all IoU thresholds
  missing_predictions.txt    # qids with no prediction record
  parse_warnings.json        # malformed / clipped / discarded prediction statistics

Metric design
-------------
T1 is evaluated as a set prediction task:
  - overall main score: Set-F1@0.5 and Set-F1@0.75 (macro and micro)
  - single subset     : Acc@0.5 and Acc@0.75 (strict: exactly one predicted box)
  - multi subset      : Set-F1@0.5 and Set-F1@0.75
  - empty subset      : Empty Accuracy and False Positive Rate

Matching uses maximum-cardinality bipartite matching under the IoU threshold.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line) + "\n")


# -----------------------------------------------------------------------------
# Prediction parsing
# -----------------------------------------------------------------------------

NUM_RE = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate T1 bbox predictions against query-level GT.")
    ap.add_argument(
        "--benchmark-root",
        type=Path,
        default=ROOT,
        help="AgroVG root containing query/ and predictions/",
    )
    ap.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="Used to resolve default query path when --queries-jsonl is omitted.",
    )
    ap.add_argument("--queries-jsonl", type=Path, default=None, help="queries_dev.jsonl or queries_test.jsonl")
    ap.add_argument("--predictions-jsonl", type=Path, required=True, help="Model predictions JSONL")
    ap.add_argument("--out-root", type=Path, default=None, help="Evaluation output directory")
    ap.add_argument("--iou-thresholds", nargs="+", type=float, default=[0.5, 0.75])
    ap.add_argument(
        "--default-coord-system",
        choices=["auto", "pixel", "norm1", "norm1000"],
        default="auto",
        help="Fallback coordinate system when a prediction record does not specify one.",
    )
    ap.add_argument(
        "--default-box-format",
        choices=["xyxy", "xywh", "cxcywh"],
        default="xyxy",
        help="Fallback box format when a prediction record does not specify one.",
    )
    ap.add_argument(
        "--duplicate-policy",
        choices=["last", "first", "error"],
        default="last",
        help="How to handle duplicate qids in predictions.",
    )
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def resolve_default_paths(args: argparse.Namespace) -> argparse.Namespace:
    if args.queries_jsonl is None:
        args.queries_jsonl = args.benchmark_root / "queries" / f"queries_{args.split}.jsonl"
    if args.out_root is None:
        pred_stem = args.predictions_jsonl.stem
        args.out_root = args.benchmark_root / "eval" / pred_stem
    return args


def get_qid(rec: Dict[str, Any]) -> Optional[str]:
    for k in ["qid", "query_id", "id"]:
        if k in rec and rec[k] is not None:
            return str(rec[k])
    return None


def parse_box_list_like(val: Any) -> Optional[List[List[float]]]:
    # list-based structured input
    if isinstance(val, list):
        if len(val) == 4 and all(isinstance(x, (int, float)) for x in val):
            return [[float(x) for x in val]]
        out: List[List[float]] = []
        for item in val:
            if isinstance(item, list) and len(item) == 4 and all(isinstance(x, (int, float)) for x in item):
                out.append([float(x) for x in item])
            elif isinstance(item, dict):
                parsed = parse_box_dict(item)
                if parsed is not None:
                    out.append(parsed)
                else:
                    return None
            else:
                return None
        return out

    # string-based structured input
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        # try JSON / literal parsing first
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(s)
                boxes = parse_box_list_like(parsed)
                if boxes is not None:
                    return boxes
            except Exception:
                pass
        # fallback to regex extraction of bracketed quadruples
        boxes = parse_boxes_from_text(s)
        return boxes

    return None


def parse_box_dict(d: Dict[str, Any]) -> Optional[List[float]]:
    # direct xyxy fields
    if all(k in d for k in ["x1", "y1", "x2", "y2"]):
        try:
            return [float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])]
        except Exception:
            return None
    # bbox key nested
    if "bbox" in d:
        return parse_box_list_like(d["bbox"])[0] if parse_box_list_like(d["bbox"]) else None
    return None


def extract_json_array_after_boxes_key(text: str) -> Optional[str]:
    # find "boxes": [ ... ] and return the bracketed array with balanced brackets
    m = re.search(r'(["\']boxes["\']\s*:\s*\[)', text)
    if not m:
        return None
    start = m.end() - 1  # points to the opening '['
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_boxes_from_text(text: str) -> List[List[float]]:
    # 1) try to pull out a boxes JSON array
    arr_text = extract_json_array_after_boxes_key(text)
    if arr_text is not None:
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(arr_text)
                boxes = parse_box_list_like(parsed)
                if boxes is not None:
                    return boxes
            except Exception:
                pass

    # 2) fallback: find repeated [x1,y1,x2,y2]
    pattern = re.compile(
        rf"\[\s*({NUM_RE})\s*,\s*({NUM_RE})\s*,\s*({NUM_RE})\s*,\s*({NUM_RE})\s*\]"
    )
    matches = pattern.findall(text)
    return [[float(a), float(b), float(c), float(d)] for a, b, c, d in matches]


def extract_boxes_and_meta(rec: Dict[str, Any]) -> Tuple[List[List[float]], str, str, Dict[str, Any]]:
    coord_system = str(rec.get("coord_system", "")).strip().lower() or None
    box_format = str(rec.get("box_format", "")).strip().lower() or None

    # try structured containers first
    containers: List[Dict[str, Any]] = []
    if isinstance(rec, dict):
        containers.append(rec)
        for key in ["prediction", "output", "result"]:
            if isinstance(rec.get(key), dict):
                containers.append(rec[key])

    candidate_keys = ["boxes", "pred_boxes", "bboxes", "bbox"]
    for c in containers:
        for key in candidate_keys:
            if key in c:
                boxes = parse_box_list_like(c[key])
                if boxes is not None:
                    coord_system = coord_system or str(c.get("coord_system", "")).strip().lower() or None
                    box_format = box_format or str(c.get("box_format", "")).strip().lower() or None
                    return boxes, coord_system or "", box_format or "", {"parse_source": f"key:{key}"}

    # text fields
    for key in ["response", "text", "content", "raw_text", "prediction_text"]:
        if key in rec and rec[key] is not None:
            text = str(rec[key])
            boxes = parse_boxes_from_text(text)
            return boxes, coord_system or "", box_format or "", {"parse_source": f"text:{key}"}

    return [], coord_system or "", box_format or "", {"parse_source": "missing"}


# -----------------------------------------------------------------------------
# Box normalization
# -----------------------------------------------------------------------------


def infer_coord_system(boxes: List[List[float]], width: int, height: int) -> str:
    if not boxes:
        return "pixel"
    vals = [abs(v) for b in boxes for v in b]
    maxv = max(vals) if vals else 0.0
    if maxv <= 1.5:
        return "norm1"
    # If any coordinate exceeds image size by a noticeable margin but still <= 1000, assume norm1000
    if maxv <= 1000.5:
        if maxv > max(width, height) + 1:
            return "norm1000"
        # Ambiguous zone. If image is much smaller than 1000, normalized coordinates are likely.
        if max(width, height) <= 900:
            return "norm1000"
        return "pixel"
    return "pixel"


def convert_box_format(box: List[float], box_format: str) -> Optional[List[float]]:
    if len(box) != 4:
        return None
    x1, y1, x2, y2 = box
    if box_format == "xyxy":
        out = [x1, y1, x2, y2]
    elif box_format == "xywh":
        out = [x1, y1, x1 + x2, y1 + y2]
    elif box_format == "cxcywh":
        cx, cy, w, h = box
        out = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    else:
        return None
    return out


def denormalize_box(box: List[float], coord_system: str, width: int, height: int) -> Optional[List[float]]:
    if coord_system == "pixel":
        x1, y1, x2, y2 = box
    elif coord_system == "norm1":
        x1, y1, x2, y2 = [box[0] * width, box[1] * height, box[2] * width, box[3] * height]
    elif coord_system == "norm1000":
        x1, y1, x2, y2 = [box[0] * width / 1000.0, box[1] * height / 1000.0, box[2] * width / 1000.0, box[3] * height / 1000.0]
    else:
        return None
    return [x1, y1, x2, y2]


def clip_and_validate_box(box: List[float], width: int, height: int) -> Optional[List[float]]:
    x1, y1, x2, y2 = box
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def normalize_pred_boxes(rec: Dict[str, Any], width: int, height: int, default_coord_system: str, default_box_format: str) -> Tuple[List[List[float]], Dict[str, Any]]:
    raw_boxes, rec_coord, rec_fmt, parse_meta = extract_boxes_and_meta(rec)
    coord_system = rec_coord if rec_coord else default_coord_system
    box_format = rec_fmt if rec_fmt else default_box_format
    if coord_system == "auto":
        coord_system = infer_coord_system(raw_boxes, width, height)

    out: List[List[float]] = []
    clipped = 0
    discarded = 0
    for b in raw_boxes:
        conv = convert_box_format(b, box_format)
        if conv is None:
            discarded += 1
            continue
        den = denormalize_box(conv, coord_system, width, height)
        if den is None:
            discarded += 1
            continue
        clipped_box = clip_and_validate_box(den, width, height)
        if clipped_box is None:
            discarded += 1
            continue
        if clipped_box != den:
            clipped += 1
        out.append([float(v) for v in clipped_box])

    meta = {
        **parse_meta,
        "coord_system_used": coord_system,
        "box_format_used": box_format,
        "num_boxes_raw": len(raw_boxes),
        "num_boxes_kept": len(out),
        "num_boxes_clipped": clipped,
        "num_boxes_discarded": discarded,
    }
    return out, meta


# -----------------------------------------------------------------------------
# Matching / metrics
# -----------------------------------------------------------------------------


def iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + ba - inter
    if union <= 0:
        return 0.0
    return inter / union


def max_cardinality_matching(gt_boxes: List[List[float]], pred_boxes: List[List[float]], thr: float) -> Tuple[int, List[Tuple[int, int]]]:
    # bipartite matching on edges with IoU >= thr
    edges: List[List[int]] = [[] for _ in range(len(gt_boxes))]
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pred_boxes):
            if iou(g, p) >= thr:
                edges[i].append(j)

    match_to_gt = [-1] * len(pred_boxes)

    def dfs(u: int, seen: List[bool]) -> bool:
        for v in edges[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_to_gt[v] == -1 or dfs(match_to_gt[v], seen):
                match_to_gt[v] = u
                return True
        return False

    tp = 0
    for u in range(len(gt_boxes)):
        seen = [False] * len(pred_boxes)
        if dfs(u, seen):
            tp += 1

    pairs: List[Tuple[int, int]] = []
    for pred_idx, gt_idx in enumerate(match_to_gt):
        if gt_idx != -1:
            pairs.append((gt_idx, pred_idx))
    pairs.sort()
    return tp, pairs


def per_query_metrics(gt_boxes: List[List[float]], pred_boxes: List[List[float]], thr: float) -> Dict[str, Any]:
    gt_n = len(gt_boxes)
    pred_n = len(pred_boxes)

    # Special-case empty queries to make macro averaging meaningful.
    if gt_n == 0 and pred_n == 0:
        return {
            "tp": 0, "fp": 0, "fn": 0,
            "precision": 1.0, "recall": 1.0, "f1": 1.0,
            "pairs": [],
            "single_acc": None,
            "empty_acc": 1.0,
            "empty_fp": 0.0,
        }
    if gt_n == 0 and pred_n > 0:
        return {
            "tp": 0, "fp": pred_n, "fn": 0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "pairs": [],
            "single_acc": None,
            "empty_acc": 0.0,
            "empty_fp": 1.0,
        }

    tp, pairs = max_cardinality_matching(gt_boxes, pred_boxes, thr)
    fp = pred_n - tp
    fn = gt_n - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    single_acc = None
    if gt_n == 1:
        single_acc = 1.0 if (pred_n == 1 and tp == 1) else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "pairs": pairs,
        "single_acc": single_acc,
        "empty_acc": None,
        "empty_fp": None,
    }


# -----------------------------------------------------------------------------
# Aggregation
# -----------------------------------------------------------------------------


def mean_safe(vals: List[Optional[float]]) -> Optional[float]:
    keep = [float(v) for v in vals if v is not None]
    if not keep:
        return None
    return sum(keep) / len(keep)


def f1_from_pr(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def summarize_subset(rows: List[Dict[str, Any]], thr_key: str) -> Dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "precision_micro": None,
            "recall_micro": None,
            "f1_micro": None,
            "single_acc": None,
            "empty_acc": None,
            "empty_fpr": None,
        }

    pr = [r["metrics"][thr_key]["precision"] for r in rows]
    rc = [r["metrics"][thr_key]["recall"] for r in rows]
    f1s = [r["metrics"][thr_key]["f1"] for r in rows]
    tp = sum(r["metrics"][thr_key]["tp"] for r in rows)
    fp = sum(r["metrics"][thr_key]["fp"] for r in rows)
    fn = sum(r["metrics"][thr_key]["fn"] for r in rows)
    p_micro = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r_micro = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f_micro = f1_from_pr(p_micro, r_micro)

    single_acc = mean_safe([r["metrics"][thr_key]["single_acc"] for r in rows])
    empty_acc = mean_safe([r["metrics"][thr_key]["empty_acc"] for r in rows])
    empty_fp = mean_safe([r["metrics"][thr_key]["empty_fp"] for r in rows])

    return {
        "count": len(rows),
        "precision_macro": sum(pr) / len(pr),
        "recall_macro": sum(rc) / len(rc),
        "f1_macro": sum(f1s) / len(f1s),
        "precision_micro": p_micro,
        "recall_micro": r_micro,
        "f1_micro": f_micro,
        "single_acc": single_acc,
        "empty_acc": empty_acc,
        "empty_fpr": empty_fp,
    }


def grouped_summary(rows: List[Dict[str, Any]], thr_key: str, field: str) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = str(r.get(field, "unknown"))
        buckets[key].append(r)
    return {k: summarize_subset(v, thr_key) for k, v in sorted(buckets.items())}


# -----------------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------------


def main() -> None:
    args = resolve_default_paths(parse_args())
    out_root: Path = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    if not args.overwrite:
        for p in [out_root / "summary.json", out_root / "per_query_results.jsonl"]:
            if p.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {p}. Use --overwrite.")

    queries = load_jsonl(args.queries_jsonl)
    qmap: Dict[str, Dict[str, Any]] = {}
    for q in queries:
        qid = get_qid(q)
        if qid is None:
            raise KeyError("Query record has no query_id/qid/id")
        if qid in qmap:
            raise ValueError(f"Duplicate qid in queries: {qid}")
        qmap[qid] = q

    raw_preds = load_jsonl(args.predictions_jsonl)
    pred_map: Dict[str, Dict[str, Any]] = {}
    duplicate_qids: List[str] = []
    for rec in raw_preds:
        qid = get_qid(rec)
        if qid is None:
            continue
        if qid in pred_map:
            duplicate_qids.append(qid)
            if args.duplicate_policy == "error":
                raise ValueError(f"Duplicate qid in predictions: {qid}")
            if args.duplicate_policy == "first":
                continue
        pred_map[qid] = rec

    missing_predictions: List[str] = []
    parse_warning_counter = Counter()
    per_query_rows: List[Dict[str, Any]] = []

    thr_keys = [f"{thr:.2f}" for thr in args.iou_thresholds]

    for q in queries:
        qid = get_qid(q)
        if qid is None:
            raise KeyError("Query record has no query_id/qid/id")
        width = int(q["width"])
        height = int(q["height"])
        gt_boxes = [[float(v) for v in b] for b in q.get("target_boxes", [])]

        pred_rec = pred_map.get(qid)
        if pred_rec is None:
            missing_predictions.append(qid)
            pred_boxes = []
            parse_meta = {
                "parse_source": "missing_prediction_record",
                "coord_system_used": args.default_coord_system,
                "box_format_used": args.default_box_format,
                "num_boxes_raw": 0,
                "num_boxes_kept": 0,
                "num_boxes_clipped": 0,
                "num_boxes_discarded": 0,
            }
        else:
            pred_boxes, parse_meta = normalize_pred_boxes(
                pred_rec,
                width=width,
                height=height,
                default_coord_system=args.default_coord_system,
                default_box_format=args.default_box_format,
            )
            parse_warning_counter[parse_meta.get("parse_source", "unknown")] += 1
            parse_warning_counter["boxes_clipped"] += int(parse_meta.get("num_boxes_clipped", 0))
            parse_warning_counter["boxes_discarded"] += int(parse_meta.get("num_boxes_discarded", 0))

        row = {
            "qid": qid,
            "split": q.get("benchmark_split", q.get("split", "unknown")),
            "image_id": q.get("image_id"),
            "source": q.get("source"),
            "scene_family": q.get("scene_family"),
            "program_type": q.get("program_type"),
            "query_type": q.get("query_type"),
            "query": q.get("query"),
            "target_count": int(q.get("target_count", len(gt_boxes))),
            "pred_count": len(pred_boxes),
            "is_empty": bool(q.get("is_empty", len(gt_boxes) == 0)),
            "parse_meta": parse_meta,
            "metrics": {},
        }

        for thr, thr_key in zip(args.iou_thresholds, thr_keys):
            row["metrics"][thr_key] = per_query_metrics(gt_boxes, pred_boxes, thr)

        per_query_rows.append(row)

    # aggregate
    summary: Dict[str, Any] = {
        "task": "T1 Generalized Instance Grounding (bbox)",
        "queries_jsonl": str(args.queries_jsonl),
        "predictions_jsonl": str(args.predictions_jsonl),
        "num_queries": len(queries),
        "num_predictions_records": len(pred_map),
        "num_missing_predictions": len(missing_predictions),
        "duplicate_prediction_qids": sorted(set(duplicate_qids)),
        "iou_thresholds": args.iou_thresholds,
        "default_coord_system": args.default_coord_system,
        "default_box_format": args.default_box_format,
        "overall": {},
        "by_source": {},
        "by_scene_family": {},
        "by_program_type": {},
        "subsets": {},
    }

    subsets = {
        "single": [r for r in per_query_rows if r["query_type"] == "single"],
        "multi": [r for r in per_query_rows if r["query_type"] == "multi"],
        "empty": [r for r in per_query_rows if r["query_type"] == "empty"],
    }

    for thr_key in thr_keys:
        summary["overall"][thr_key] = summarize_subset(per_query_rows, thr_key)
        summary["subsets"][thr_key] = {
            name: summarize_subset(rows, thr_key) for name, rows in subsets.items()
        }
        summary["by_source"][thr_key] = grouped_summary(per_query_rows, thr_key, "source")
        summary["by_scene_family"][thr_key] = grouped_summary(per_query_rows, thr_key, "scene_family")
        summary["by_program_type"][thr_key] = grouped_summary(per_query_rows, thr_key, "program_type")

    # Keep the original detailed summaries and expose the paper columns by name.
    if "0.50" in thr_keys:
        subsets_50 = summary["subsets"]["0.50"]
        summary["paper_metrics"] = {
            "All@.5": summary["overall"]["0.50"]["f1_macro"],
            "Fam@.5": mean_safe([g["f1_macro"] for g in summary["by_scene_family"]["0.50"].values()]),
            "All@.75": summary["overall"].get("0.75", {}).get("f1_macro"),
            "S-Acc": subsets_50["single"]["single_acc"],
            "M-F1": subsets_50["multi"]["f1_macro"],
            "E-Acc": subsets_50["empty"]["empty_acc"],
        }
        print(json.dumps(summary["paper_metrics"], indent=2))
    parse_warnings = {
        "parse_source_counts": {k: int(v) for k, v in sorted((k, v) for k, v in parse_warning_counter.items() if not k.startswith("boxes_"))},
        "boxes_clipped_total": int(parse_warning_counter.get("boxes_clipped", 0)),
        "boxes_discarded_total": int(parse_warning_counter.get("boxes_discarded", 0)),
    }

    write_json(out_root / "summary.json", summary)
    write_jsonl(out_root / "per_query_results.jsonl", per_query_rows)
    write_lines(out_root / "missing_predictions.txt", missing_predictions)
    write_json(out_root / "parse_warnings.json", parse_warnings)

    print("[DONE] T1 evaluation finished.")
    print(f"  summary:            {out_root / 'summary.json'}")
    print(f"  per-query results:  {out_root / 'per_query_results.jsonl'}")
    print(f"  missing predictions:{out_root / 'missing_predictions.txt'}")
    print(f"  parse warnings:     {out_root / 'parse_warnings.json'}")


if __name__ == "__main__":
    main()
