"""Check both AgroVG test tables from the optional reference archive on CPU."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from t2 import evaluate_masks as masks

ROOT = Path(__file__).resolve().parent


def index(path):
    rows = {}
    for row in masks.load_jsonl(path):
        qid = row["query_id"]
        if not qid or qid in rows:
            raise ValueError(f"{path}: missing or duplicate query_id {qid!r}")
        rows[qid] = row
    return rows


def score_boxes(queries, predictions, out):
    subprocess.run([
        sys.executable, "-B", str(ROOT / "t1/mllm/evaluate_grounding_predictions.py"),
        "--queries-jsonl", str(queries), "--predictions-jsonl", str(predictions),
        "--out-root", str(out), "--duplicate-policy", "error",
    ], check=True, stdout=subprocess.DEVNULL)
    result = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if result["num_missing_predictions"] or result["duplicate_prediction_qids"]:
        raise ValueError(f"Incomplete predictions in {predictions}")
    return result["paper_metrics"]


def score_areas(queries, counts, areas):
    positives, absent = [], []
    for qid, q in queries.items():
        row = counts[qid]
        gt, pred, inter = (row[k] for k in ("gt_area", "pred_area", "intersection"))
        if any(type(n) is not int or n < 0 for n in (gt, pred, inter)):
            raise ValueError(f"{qid}: expected nonnegative integer pixel counts")
        score = masks.score_counts(gt, pred, inter)
        if score["union"] > q["width"] * q["height"]:
            raise ValueError(f"{qid}: union exceeds image size")
        if gt != areas.setdefault(qid, gt) or bool(gt) != bool(q["target_instance_local_ids"]):
            raise ValueError(f"{qid}: inconsistent ground-truth area")
        if gt:
            score["target_family"] = q["meta"]["target_family"]
            positives.append(score)
        else:
            absent.append(score)
    if (len(positives), len(absent)) != (603, 106):
        raise ValueError("Expected 603 positive and 106 target-absent T2 queries")
    return masks.paper_metrics(masks.summarize(positives), masks.summarize(absent),
                               masks.grouped_summary(positives, "target_family"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/AgroVG"))
    parser.add_argument("--reference", type=Path, default=Path("reference"))
    parser.add_argument("--check-maps", action="store_true",
                        help="Compare ground-truth areas with the 709 T2 instance maps.")
    args = parser.parse_args()
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for task, size in [("t1", 1288), ("t2", 709)]:
            root = args.dataset / task
            qfile = root / "queries/queries_test.jsonl"
            queries = index(qfile)
            if len(queries) != size:
                raise ValueError(f"{qfile}: expected {size} queries")
            with (ROOT / "tables" / f"{task}.csv").open(encoding="utf-8", newline="") as file:
                table = list(csv.DictReader(file))
            if len(table) != 13 or len({row["id"] for row in table}) != 13:
                raise ValueError(f"{task}: expected 13 distinct model configurations")
            areas = {}
            if task == "t2" and args.check_maps:
                areas = {qid: int(masks.load_gt_mask(root, q).sum()) for qid, q in queries.items()}
            for row in table:
                path = args.reference / task / (row["id"] + ".jsonl")
                records = index(path)
                if records.keys() != queries.keys():
                    raise ValueError(f"{path}: prediction IDs differ from the test split")
                if task == "t1":
                    actual = score_boxes(qfile, path, Path(tmp) / row["id"])
                else:
                    actual = score_areas(queries, records, areas)
                if len(actual) != 6 or set(actual) != set(row) - {"id", "model"}:
                    raise ValueError(f"Unexpected metric columns in {task}")
                for col, value in actual.items():
                    if f"{value:.4f}" != row[col]:
                        raise ValueError(f"{path}: {col} obtained {value}, expected {row[col]}")
                    total += 1
                print(f"{task.upper()} {row['model']}: 6/6", flush=True)
    if args.check_maps:
        print("Verified 709 T2 ground-truth areas against instance maps.")
    print(f"Verified {total} table entries at four decimal places.")


if __name__ == "__main__":
    main()
