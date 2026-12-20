"""Small offline checks for both evaluation entry points."""

import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from t1.mllm import evaluate_grounding_predictions as boxes
from t1.mllm.utils.process_func import _internvl35_response_to_eval_json
from t2 import evaluate_masks as masks

ROOT = Path(__file__).resolve().parents[1]


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class EvaluationTest(unittest.TestCase):
    def test_one_to_one(self):
        a, b = [1, 1, 6, 6], [8, 8, 14, 14]
        self.assertEqual(boxes.per_query_metrics([a, b], [a, a], 0.5)["f1"], 0.5)
        self.assertEqual(boxes.per_query_metrics([a], [a, a], 0.5)["single_acc"], 0.0)
        self.assertEqual(boxes.per_query_metrics([], [], 0.5)["f1"], 1.0)
        self.assertEqual(boxes.per_query_metrics([], [a], 0.5)["empty_acc"], 0.0)

    def test_internvl_units(self):
        item = {"width": 1600, "height": 1200}
        for values in [[0.25, 0.5, 0.75, 1.0], [250, 500, 750, 1000]]:
            raw = json.dumps({"boxes": [values]})
            result = _internvl35_response_to_eval_json(raw, item, "InternVL3.5-8B")
            self.assertEqual(boxes.normalize_pred_boxes(result, 1600, 1200, "auto", "xyxy")[0],
                             [[400, 600, 1200, 1200]])
        raw = '{"boxes":[[250,500,750,1000]]}'
        result = _internvl35_response_to_eval_json(raw, item, "InternVL3.5-38B")
        self.assertEqual(result["coord_system"], "auto")
        self.assertEqual(boxes.normalize_pred_boxes(result, 1600, 1200, "auto", "xyxy")[0],
                         [[250, 500, 750, 1000]])

    def test_model_ids(self):
        with patch.dict("os.environ", {"AGROVG_OPENAI_MODEL_GPT5": "legacy"}, clear=True):
            ids = runpy.run_path(str(ROOT / "t1/mllm/models/mapping.py"))["model_path"]
        self.assertEqual(ids["GPT-5.4"], "gpt-5.4")
        self.assertEqual(ids["GPT-5"], "legacy")

    def test_box_cli(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            truth = [[1, 1, 4, 4], [5, 5, 7, 7]]
            queries = [dict(query_id=kind, query_type=kind, width=8, height=8,
                            scene_family="fruit", benchmark_split="test", target_boxes=truth[:n])
                       for kind, n in [("single", 1), ("multi", 2), ("empty", 0)]]
            save_rows(base / "queries/queries_test.jsonl", queries)
            save_rows(base / "predictions.jsonl", [
                dict(query_id=q["query_id"], coord_system="pixel", box_format="xyxy",
                     boxes=q["target_boxes"]) for q in queries])
            subprocess.run([sys.executable, "-B", boxes.__file__, "--benchmark-root", base,
                            "--split", "test", "--predictions-jsonl", base / "predictions.jsonl",
                            "--out-root", base / "eval", "--duplicate-policy", "error"],
                           check=True, stdout=subprocess.DEVNULL)
            result = json.loads((base / "eval/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(list(result["paper_metrics"].values()), [1.0] * 6)

    def test_mask_cli(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            Image.fromarray(np.array([[1, 2], [3, 0]], dtype=np.uint16)).save(base / "map.png")
            Image.fromarray(np.array([[255, 255], [0, 0]], dtype=np.uint8)).save(base / "pair.png")
            Image.new("L", (2, 2), 0).save(base / "zero.png")
            save_rows(base / "queries.jsonl", [
                dict(query_id=kind, query_type=kind, target_instance_local_ids=ids,
                     mask_relpath="map.png", meta={"target_family": "fruit"})
                for kind, ids in [("single", [1]), ("multi", [1, 2]), ("empty", [])]])
            save_rows(base / "predictions.jsonl", [
                {"query_id": "multi", "mask_path": "pair.png"},
                {"query_id": "empty", "mask_path": "zero.png"}])
            subprocess.run([sys.executable, "-B", masks.__file__, "--benchmark-root", base,
                            "--queries-jsonl", base / "queries.jsonl",
                            "--predictions-jsonl", base / "predictions.jsonl",
                            "--prediction-root", base, "--out-dir", base / "eval"],
                           check=True, stdout=subprocess.DEVNULL)
            result = json.loads((base / "eval/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(result["paper_metrics"]["All-mIoU"], 0.5)
            self.assertEqual(result["paper_metrics"]["E-Acc"], 1)
            self.assertAlmostEqual(result["overall"]["mIoU"], 2 / 3)
            self.assertEqual(result["num_missing_predictions"], 1)


if __name__ == "__main__":
    unittest.main()
