"""Evaluator launcher for AgroVG T2 mask predictions."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_t2_mask_eval(
    eval_script: Path,
    queries_jsonl: Path,
    benchmark_root: Path,
    predictions_jsonl: Path,
    prediction_root: Path,
    out_dir: Path,
) -> None:
    cmd = [
        sys.executable,
        str(eval_script),
        "--queries-jsonl",
        str(queries_jsonl),
        "--benchmark-root",
        str(benchmark_root),
        "--predictions-jsonl",
        str(predictions_jsonl),
        "--prediction-root",
        str(prediction_root),
        "--out-dir",
        str(out_dir),
        "--overwrite",
    ]
    subprocess.run(cmd, check=True)
