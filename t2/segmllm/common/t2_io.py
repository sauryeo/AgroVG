"""T2 dataset and prediction-file helpers for SegMLLM runners."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def get_qid(item: Dict[str, Any]) -> str:
    for key in ("query_id", "qid", "id"):
        value = item.get(key)
        if value is not None:
            return str(value)
    raise KeyError("Query record has no query_id/qid/id")


def build_subset_tag(max_queries: int, sample_mode: str, sample_seed: int) -> str:
    if max_queries <= 0:
        return ""
    if sample_mode == "random":
        return f".random{max_queries}_seed{sample_seed}"
    return f".first{max_queries}"


def select_queries(
    queries: List[Dict[str, Any]],
    query_path: Path,
    max_queries: int,
    sample_mode: str,
    sample_seed: int,
) -> List[Dict[str, Any]]:
    if max_queries <= 0 or max_queries >= len(queries):
        return queries
    if sample_mode == "random":
        seed = sample_seed + sum(ord(ch) for ch in query_path.name)
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(len(queries)), max_queries))
        return [queries[i] for i in idxs]
    return queries[:max_queries]


def default_out_dir(queries_jsonl: Path, model_name: str) -> Path:
    return queries_jsonl.resolve().parents[1] / "predictions" / model_name / queries_jsonl.stem


def make_predictions_path(out_dir: Path, queries_jsonl: Path, subset_tag: str) -> Path:
    stem = queries_jsonl.stem
    if subset_tag:
        stem = f"{stem}{subset_tag}"
    return out_dir / f"{stem}.predictions.jsonl"


def make_subset_queries_path(out_dir: Path, queries_jsonl: Path, subset_tag: str) -> Optional[Path]:
    if not subset_tag:
        return None
    return out_dir / f"{queries_jsonl.stem}{subset_tag}.jsonl"


def resolve_image_path(root: Path, item: Dict[str, Any]) -> Path:
    rel = item.get("rgb_relpath") or item.get("image_path")
    if not rel:
        raise KeyError(f"Query record {get_qid(item)} has no rgb_relpath/image_path")
    rel_path = Path(str(rel))
    if rel_path.is_absolute():
        return rel_path
    return root / rel_path


def progress_iter(items: List[Dict[str, Any]], desc: str, disabled: bool):
    if disabled:
        return enumerate(items, start=1)
    try:
        from tqdm import tqdm

        return enumerate(tqdm(items, desc=desc, unit="query"), start=1)
    except Exception:
        return enumerate(items, start=1)
