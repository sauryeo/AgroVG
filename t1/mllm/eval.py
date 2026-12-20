#!/usr/bin/env python3
"""
Run AgroVG model inference over query JSONL files.

This script replaces the original AgroMind QA-style evaluator with an AgroVG
prediction generator:
  - reads query-level grounding tasks from queries/queries_*.jsonl
  - loads images from ../images via each record's rgb_relpath
  - calls the selected VLM/MLLM
  - writes prediction JSONL files that can be scored by
    evaluate_grounding_predictions.py

Output prediction format
------------------------
One JSON object per qid, for example:
  {"qid": "...", "response": "{\"boxes\": [[0.1,0.2,0.3,0.4]]}",
   "coord_system": "norm1", "box_format": "xyxy"}

The scorer is permissive and can parse raw JSON strings from `response`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

from tqdm import tqdm

from config import cfg
from utils.process_func import get_answer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_ROOT = Path(os.environ.get("AGROVG_T1_ROOT", "data/t1"))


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


def load_existing_predictions(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return load_jsonl(path)


def get_qid(item: Dict[str, Any]) -> str:
    for key in ("query_id", "qid", "id"):
        value = item.get(key)
        if value is not None:
            return str(value)
    raise KeyError("Query record has no query_id/qid/id")


def build_subset_tag(args: argparse.Namespace) -> str:
    if not args.max_queries or args.max_queries <= 0:
        return ""
    if args.sample_mode == "random":
        return f".random{args.max_queries}_seed{args.sample_seed}"
    return f".first{args.max_queries}"


def make_output_path(output_dir: Path, query_path: Path, subset_tag: str) -> Path:
    stem = query_path.stem
    if stem.startswith("queries_"):
        suffix = stem[len("queries_") :]
        return output_dir / f"predictions_{suffix}{subset_tag}.jsonl"
    return output_dir / f"{stem}{subset_tag}.predictions.jsonl"


def make_subset_query_path(output_dir: Path, query_path: Path, subset_tag: str) -> Path | None:
    if not subset_tag:
        return None
    return output_dir / f"{query_path.stem}{subset_tag}.jsonl"


def resolve_image_path(image_root: Path, item: Dict[str, Any]) -> Path:
    rel = item.get("rgb_relpath") or item.get("image_path")
    if not rel:
        raise KeyError(f"Query record {item.get('query_id') or item.get('qid') or '<unknown>'} has no rgb_relpath/image_path")
    rel_path = Path(str(rel))
    if rel_path.is_absolute():
        return rel_path
    return image_root / rel_path


def build_prediction_record(item: Dict[str, Any], response: Any) -> Dict[str, Any]:
    qid = get_qid(item)
    rec: Dict[str, Any] = {
        "qid": qid,
        "query_id": qid,
        "image_id": item.get("image_id"),
        "query": item.get("query"),
        "query_type": item.get("query_type"),
        "program_type": item.get("program_type"),
        "source": item.get("source"),
        "scene_family": item.get("scene_family"),
        "coord_system": "norm1",
        "box_format": "xyxy",
    }
    if response is not None:
        if isinstance(response, dict):
            rec.update(response)
        else:
            rec["response"] = response
    return rec


def select_queries(all_queries: List[Dict[str, Any]], args: argparse.Namespace, query_path: Path) -> List[Dict[str, Any]]:
    if not args.max_queries or args.max_queries <= 0 or args.max_queries >= len(all_queries):
        return all_queries
    if args.sample_mode == "random":
        seed = args.sample_seed + sum(ord(ch) for ch in query_path.name)
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(len(all_queries)), args.max_queries))
        return [all_queries[i] for i in idxs]
    return all_queries[: args.max_queries]


def run_query_file(args: argparse.Namespace, model: Any, query_path: Path, output_path: Path) -> Dict[str, int]:
    all_queries = load_jsonl(query_path)
    queries = select_queries(all_queries, args, query_path)
    subset_query_path = make_subset_query_path(output_path.parent, query_path, build_subset_tag(args))
    if subset_query_path is not None:
        write_jsonl(subset_query_path, queries)

    existing_rows = [] if args.overwrite else load_existing_predictions(output_path)
    done_qids: Set[str] = {
        get_qid(row)
        for row in existing_rows
        if isinstance(row, dict) and (row.get("query_id") is not None or row.get("qid") is not None or row.get("id") is not None)
    }
    out_rows = list(existing_rows)

    processed_now = 0
    skipped_existing = 0
    pbar = tqdm(queries, desc=f"AgroVG {query_path.name}")
    for item in pbar:
        item = dict(item)
        qid = get_qid(item)
        item["qid"] = qid
        item["query_id"] = qid
        if qid in done_qids:
            skipped_existing += 1
            continue

        image_path = resolve_image_path(args.image_root, item)
        item["resolved_image_path"] = str(image_path)

        response = get_answer(args, item, model)
        out_rows.append(build_prediction_record(item, response))
        done_qids.add(qid)
        processed_now += 1

        if processed_now % args.save_every == 0:
            write_jsonl(output_path, out_rows)

    write_jsonl(output_path, out_rows)
    return {
        "num_queries_total_in_file": len(all_queries),
        "num_queries_selected": len(queries),
        "num_predictions_total": len(out_rows),
        "num_processed_now": processed_now,
        "num_skipped_existing": skipped_existing,
        "subset_queries_path": str(subset_query_path) if subset_query_path is not None else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgroVG grounding inference and write predictions JSONL.")
    parser.add_argument("--model", type=str, default="GPT-5.4", help="Model wrapper name from models/__init__.py")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=(
            "Optional local checkpoint directory (or a weight file inside it) passed to "
            "the selected model wrapper instead of the default HF repo id from models/mapping.py."
        ),
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=DEFAULT_BENCHMARK_ROOT,
        help="Benchmark root containing images/, query/, predictions/, and eval/",
    )
    parser.add_argument(
        "--query-dir",
        "--dataset_dir",
        dest="query_dir",
        type=Path,
        default=None,
        help="Directory containing queries_dev.jsonl / queries_test.jsonl",
    )
    parser.add_argument(
        "--query-path",
        "--dataset_path",
        dest="query_path",
        type=Path,
        default=None,
        help="Single query JSONL file to process",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Root directory joined with each record's rgb_relpath; use benchmark root when rgb_relpath starts with images/",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=Path,
        default=None,
        help="Where to write predictions/<model>/predictions_*.jsonl",
    )
    parser.add_argument(
        "--run-all",
        "--test_dir",
        dest="run_all",
        action="store_true",
        help="Process all queries_*.jsonl files in query-dir",
    )
    parser.add_argument("--prompt", type=str, default=None, help="Optional system prompt prefix")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument(
        "--gpu-id",
        "--gpu_id",
        dest="gpu_id",
        type=str,
        default="0",
        help="CUDA device ids, e.g. '0' or '0,1,2,3'",
    )
    parser.add_argument("--save-every", "--save_every", dest="save_every", type=int, default=1)
    parser.add_argument(
        "--max-new-tokens",
        "--max_new_tokens",
        dest="max_new_tokens",
        type=int,
        default=256,
        help="Maximum new tokens generated by supported local models",
    )
    parser.add_argument("--max-queries", type=int, default=0, help="Only run at most N queries per input file")
    parser.add_argument(
        "--sample-mode",
        choices=["first", "random"],
        default="first",
        help="When --max-queries is set, use the first N or a deterministic random sample",
    )
    parser.add_argument("--sample-seed", type=int, default=42, help="Seed used when --sample-mode=random")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing prediction files")
    args = parser.parse_args()
    args.benchmark_root = Path(args.benchmark_root)
    if args.query_dir is None:
        args.query_dir = args.benchmark_root / "queries"
    if args.query_path is None:
        args.query_path = args.query_dir / "queries_dev.jsonl"
    if args.image_root is None:
        args.image_root = args.benchmark_root
    if args.output_dir is None:
        args.output_dir = args.benchmark_root / "predictions"
    return args


def main() -> None:
    args = parse_args()
    visible_devices = ",".join(part.strip() for part in str(args.gpu_id).split(",") if part.strip())
    if not visible_devices:
        raise ValueError("`--gpu-id` must specify at least one CUDA device id.")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices

    query_dir = args.query_dir
    image_root = args.image_root
    output_dir = args.output_dir / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model in cfg.SINGLE.MODEL:
        args.single_image = True
    else:
        args.single_image = False

    from models import get_model

    model = get_model(args)

    if args.run_all:
        query_paths = sorted(query_dir.glob("queries_*.jsonl"))
        if not query_paths:
            raise FileNotFoundError(f"No queries_*.jsonl found under {query_dir}")
    else:
        query_paths = [args.query_path]

    log_rows: List[Dict[str, Any]] = []
    subset_tag = build_subset_tag(args)
    for query_path in query_paths:
        output_path = make_output_path(output_dir, query_path, subset_tag)
        if output_path.exists() and not args.overwrite:
            # resume mode: keep existing rows and append only missing qids
            pass
        stats = run_query_file(args, model, query_path, output_path)
        log_rows.append(
            {
                "query_path": str(query_path),
                "output_path": str(output_path),
                **stats,
            }
        )
        print(f"[DONE] {query_path.name} -> {output_path}")
        print(f"  processed now:   {stats['num_processed_now']}")
        print(f"  skipped existing:{stats['num_skipped_existing']}")
        print(f"  selected queries:{stats['num_queries_selected']} / {stats['num_queries_total_in_file']}")
        print(f"  total predictions:{stats['num_predictions_total']}")
        if stats["subset_queries_path"]:
            print(f"  subset queries:  {stats['subset_queries_path']}")

    log_path = output_dir / "run_log.json"
    log_path.write_text(json.dumps(log_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] AgroVG inference finished. Log: {log_path}")


if __name__ == "__main__":
    main()
