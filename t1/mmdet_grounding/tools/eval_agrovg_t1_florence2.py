#!/usr/bin/env python3
"""Run AgroVG T1 query-aligned evaluation with Florence-2.

This script mirrors the existing GroundingDINO / OWLv2 evaluation flow, but
uses a local Florence-2 checkpoint from Hugging Face. It:

1. loads AgroVG query JSONL files,
2. resolves each image from ``rgb_relpath`` / ``image_path``,
3. runs Florence-2 open-vocabulary detection for each query,
4. writes ``predictions.jsonl`` in the AgroVG evaluator format, and
5. optionally invokes ``t1/mllm/evaluate_grounding_predictions.py``.

The checkpoint path can point either to the checkpoint directory or directly to
``model.safetensors``. In the latter case, the parent directory is used for
``from_pretrained()``.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_SCRIPT = ROOT / "mllm" / "evaluate_grounding_predictions.py"
TASK_PROMPT = "<OPEN_VOCABULARY_DETECTION>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgroVG T1 evaluation with a local Florence-2 checkpoint."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Local Florence-2 checkpoint directory, or the model.safetensors file inside it.",
    )
    parser.add_argument(
        "--queries-jsonl",
        type=Path,
        required=True,
        help="AgroVG queries_*.jsonl file.",
    )
    parser.add_argument(
        "--benchmark-root",
        "--image-root",
        dest="benchmark_root",
        type=Path,
        required=True,
        help="Root joined with rgb_relpath/image_path. It should resolve the query images.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for predictions, optional sampled query files, and eval outputs.",
    )
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=None,
        help="Explicit output JSONL path. Overrides the default path under --out-dir.",
    )
    parser.add_argument(
        "--eval-script",
        type=Path,
        default=DEFAULT_EVAL_SCRIPT,
        help="Path to t1/mllm/evaluate_grounding_predictions.py.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Inference device, for example "auto", "cuda", "cuda:0", or "cpu".',
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
        help="Model dtype. Auto uses float16 on CUDA and float32 on CPU.",
    )
    parser.add_argument(
        "--load-mode",
        choices=["auto", "native", "remote_code"],
        default="auto",
        help=(
            "Model loading mode. Native uses transformers Florence2 classes; "
            "remote_code uses the checkpoint's custom code; auto tries native first."
        ),
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default=None,
        help="Optional attention backend passed to from_pretrained().",
    )
    parser.add_argument(
        "--nms-thr",
        type=float,
        default=0.5,
        help="Class-agnostic IoU threshold used for per-query NMS.",
    )
    parser.add_argument(
        "--max-per-query",
        type=int,
        default=30,
        help="Maximum number of boxes kept for each query after NMS.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum generated tokens for Florence-2 decoding.",
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=3,
        help="Beam count for Florence-2 generation.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="Only run at most N queries. Useful for smoke tests.",
    )
    parser.add_argument(
        "--sample-mode",
        choices=["first", "random"],
        default="first",
        help="Subset selection strategy when --max-queries is enabled.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Seed used when --sample-mode=random.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="Write partial predictions every N newly processed queries.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Log progress every N processed queries.",
    )
    parser.add_argument(
        "--sleep-on-error",
        type=float,
        default=0.0,
        help="Optional sleep seconds after a per-query inference failure before continuing.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face to fetch missing files. Default is local-files-only.",
    )
    parser.add_argument(
        "--skip-official-eval",
        action="store_true",
        help="Only dump predictions, do not invoke AgroVG official evaluation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the prediction file instead of resuming from it.",
    )
    return parser.parse_args()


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


def build_subset_tag(args: argparse.Namespace) -> str:
    if args.max_queries <= 0:
        return ""
    if args.sample_mode == "random":
        return f".random{args.max_queries}_seed{args.sample_seed}"
    return f".first{args.max_queries}"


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


def resolve_model_dir(path: Path) -> Path:
    path = path.resolve()
    if path.is_file():
        if path.name != "model.safetensors":
            raise ValueError(
                f"--model-path points to a file, but it is not model.safetensors: {path}"
            )
        return path.parent
    return path


def get_qid(item: Dict[str, Any]) -> str:
    for key in ("query_id", "qid", "id"):
        value = item.get(key)
        if value is not None:
            return str(value)
    raise KeyError("Query record has no query_id/qid/id")


def validate_model_dir(model_dir: Path) -> None:
    required = [
        model_dir / "model.safetensors",
        model_dir / "config.json",
        model_dir / "preprocessor_config.json",
        model_dir / "tokenizer_config.json",
    ]
    missing = [str(path) for path in required if not path.exists()]

    has_tokenizer_json = (model_dir / "tokenizer.json").exists()
    has_vocab_pair = (model_dir / "vocab.json").exists() and (model_dir / "merges.txt").exists()
    if not has_tokenizer_json and not has_vocab_pair:
        missing.append(
            "one of {tokenizer.json} or {vocab.json + merges.txt}"
        )

    if missing:
        raise FileNotFoundError(
            "Florence-2 local directory is incomplete. Missing files: "
            f"{missing}. Download the full Hugging Face repo, not only model.safetensors."
        )


def default_out_dir(queries_jsonl: Path) -> Path:
    return queries_jsonl.resolve().parents[1] / "predictions" / "florence2" / queries_jsonl.stem


def make_predictions_path(out_dir: Path, queries_jsonl: Path, subset_tag: str) -> Path:
    stem = queries_jsonl.stem
    if subset_tag:
        stem = f"{stem}{subset_tag}"
    return out_dir / f"{stem}.predictions.jsonl"


def make_subset_queries_path(out_dir: Path, queries_jsonl: Path, subset_tag: str) -> Path | None:
    if not subset_tag:
        return None
    return out_dir / f"{queries_jsonl.stem}{subset_tag}.jsonl"


def resolve_image_path(root: Path, item: Dict[str, Any]) -> Path:
    rel = item.get("rgb_relpath") or item.get("image_path")
    if not rel:
        raise KeyError(f"Query record {item.get('qid', '<unknown>')} has no rgb_relpath/image_path")

    rel_path = Path(str(rel))
    if rel_path.is_absolute():
        return rel_path

    candidates: List[Path] = []
    candidates.append(root / rel_path)
    if root.name != "images":
        candidates.append(root / "images" / rel_path)
    else:
        if rel_path.parts and rel_path.parts[0] == "images":
            candidates.append(root.parent / rel_path)
            candidates.append(root / Path(*rel_path.parts[1:]))

    seen = set()
    deduped: List[Path] = []
    for cand in candidates:
        cand = cand.resolve()
        if cand not in seen:
            deduped.append(cand)
            seen.add(cand)

    for cand in deduped:
        if cand.exists():
            return cand
    return deduped[0]


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def nms_boxes(boxes: List[List[float]], scores: List[float], iou_thr: float) -> List[int]:
    order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    keep: List[int] = []
    while order:
        cur = order.pop(0)
        keep.append(cur)
        remaining: List[int] = []
        for idx in order:
            if compute_iou(boxes[cur], boxes[idx]) <= iou_thr:
                remaining.append(idx)
        order = remaining
    return keep


def clip_box(box: Sequence[float], width: int, height: int) -> List[float] | None:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def polygon_to_bbox(polygon: Any) -> List[float] | None:
    points: List[tuple[float, float]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            if len(node) == 2 and is_number(node[0]) and is_number(node[1]):
                points.append((float(node[0]), float(node[1])))
                return
            if len(node) >= 4 and len(node) % 2 == 0 and all(is_number(v) for v in node):
                vals = [float(v) for v in node]
                for idx in range(0, len(vals), 2):
                    points.append((vals[idx], vals[idx + 1]))
                return
            for child in node:
                _walk(child)

    _walk(polygon)
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def resolve_device_and_dtype(args: argparse.Namespace):
    import torch

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if args.dtype == "auto":
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
    elif args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    if not device.startswith("cuda") and dtype != torch.float32:
        dtype = torch.float32

    return torch.device(device), dtype


def load_florence2(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    model_dir = resolve_model_dir(args.model_path)
    validate_model_dir(model_dir)
    device, dtype = resolve_device_and_dtype(args)

    common_kwargs: Dict[str, Any] = {
        "local_files_only": not args.allow_download,
    }
    model_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        **common_kwargs,
    }
    if args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = args.attn_implementation

    native_error: Exception | None = None
    remote_error: Exception | None = None

    if args.load_mode in ("auto", "native"):
        try:
            from transformers import Florence2ForConditionalGeneration, Florence2Processor

            processor = Florence2Processor.from_pretrained(str(model_dir), **common_kwargs)
            model = Florence2ForConditionalGeneration.from_pretrained(
                str(model_dir),
                **model_kwargs,
            )
            model.to(device=device, dtype=dtype)
            model.eval()
            return {
                "torch": torch,
                "processor": processor,
                "model": model,
                "device": device,
                "dtype": dtype,
                "model_dir": model_dir,
                "load_mode_used": "native",
            }
        except Exception as exc:
            native_error = exc
            if args.load_mode == "native":
                raise

    if args.load_mode in ("auto", "remote_code"):
        try:
            remote_model_kwargs = dict(model_kwargs)
            # Some Florence-2 remote-code checkpoints initialize on CPU first and
            # fail on Half/BFloat16 CPU ops during from_pretrained(). Load in
            # float32, then cast after moving onto the target device.
            if dtype != torch.float32:
                remote_model_kwargs["torch_dtype"] = torch.float32
            processor = AutoProcessor.from_pretrained(
                str(model_dir),
                trust_remote_code=True,
                **common_kwargs,
            )
            model = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                trust_remote_code=True,
                **remote_model_kwargs,
            )
            model.to(device=device, dtype=dtype)
            model.eval()
            return {
                "torch": torch,
                "processor": processor,
                "model": model,
                "device": device,
                "dtype": dtype,
                "model_dir": model_dir,
                "load_mode_used": "remote_code",
            }
        except Exception as exc:
            remote_error = exc

    raise RuntimeError(
        "Failed to load Florence-2.\n"
        f"Native loader error: {repr(native_error)}\n"
        f"Remote-code loader error: {repr(remote_error)}\n"
        "If you are loading a local microsoft/Florence-2-large clone, make sure the directory contains "
        "the full repo files, not only model.safetensors. When native loading is unavailable, the local "
        "directory also needs configuration_florence2.py, modeling_florence2.py, and processing_florence2.py."
    )


def move_batch_to_device(batch: Dict[str, Any], torch_module: Any, device: Any, dtype: Any) -> Dict[str, Any]:
    out = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            if hasattr(value, "dtype") and torch_module.is_floating_point(value):
                out[key] = value.to(device=device, dtype=dtype)
            else:
                out[key] = value.to(device=device)
        else:
            out[key] = value
    return out


def extract_answer_boxes(answer: Dict[str, Any], width: int, height: int) -> List[List[float]]:
    out: List[List[float]] = []

    for box in answer.get("bboxes", []) or []:
        clipped = clip_box(box, width, height)
        if clipped is not None:
            out.append(clipped)

    for polygon in answer.get("polygons", []) or []:
        bbox = polygon_to_bbox(polygon)
        if bbox is None:
            continue
        clipped = clip_box(bbox, width, height)
        if clipped is not None:
            out.append(clipped)

    return out


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    nms_thr: float,
    max_per_query: int,
    max_new_tokens: int,
    num_beams: int,
) -> List[List[float]]:
    from PIL import Image

    torch = bundle["torch"]
    processor = bundle["processor"]
    model = bundle["model"]
    device = bundle["device"]
    dtype = bundle["dtype"]
    load_mode_used = bundle["load_mode_used"]

    image = Image.open(image_path).convert("RGB")
    prompt = f"{TASK_PROMPT}{query}"
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = move_batch_to_device(inputs, torch, device, dtype)

    generate_inputs = dict(inputs)
    if load_mode_used == "remote_code":
        # The Florence-2 remote-code checkpoint merges image/text embeddings
        # internally during generate(), but keeps the original text-only
        # attention_mask if the caller passes it through. That mask length is
        # much shorter than the merged encoder sequence and triggers a shape
        # mismatch. Dropping it here lets the checkpoint build a consistent
        # encoder input for single-image inference.
        generate_inputs.pop("attention_mask", None)

    with torch.inference_mode():
        generated_ids = model.generate(
            **generate_inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
        )

    if hasattr(generated_ids, "cpu"):
        generated_ids = generated_ids.cpu()
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed_answer = processor.post_process_generation(
        generated_text,
        task=TASK_PROMPT,
        image_size=image.size,
    )
    if isinstance(parsed_answer, dict):
        task_answer = parsed_answer.get(TASK_PROMPT, parsed_answer)
    else:
        task_answer = {}
    boxes = extract_answer_boxes(task_answer, image.width, image.height)

    if boxes and nms_thr >= 0.0:
        order_scores = [1.0 - (idx * 1e-6) for idx in range(len(boxes))]
        keep = nms_boxes(boxes, order_scores, nms_thr)
        boxes = [boxes[idx] for idx in keep]

    if max_per_query > 0:
        boxes = boxes[:max_per_query]

    return boxes


def build_prediction_record(item: Dict[str, Any], boxes: List[List[float]]) -> Dict[str, Any]:
    qid = get_qid(item)
    return {
        "qid": qid,
        "query_id": qid,
        "image_id": item.get("image_id"),
        "query": item.get("query"),
        "query_type": item.get("query_type"),
        "program_type": item.get("program_type"),
        "source": item.get("source"),
        "scene_family": item.get("scene_family"),
        "boxes": boxes,
        "coord_system": "pixel",
        "box_format": "xyxy",
    }


def run_official_eval(eval_script: Path, queries_jsonl: Path, predictions_jsonl: Path, out_dir: Path) -> None:
    cmd = [
        sys.executable,
        str(eval_script),
        "--queries-jsonl",
        str(queries_jsonl),
        "--predictions-jsonl",
        str(predictions_jsonl),
        "--out-root",
        str(out_dir),
        "--overwrite",
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()

    queries_jsonl = args.queries_jsonl.resolve()
    benchmark_root = args.benchmark_root.resolve()
    eval_script = args.eval_script.resolve()
    subset_tag = build_subset_tag(args)

    out_dir = (args.out_dir or default_out_dir(queries_jsonl)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_jsonl = (
        args.predictions_jsonl.resolve()
        if args.predictions_jsonl is not None
        else make_predictions_path(out_dir, queries_jsonl, subset_tag)
    )
    subset_queries_jsonl = make_subset_queries_path(out_dir, queries_jsonl, subset_tag)
    official_eval_dir = out_dir / "official_eval"
    run_summary_json = out_dir / "run_summary.json"

    all_queries = load_jsonl(queries_jsonl)
    selected_queries = select_queries(
        queries=all_queries,
        query_path=queries_jsonl,
        max_queries=args.max_queries,
        sample_mode=args.sample_mode,
        sample_seed=args.sample_seed,
    )
    eval_queries_jsonl = queries_jsonl
    if subset_queries_jsonl is not None:
        write_jsonl(subset_queries_jsonl, selected_queries)
        eval_queries_jsonl = subset_queries_jsonl

    if predictions_jsonl.exists() and not args.overwrite:
        existing_rows = load_jsonl(predictions_jsonl)
    else:
        existing_rows = []

    done_qids = {
        str(row.get("query_id") or row.get("qid"))
        for row in existing_rows
        if isinstance(row, dict) and (row.get("query_id") is not None or row.get("qid") is not None)
    }
    out_rows = list(existing_rows)

    bundle = load_florence2(args)
    print(
        f"[INFO] Loaded Florence-2 from {bundle['model_dir']} with mode={bundle['load_mode_used']} "
        f"on {bundle['device']} and dtype={bundle['dtype']}."
    )
    print(f"[INFO] Writing predictions to {predictions_jsonl}")

    processed_now = 0
    skipped_existing = 0
    failures: List[Dict[str, Any]] = []
    start_time = time.time()

    for idx, item in enumerate(selected_queries, start=1):
        item = dict(item)
        qid = get_qid(item)
        item["qid"] = qid
        item["query_id"] = qid
        if qid in done_qids:
            skipped_existing += 1
            continue

        query = str(item.get("query", "")).strip()
        if not query:
            failures.append({"qid": qid, "error": "missing_query"})
            continue

        try:
            image_path = resolve_image_path(benchmark_root, item)
            boxes = infer_query(
                bundle=bundle,
                image_path=image_path,
                query=query,
                nms_thr=args.nms_thr,
                max_per_query=args.max_per_query,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            )
            out_rows.append(build_prediction_record(item, boxes))
            done_qids.add(qid)
            processed_now += 1
        except Exception as exc:
            failures.append(
                {
                    "qid": qid,
                    "error": repr(exc),
                }
            )
            print(f"[WARN] Failed on {qid}: {exc}", file=sys.stderr)
            if args.sleep_on_error > 0:
                time.sleep(args.sleep_on_error)
            continue

        if processed_now > 0 and processed_now % max(1, args.save_every) == 0:
            write_jsonl(predictions_jsonl, out_rows)
        if idx % max(1, args.log_every) == 0:
            print(
                f"[INFO] Progress {idx}/{len(selected_queries)} | "
                f"new={processed_now} skip={skipped_existing} fail={len(failures)}"
            )

    write_jsonl(predictions_jsonl, out_rows)

    elapsed_sec = time.time() - start_time
    summary = {
        "model_path": str(args.model_path),
        "resolved_model_dir": str(bundle["model_dir"]),
        "load_mode": args.load_mode,
        "load_mode_used": bundle["load_mode_used"],
        "queries_jsonl": str(queries_jsonl),
        "eval_queries_jsonl": str(eval_queries_jsonl),
        "benchmark_root": str(benchmark_root),
        "predictions_jsonl": str(predictions_jsonl),
        "num_queries_total_in_file": len(all_queries),
        "num_queries_selected": len(selected_queries),
        "num_predictions_total": len(out_rows),
        "num_processed_now": processed_now,
        "num_skipped_existing": skipped_existing,
        "num_failures": len(failures),
        "nms_thr": args.nms_thr,
        "max_per_query": args.max_per_query,
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "device": str(bundle["device"]),
        "dtype": str(bundle["dtype"]),
        "elapsed_sec": round(elapsed_sec, 3),
        "failures": failures[:100],
    }
    write_json(run_summary_json, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.skip_official_eval:
        run_official_eval(
            eval_script=eval_script,
            queries_jsonl=eval_queries_jsonl,
            predictions_jsonl=predictions_jsonl,
            out_dir=official_eval_dir,
        )
        print(f"[DONE] Official AgroVG T1 evaluation saved to {official_eval_dir}")
    else:
        print("[DONE] Prediction dump finished; official evaluation was skipped.")


if __name__ == "__main__":
    main()
