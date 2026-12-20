#!/usr/bin/env python3
"""Run AgroVG T2 grounding-mask inference with OWLv2-Large + SAM."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


T2_ROOT = Path(__file__).resolve().parents[1]
SEGM_ROOT = T2_ROOT / "segmllm"
AGROVG_ROOT = T2_ROOT
if str(SEGM_ROOT) not in sys.path:
    sys.path.insert(0, str(SEGM_ROOT))

from common.eval_utils import run_t2_mask_eval
from common.t2_io import (
    build_subset_tag,
    default_out_dir,
    get_qid,
    load_jsonl,
    make_predictions_path,
    make_subset_queries_path,
    progress_iter,
    resolve_image_path,
    select_queries,
    write_json,
    write_jsonl,
)
from common.visualization import save_side_by_side_visualization
from owlv2_sam_runner import infer_query, load_owlv2_sam


DEFAULT_EVAL_SCRIPT = AGROVG_ROOT / "evaluate_masks.py"
DEFAULT_OWLV2_MODEL_PATH = os.environ.get("OWLV2_MODEL_PATH")
DEFAULT_SAM_REPO = os.environ.get("SAM_REPO")
DEFAULT_SAM_CHECKPOINT_PATH = os.environ.get("SAM_CHECKPOINT_PATH")
DEFAULT_PROMPT_TEMPLATE = "{query}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgroVG T2 mask inference with OWLv2 + SAM.")
    parser.add_argument(
        "--owlv2-model-path",
        type=Path,
        default=Path(DEFAULT_OWLV2_MODEL_PATH) if DEFAULT_OWLV2_MODEL_PATH else None,
        required=DEFAULT_OWLV2_MODEL_PATH is None,
        help=(
            "Local OWLv2 Hugging Face model directory, e.g. "
            "weights/OWLv2/owlv2-large-patch14-ensemble. "
            "Can also be set by OWLV2_MODEL_PATH."
        ),
    )
    parser.add_argument(
        "--sam-repo",
        type=Path,
        default=Path(DEFAULT_SAM_REPO) if DEFAULT_SAM_REPO else None,
        required=DEFAULT_SAM_REPO is None,
        help=(
            "Local Segment Anything runtime. Can also be set by SAM_REPO."
        ),
    )
    parser.add_argument(
        "--sam-checkpoint-path",
        type=Path,
        default=Path(DEFAULT_SAM_CHECKPOINT_PATH) if DEFAULT_SAM_CHECKPOINT_PATH else None,
        required=DEFAULT_SAM_CHECKPOINT_PATH is None,
        help="Local SAM checkpoint file or directory. Can also be set by SAM_CHECKPOINT_PATH.",
    )
    parser.add_argument(
        "--sam-version",
        choices=["vit_b", "vit_l", "vit_h"],
        default="vit_h",
        help="SAM backbone version.",
    )
    parser.add_argument("--use-sam-hq", action="store_true")
    parser.add_argument("--queries-jsonl", type=Path, required=True)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        required=True,
        help="T2 root containing images/, instance_maps/, and queries/.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--predictions-jsonl", type=Path, default=None)
    parser.add_argument("--eval-script", type=Path, default=DEFAULT_EVAL_SCRIPT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=0.10,
        help="OWLv2 detection score threshold. OWLv2 scores are often lower than GroundingDINO.",
    )
    parser.add_argument(
        "--max-boxes",
        type=int,
        default=1,
        help="Keep top-K OWLv2 boxes before SAM. 0 means union all boxes above threshold.",
    )
    parser.add_argument(
        "--multimask-output",
        action="store_true",
        help="Ask SAM for three masks per box and keep the highest predicted-IoU mask.",
    )
    parser.add_argument(
        "--prompt-template",
        type=str,
        default=DEFAULT_PROMPT_TEMPLATE,
        help='Prompt template. Use "{query}" as the T2 query placeholder.',
    )
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--sample-mode", choices=["first", "random"], default="first")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--save-raw-output", action="store_true")
    parser.add_argument("--save-vis", action="store_true")
    parser.add_argument("--vis-dir", type=Path, default=None)
    parser.add_argument("--vis-mode", choices=["mask", "overlay", "both"], default="overlay")
    parser.add_argument("--max-vis", type=int, default=0)
    parser.add_argument("--vis-max-side", type=int, default=1280)
    parser.add_argument(
        "--keep-pred-masks",
        action="store_true",
        help="Keep binary prediction masks under <out-dir>/pred_masks.",
    )
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--raise-on-error", action="store_true")
    parser.add_argument("--sleep-on-error", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_prediction_record(
    item: Dict[str, Any],
    mask_relpath: str,
    pred_area: int,
    num_masks: int,
    num_candidates: int,
    vis_relpath: Optional[str],
    scores: Optional[List[float]],
    boxes: Optional[List[List[float]]],
    labels: Optional[List[int]],
    prompt: Optional[str],
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "query_id": get_qid(item),
        "image_id": item.get("image_id"),
        "query": item.get("query"),
        "query_type": item.get("query_type"),
        "program_type": item.get("program_type"),
        "source": item.get("source"),
        "scene_family": item.get("scene_family"),
        "target_count": item.get("target_count"),
        "is_empty": item.get("is_empty"),
        "mask_path": mask_relpath,
        "mask_format": "binary_png_0_255",
        "pred_area": pred_area,
        "num_owlv2_sam_masks": num_masks,
        "num_owlv2_candidates": num_candidates,
    }
    if vis_relpath is not None:
        rec["vis_path"] = vis_relpath
    if scores is not None:
        rec["owlv2_scores"] = scores
    if boxes is not None:
        rec["owlv2_boxes_xyxy"] = boxes
    if labels is not None:
        rec["owlv2_labels"] = labels
    if prompt is not None:
        rec["prompt"] = prompt
    return rec


def main() -> None:
    args = parse_args()

    queries_jsonl = args.queries_jsonl.resolve()
    benchmark_root = args.benchmark_root.resolve()
    eval_script = args.eval_script.resolve()
    subset_tag = build_subset_tag(args.max_queries, args.sample_mode, args.sample_seed)

    out_dir = (args.out_dir or default_out_dir(queries_jsonl, "owlv2_sam_t2")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    legacy_mask_dir = out_dir / "pred_masks"
    if not args.keep_pred_masks and args.overwrite and legacy_mask_dir.exists():
        shutil.rmtree(legacy_mask_dir)
    mask_dir = out_dir / "pred_masks" if args.keep_pred_masks else out_dir / ".tmp_pred_masks"
    if not args.keep_pred_masks and mask_dir.exists():
        shutil.rmtree(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)

    vis_dir = args.vis_dir.resolve() if args.vis_dir is not None else out_dir / "vis"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    predictions_jsonl = (
        args.predictions_jsonl.resolve()
        if args.predictions_jsonl is not None
        else make_predictions_path(out_dir, queries_jsonl, subset_tag)
    )
    subset_queries_jsonl = make_subset_queries_path(out_dir, queries_jsonl, subset_tag)
    eval_queries_jsonl = queries_jsonl
    eval_out_dir = out_dir / "eval"
    run_summary_json = out_dir / "run_summary.json"

    all_queries = load_jsonl(queries_jsonl)
    selected_queries = select_queries(
        queries=all_queries,
        query_path=queries_jsonl,
        max_queries=args.max_queries,
        sample_mode=args.sample_mode,
        sample_seed=args.sample_seed,
    )
    if subset_queries_jsonl is not None:
        write_jsonl(subset_queries_jsonl, selected_queries)
        eval_queries_jsonl = subset_queries_jsonl

    existing_rows = [] if args.overwrite or not predictions_jsonl.exists() else load_jsonl(predictions_jsonl)
    done_qids = {
        str(row.get("query_id") or row.get("qid"))
        for row in existing_rows
        if isinstance(row, dict) and (row.get("query_id") is not None or row.get("qid") is not None)
    }
    out_rows = list(existing_rows)

    bundle = load_owlv2_sam(
        owlv2_model_path=args.owlv2_model_path,
        sam_repo=args.sam_repo,
        sam_checkpoint_path=args.sam_checkpoint_path,
        sam_version=args.sam_version,
        use_sam_hq=args.use_sam_hq,
        device=args.device,
        precision=args.precision,
    )
    print(
        f"[INFO] Loaded OWLv2+SAM model={bundle['owlv2_model_path']} on {args.device}; "
        f"sam_repo={bundle['sam_repo']}, sam_ckpt={bundle['sam_checkpoint_path']}, "
        f"sam_version={args.sam_version}, precision={args.precision}."
    )
    print(f"[INFO] Writing predictions to {predictions_jsonl}")
    if args.keep_pred_masks:
        print(f"[INFO] Writing masks to {mask_dir}")
    else:
        print(f"[INFO] Writing temporary masks to {mask_dir}; they will be removed after evaluation.")
    if args.save_vis:
        print(f"[INFO] Writing side-by-side visualizations to {vis_dir}")

    processed_now = 0
    skipped_existing = 0
    saved_vis = 0
    failures: List[Dict[str, Any]] = []
    vis_failures: List[Dict[str, Any]] = []
    start_time = time.time()

    for idx, item in progress_iter(selected_queries, desc="OWLv2+SAM T2", disabled=args.no_progress):
        qid = get_qid(item)
        if qid in done_qids:
            skipped_existing += 1
            continue

        query = str(item.get("query", "")).strip()
        if not query:
            failures.append({"query_id": qid, "error": "missing_query"})
            continue

        try:
            image_path = resolve_image_path(benchmark_root, item)
            result = infer_query(
                bundle=bundle,
                image_path=image_path,
                query=query,
                prompt_template=args.prompt_template,
                box_threshold=args.box_threshold,
                max_boxes=args.max_boxes,
                multimask_output=args.multimask_output,
            )
            mask_path = mask_dir / f"{qid}.png"
            result["mask"].save(mask_path)
            pred_area = int((np.array(result["mask"]) > 0).sum())
            mask_relpath = str(mask_path.relative_to(out_dir))

            vis_relpath = None
            if args.save_vis and (args.max_vis <= 0 or saved_vis < args.max_vis):
                vis_path = vis_dir / f"{qid}.jpg"
                try:
                    save_side_by_side_visualization(
                        image_path=image_path,
                        pred_mask=result["mask"],
                        out_path=vis_path,
                        max_side=args.vis_max_side,
                        mode=args.vis_mode,
                        title=f"{qid} | {query}",
                    )
                    saved_vis += 1
                    try:
                        vis_relpath = str(vis_path.relative_to(out_dir))
                    except ValueError:
                        vis_relpath = str(vis_path)
                except Exception as exc:
                    vis_failures.append({"query_id": qid, "error": repr(exc)})
                    print(f"[WARN] Visualization failed on {qid}: {exc}", file=sys.stderr)

            out_rows.append(
                build_prediction_record(
                    item=item,
                    mask_relpath=mask_relpath,
                    pred_area=pred_area,
                    num_masks=int(result["num_masks"]),
                    num_candidates=int(result["num_candidates"]),
                    vis_relpath=vis_relpath,
                    scores=result["scores"] if args.save_raw_output else None,
                    boxes=result["boxes"] if args.save_raw_output else None,
                    labels=result["labels"] if args.save_raw_output else None,
                    prompt=result["prompt"] if args.save_raw_output else None,
                )
            )
            done_qids.add(qid)
            processed_now += 1
        except Exception as exc:
            if args.raise_on_error:
                raise
            failures.append({"query_id": qid, "error": repr(exc)})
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
        "task": "AgroVG T2 grounding mask",
        "model": "OWLv2-Large + SAM",
        "owlv2_model_path": str(bundle["owlv2_model_path"]),
        "sam_repo": str(bundle["sam_repo"]),
        "sam_checkpoint_path": str(bundle["sam_checkpoint_path"]),
        "sam_version": args.sam_version,
        "use_sam_hq": bool(args.use_sam_hq),
        "precision": args.precision,
        "queries_jsonl": str(queries_jsonl),
        "eval_queries_jsonl": str(eval_queries_jsonl),
        "benchmark_root": str(benchmark_root),
        "out_dir": str(out_dir),
        "predictions_jsonl": str(predictions_jsonl),
        "mask_dir": str(mask_dir),
        "pred_masks_retained": bool(args.keep_pred_masks),
        "vis_dir": str(vis_dir) if args.save_vis else None,
        "vis_mode": args.vis_mode if args.save_vis else None,
        "num_visualizations": saved_vis,
        "prompt_template": args.prompt_template,
        "box_threshold": args.box_threshold,
        "max_boxes": args.max_boxes,
        "multimask_output": bool(args.multimask_output),
        "num_queries_total_in_file": len(all_queries),
        "num_queries_selected": len(selected_queries),
        "num_predictions_total": len(out_rows),
        "num_processed_now": processed_now,
        "num_skipped_existing": skipped_existing,
        "num_failures": len(failures),
        "num_vis_failures": len(vis_failures),
        "elapsed_sec": round(elapsed_sec, 3),
        "failures": failures[:100],
        "vis_failures": vis_failures[:100],
    }
    write_json(run_summary_json, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.skip_eval:
        run_t2_mask_eval(
            eval_script=eval_script,
            queries_jsonl=eval_queries_jsonl,
            benchmark_root=benchmark_root,
            predictions_jsonl=predictions_jsonl,
            prediction_root=out_dir,
            out_dir=eval_out_dir,
        )
        print(f"[DONE] T2 mask evaluation saved to {eval_out_dir}")
    else:
        print("[DONE] Prediction dump finished; T2 evaluation was skipped.")

    if not args.keep_pred_masks and mask_dir.exists():
        shutil.rmtree(mask_dir)
        print(f"[INFO] Removed temporary prediction masks: {mask_dir}")


if __name__ == "__main__":
    main()
