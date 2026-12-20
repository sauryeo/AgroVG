#!/usr/bin/env python3
"""Run AgroVG T2 grounding-mask inference with PixelLM."""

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
from pixellm import infer_query, load_pixellm


DEFAULT_EVAL_SCRIPT = AGROVG_ROOT / "evaluate_masks.py"
DEFAULT_PIXELLM_REPO = os.environ.get("PIXELLM_REPO")
DEFAULT_MODEL_PATH = os.environ.get("PIXELLM_MODEL_PATH")
DEFAULT_PREPROCESSOR_CONFIG = os.environ.get("PIXELLM_PREPROCESSOR_CONFIG")
DEFAULT_PROMPT_TEMPLATE = "{query} Please output segmentation mask."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AgroVG T2 mask inference with PixelLM.")
    parser.add_argument(
        "--pixellm-repo",
        type=Path,
        default=Path(DEFAULT_PIXELLM_REPO) if DEFAULT_PIXELLM_REPO else None,
        required=DEFAULT_PIXELLM_REPO is None,
        help="Path to the cleaned official PixelLM runtime. Can also be set by PIXELLM_REPO.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH else None,
        required=DEFAULT_MODEL_PATH is None,
        help="Local PixelLM hf_model directory. Can also be set by PIXELLM_MODEL_PATH.",
    )
    parser.add_argument("--queries-jsonl", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--predictions-jsonl", type=Path, default=None)
    parser.add_argument("--eval-script", type=Path, default=DEFAULT_EVAL_SCRIPT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--model-max-length", type=int, default=512)
    parser.add_argument(
        "--vision-tower",
        type=str,
        default="openai/clip-vit-large-patch14-336",
        help="CLIP vision tower path/name. PixelLM official inference uses patch14-336.",
    )
    parser.add_argument(
        "--preprocessor-config",
        type=Path,
        default=Path(DEFAULT_PREPROCESSOR_CONFIG) if DEFAULT_PREPROCESSOR_CONFIG else None,
        help=(
            "Optional PixelLM CLIP preprocessor config. Can also be set by "
            "PIXELLM_PREPROCESSOR_CONFIG. Use <PIXELLM_REPO>/configs/preprocessor_448.json "
            "when reproducing the original PixelLM setup."
        ),
    )
    parser.add_argument("--seg-token-num", type=int, default=3)
    parser.add_argument("--image-feature-scale-num", type=int, default=2)
    parser.add_argument("--pad-train-clip-images", action="store_true", default=True)
    parser.add_argument("--no-pad-train-clip-images", dest="pad_train_clip_images", action="store_false")
    parser.add_argument("--resize-vision-tower", action="store_true", default=True)
    parser.add_argument("--no-resize-vision-tower", dest="resize_vision_tower", action="store_false")
    parser.add_argument("--resize-vision-tower-size", type=int, default=448)
    parser.add_argument("--vision-tower-for-mask", action="store_true", default=True)
    parser.add_argument("--no-vision-tower-for-mask", dest="vision_tower_for_mask", action="store_false")
    parser.add_argument("--separate-mm-projector", action="store_true", default=True)
    parser.add_argument("--no-separate-mm-projector", dest="separate_mm_projector", action="store_false")
    parser.add_argument("--conv-type", choices=["llava_v1", "llava_llama_2"], default="llava_v1")
    parser.add_argument("--no-use-mm-start-end", dest="use_mm_start_end", action="store_false")
    parser.set_defaults(use_mm_start_end=True)
    parser.add_argument("--prompt-template", type=str, default=DEFAULT_PROMPT_TEMPLATE)
    parser.add_argument("--max-new-tokens", type=int, default=512)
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
    parser.add_argument("--keep-pred-masks", action="store_true")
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
    vis_relpath: Optional[str],
    raw_text: Optional[str],
    prompt: Optional[str],
    mask_scores: Optional[Any],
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
        "num_pixellm_masks": num_masks,
    }
    if vis_relpath is not None:
        rec["vis_path"] = vis_relpath
    if raw_text is not None:
        rec["raw_text"] = raw_text
    if prompt is not None:
        rec["prompt"] = prompt
    if mask_scores is not None:
        rec["mask_scores"] = mask_scores
    return rec


def main() -> None:
    args = parse_args()
    if args.model_path is None:
        raise ValueError("Missing --model-path or PIXELLM_MODEL_PATH.")

    queries_jsonl = args.queries_jsonl.resolve()
    benchmark_root = args.benchmark_root.resolve()
    eval_script = args.eval_script.resolve()
    subset_tag = build_subset_tag(args.max_queries, args.sample_mode, args.sample_seed)

    out_dir = (args.out_dir or default_out_dir(queries_jsonl, "pixellm_t2")).resolve()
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

    bundle = load_pixellm(
        pixellm_repo=args.pixellm_repo,
        model_path=args.model_path,
        device=args.device,
        precision=args.precision,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        image_size=args.image_size,
        model_max_length=args.model_max_length,
        vision_tower_name=args.vision_tower,
        preprocessor_config=args.preprocessor_config,
        conv_type=args.conv_type,
        seg_token_num=args.seg_token_num,
        image_feature_scale_num=args.image_feature_scale_num,
        pad_train_clip_images=args.pad_train_clip_images,
        resize_vision_tower=args.resize_vision_tower,
        resize_vision_tower_size=args.resize_vision_tower_size,
        vision_tower_for_mask=args.vision_tower_for_mask,
        separate_mm_projector=args.separate_mm_projector,
    )
    print(
        f"[INFO] Loaded PixelLM from {bundle['model_path']} via repo={bundle['repo']} "
        f"on {args.device} with precision={args.precision}."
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

    for idx, item in progress_iter(selected_queries, desc="PixelLM T2", disabled=args.no_progress):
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
                conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end,
                precision=args.precision,
                image_size=args.image_size,
                max_new_tokens=args.max_new_tokens,
                pad_train_clip_images=args.pad_train_clip_images,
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
                    vis_relpath=vis_relpath,
                    raw_text=result["raw_text"] if args.save_raw_output else None,
                    prompt=result["prompt"] if args.save_raw_output else None,
                    mask_scores=result["mask_scores"] if args.save_raw_output else None,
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
        "model": "PixelLM",
        "model_path": str(args.model_path),
        "pixellm_repo": str(bundle["repo"]) if bundle["repo"] is not None else None,
        "vision_tower": args.vision_tower,
        "preprocessor_config": str(args.preprocessor_config) if args.preprocessor_config else None,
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
        "precision": args.precision,
        "seg_token_num": args.seg_token_num,
        "image_feature_scale_num": args.image_feature_scale_num,
        "max_new_tokens": args.max_new_tokens,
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
