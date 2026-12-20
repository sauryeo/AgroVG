#!/usr/bin/env python3
"""Run AgroVG T2 grounding-mask inference with Florence-2 segmentation.

This script reads T2 query JSONL files, asks Florence-2 to solve
``<REFERRING_EXPRESSION_SEGMENTATION>``, rasterizes returned polygons into
binary masks, and optionally evaluates the masks with
``evaluate_masks.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from types import MethodType
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


T2_ROOT = Path(__file__).resolve().parent
DEFAULT_EVAL_SCRIPT = T2_ROOT / "evaluate_masks.py"
TASK_PROMPT = "<REFERRING_EXPRESSION_SEGMENTATION>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgroVG T2 mask inference with a local Florence-2 checkpoint."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Local Florence-2 checkpoint directory, or model.safetensors inside it.",
    )
    parser.add_argument(
        "--queries-jsonl",
        type=Path,
        required=True,
        help="T2 queries_dev.jsonl or queries_test.jsonl.",
    )
    parser.add_argument(
        "--benchmark-root",
        "--image-root",
        dest="benchmark_root",
        type=Path,
        required=True,
        help="T2 root containing images/, instance_maps/, and queries/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for predictions, masks, optional subset queries, and eval outputs.",
    )
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=None,
        help="Explicit prediction JSONL path. Overrides the default under --out-dir.",
    )
    parser.add_argument(
        "--eval-script",
        type=Path,
        default=DEFAULT_EVAL_SCRIPT,
        help="Path to t2/evaluate_masks.py.",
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
        help="Native uses transformers Florence2 classes; remote_code uses checkpoint code.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
        help=(
            "Attention backend passed to from_pretrained(). Florence-2 remote "
            "code is most compatible with eager on recent transformers versions."
        ),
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
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar. Falls back to log-every messages if tqdm is unavailable.",
    )
    parser.add_argument(
        "--sleep-on-error",
        type=float,
        default=0.0,
        help="Optional sleep seconds after a per-query inference failure.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face to fetch missing files. Default is local-files-only.",
    )
    parser.add_argument(
        "--save-raw-output",
        action="store_true",
        help="Store raw Florence-2 generation text in predictions JSONL.",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Save side-by-side visualizations. Layout is controlled by --vis-mode.",
    )
    parser.add_argument(
        "--vis-dir",
        type=Path,
        default=None,
        help="Visualization output directory. Default is <out-dir>/vis.",
    )
    parser.add_argument(
        "--vis-mode",
        choices=["mask", "overlay", "both"],
        default="mask",
        help=(
            "Visualization layout. mask: left original, right binary mask. "
            "overlay: left original, right prediction overlay. both: original, mask, overlay."
        ),
    )
    parser.add_argument(
        "--keep-pred-masks",
        action="store_true",
        help=(
            "Keep binary prediction masks under <out-dir>/pred_masks. By default "
            "they are written to a temporary directory for evaluation and removed after scoring."
        ),
    )
    parser.add_argument(
        "--max-vis",
        type=int,
        default=0,
        help="Maximum number of visualizations to save. 0 means no limit.",
    )
    parser.add_argument(
        "--vis-max-side",
        type=int,
        default=1280,
        help="Resize visualization panels so the longest side is at most this value. 0 keeps original size.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Only dump masks/predictions; do not invoke the T2 mask evaluator.",
    )
    parser.add_argument(
        "--raise-on-error",
        action="store_true",
        help="Raise the first per-query inference error with a full traceback.",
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


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def wrap_text(text: str, font: Any, max_width: int) -> List[str]:
    if max_width <= 0:
        return [text]

    def text_width(s: str) -> int:
        try:
            bbox = font.getbbox(s)
            return int(bbox[2] - bbox[0])
        except Exception:
            return len(s) * 8

    lines: List[str] = []
    current = ""
    for token in text.split():
        candidate = token if not current else f"{current} {token}"
        if text_width(candidate) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = token
    if current:
        lines.append(current)
    return lines or [text]


def progress_iter(items: List[Dict[str, Any]], disabled: bool):
    if disabled:
        return enumerate(items, start=1)
    try:
        from tqdm import tqdm

        return enumerate(tqdm(items, desc="Florence-2 T2", unit="query"), start=1)
    except Exception:
        return enumerate(items, start=1)


def get_qid(item: Dict[str, Any]) -> str:
    for key in ("query_id", "qid", "id"):
        value = item.get(key)
        if value is not None:
            return str(value)
    raise KeyError("Query record has no query_id/qid/id")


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
        weight_names = {
            "model.safetensors",
            "pytorch_model.bin",
        }
        is_shard = (
            path.name.startswith("model-") and path.suffix == ".safetensors"
        ) or (
            path.name.startswith("pytorch_model-") and path.suffix == ".bin"
        )
        if path.name not in weight_names and not is_shard:
            raise ValueError(
                "--model-path points to a file, but it is not a supported "
                f"Transformers weight file: {path}"
            )
        return path.parent
    return path


def find_weight_files(model_dir: Path) -> List[Path]:
    patterns = [
        "model.safetensors",
        "model-*.safetensors",
        "pytorch_model.bin",
        "pytorch_model-*.bin",
    ]
    files: List[Path] = []
    for pattern in patterns:
        files.extend(sorted(model_dir.glob(pattern)))
    return [path for path in files if path.is_file()]


def validate_model_dir(model_dir: Path) -> None:
    required = [
        model_dir / "config.json",
        model_dir / "preprocessor_config.json",
        model_dir / "tokenizer_config.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if not find_weight_files(model_dir):
        missing.append(
            "one of {model.safetensors, model-*.safetensors, "
            "pytorch_model.bin, pytorch_model-*.bin}"
        )
    has_tokenizer_json = (model_dir / "tokenizer.json").exists()
    has_vocab_pair = (model_dir / "vocab.json").exists() and (model_dir / "merges.txt").exists()
    if not has_tokenizer_json and not has_vocab_pair:
        missing.append("one of {tokenizer.json} or {vocab.json + merges.txt}")
    if missing:
        raise FileNotFoundError(
            "Florence-2 local directory is incomplete. Missing files: "
            f"{missing}. Point --model-path to the directory containing both "
            "the Florence-2 config/tokenizer files and model weights, or download "
            "the full Hugging Face repo including large weight files."
        )


def default_out_dir(queries_jsonl: Path) -> Path:
    return queries_jsonl.resolve().parents[1] / "predictions" / "florence2_t2" / queries_jsonl.stem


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
        raise KeyError(f"Query record {get_qid(item)} has no rgb_relpath/image_path")
    rel_path = Path(str(rel))
    if rel_path.is_absolute():
        return rel_path
    return root / rel_path


def resolve_device_and_dtype(args: argparse.Namespace):
    import torch

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if args.dtype == "auto":
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    elif args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    if not str(device).startswith("cuda") and dtype != torch.float32:
        dtype = torch.float32

    return torch.device(device), dtype


def load_florence2(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    model_dir = resolve_model_dir(args.model_path)
    validate_model_dir(model_dir)
    device, dtype = resolve_device_and_dtype(args)

    common_kwargs: Dict[str, Any] = {"local_files_only": not args.allow_download}
    model_kwargs: Dict[str, Any] = {"torch_dtype": dtype, **common_kwargs}
    if args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = args.attn_implementation

    native_error: Exception | None = None
    remote_error: Exception | None = None

    if args.load_mode in ("auto", "native"):
        try:
            from transformers import Florence2ForConditionalGeneration, Florence2Processor

            processor = Florence2Processor.from_pretrained(str(model_dir), **common_kwargs)
            model = Florence2ForConditionalGeneration.from_pretrained(str(model_dir), **model_kwargs)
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
            patch_remote_code_generation(model)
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
        f"Remote-code loader error: {repr(remote_error)}"
    )


def patch_remote_code_generation(model: Any) -> None:
    """Patch Florence-2 remote-code generation for newer Transformers.

    Some Florence-2 remote-code checkpoints assume ``past_key_values`` is either
    a fully populated cache or ``None``. Newer ``transformers.generate`` can pass
    a cache-shaped object whose first tensor is still ``None`` during the first
    beam-search step. The upstream method then crashes at
    ``past_key_values[0][0].shape``. Treat that case as no cache.
    """

    language_model = getattr(model, "language_model", None)
    if language_model is None or not hasattr(language_model, "prepare_inputs_for_generation"):
        return

    def patched_prepare_inputs_for_generation(
        self,
        decoder_input_ids,
        past_key_values=None,
        attention_mask=None,
        decoder_attention_mask=None,
        head_mask=None,
        decoder_head_mask=None,
        cross_attn_head_mask=None,
        use_cache=None,
        encoder_outputs=None,
        **kwargs,
    ):
        has_usable_cache = (
            past_key_values is not None
            and len(past_key_values) > 0
            and past_key_values[0] is not None
            and len(past_key_values[0]) > 0
            and past_key_values[0][0] is not None
        )
        if has_usable_cache:
            past_length = past_key_values[0][0].shape[2]
            if decoder_input_ids.shape[1] > past_length:
                remove_prefix_length = past_length
            else:
                remove_prefix_length = decoder_input_ids.shape[1] - 1
            decoder_input_ids = decoder_input_ids[:, remove_prefix_length:]
        else:
            past_key_values = None

        return {
            "input_ids": None,
            "encoder_outputs": encoder_outputs,
            "past_key_values": past_key_values,
            "decoder_input_ids": decoder_input_ids,
            "attention_mask": attention_mask,
            "decoder_attention_mask": decoder_attention_mask,
            "head_mask": head_mask,
            "decoder_head_mask": decoder_head_mask,
            "cross_attn_head_mask": cross_attn_head_mask,
            "use_cache": use_cache,
        }

    language_model.prepare_inputs_for_generation = MethodType(
        patched_prepare_inputs_for_generation,
        language_model,
    )


def move_batch_to_device(batch: Dict[str, Any], torch_module: Any, device: Any, dtype: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            if hasattr(value, "dtype") and torch_module.is_floating_point(value):
                out[key] = value.to(device=device, dtype=dtype)
            else:
                out[key] = value.to(device=device)
        else:
            out[key] = value
    return out


def generate_with_florence2(
    bundle: Dict[str, Any],
    inputs: Dict[str, Any],
    max_new_tokens: int,
    num_beams: int,
) -> Any:
    """Generate robustly across native and remote-code Florence-2 variants.

    Some remote-code Florence-2 releases build the merged image/text attention
    mask inside ``generate()`` but do not forward it to the language model.
    Newer Transformers versions can then fail with ``NoneType.shape`` inside
    generation. For remote-code models exposing the needed helpers, build the
    merged embeddings and attention mask here explicitly.
    """

    torch = bundle["torch"]
    model = bundle["model"]
    load_mode_used = bundle["load_mode_used"]

    if (
        load_mode_used == "remote_code"
        and hasattr(model, "_encode_image")
        and hasattr(model, "_merge_input_ids_with_image_features")
        and hasattr(model, "language_model")
    ):
        input_ids = inputs.get("input_ids")
        pixel_values = inputs.get("pixel_values")
        if input_ids is None or pixel_values is None:
            raise ValueError("Florence-2 remote-code generation requires input_ids and pixel_values.")

        inputs_embeds = model.get_input_embeddings()(input_ids)
        image_features = model._encode_image(pixel_values)
        inputs_embeds, attention_mask = model._merge_input_ids_with_image_features(
            image_features,
            inputs_embeds,
        )
        attention_mask = attention_mask.to(inputs_embeds.device)
        if hasattr(inputs_embeds, "dtype"):
            attention_mask = attention_mask.to(inputs_embeds.dtype)

        return model.language_model.generate(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            use_cache=False,
        )

    generate_inputs = dict(inputs)
    with torch.inference_mode():
        return model.generate(
            **generate_inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            use_cache=False,
        )


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def normalize_polygon(candidate: Any) -> List[float] | None:
    if not isinstance(candidate, (list, tuple)):
        return None
    if len(candidate) >= 6 and len(candidate) % 2 == 0 and all(is_number(v) for v in candidate):
        return [float(v) for v in candidate]
    if (
        len(candidate) >= 3
        and all(isinstance(point, (list, tuple)) and len(point) == 2 for point in candidate)
        and all(is_number(v) for point in candidate for v in point)
    ):
        flat: List[float] = []
        for x, y in candidate:
            flat.extend([float(x), float(y)])
        return flat
    return None


def collect_polygons(node: Any, out: List[List[float]]) -> None:
    polygon = normalize_polygon(node)
    if polygon is not None:
        out.append(polygon)
        return
    if isinstance(node, dict):
        for key in ("polygons", "polygon", "mask"):
            if key in node:
                collect_polygons(node[key], out)
        return
    if isinstance(node, (list, tuple)):
        for child in node:
            collect_polygons(child, out)


def extract_answer_polygons(answer: Any) -> List[List[float]]:
    polygons: List[List[float]] = []
    if isinstance(answer, dict):
        collect_polygons(answer.get("polygons", []), polygons)
    else:
        collect_polygons(answer, polygons)
    return polygons


def rasterize_polygons(polygons: Sequence[Sequence[float]], size: Tuple[int, int]) -> Image.Image:
    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            continue
        coords = []
        for idx in range(0, len(polygon), 2):
            x = min(max(float(polygon[idx]), 0.0), max(float(width - 1), 0.0))
            y = min(max(float(polygon[idx + 1]), 0.0), max(float(height - 1), 0.0))
            coords.append((x, y))
        if len(coords) >= 3:
            draw.polygon(coords, fill=255)
    return mask


def resize_for_visualization(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, resample=Image.Resampling.LANCZOS)


def overlay_mask_on_image(
    image: Image.Image,
    mask: Image.Image,
    color: Tuple[int, int, int] = (255, 0, 0),
    alpha: int = 120,
) -> Image.Image:
    base = image.convert("RGBA")
    mask_l = mask.convert("L")
    if mask_l.size != base.size:
        mask_l = mask_l.resize(base.size, resample=Image.Resampling.NEAREST)
    color_layer = Image.new("RGBA", base.size, (*color, alpha))
    transparent = Image.new("RGBA", base.size, (0, 0, 0, 0))
    colored_mask = Image.composite(color_layer, transparent, mask_l)
    return Image.alpha_composite(base, colored_mask).convert("RGB")


def mask_to_rgb(mask: Image.Image) -> Image.Image:
    mask_l = mask.convert("L")
    return Image.merge("RGB", (mask_l, mask_l, mask_l))


def save_side_by_side_visualization(
    image_path: Path,
    pred_mask: Image.Image,
    out_path: Path,
    max_side: int,
    mode: str,
    title: str,
) -> None:
    image = Image.open(image_path).convert("RGB")
    panels = [image]
    if mode in ("mask", "both"):
        panels.append(mask_to_rgb(pred_mask))
    if mode in ("overlay", "both"):
        panels.append(overlay_mask_on_image(image, pred_mask))

    resized = [resize_for_visualization(panel, max_side) for panel in panels]
    canvas = Image.new(
        "RGB",
        (sum(panel.width for panel in resized), max(panel.height for panel in resized)),
        (255, 255, 255),
    )
    x_offset = 0
    for panel in resized:
        canvas.paste(panel, (x_offset, 0))
        x_offset += panel.width

    font = ImageFont.load_default()
    title_lines = wrap_text(title, font, max(1, canvas.width - 24))
    line_height = 14
    header_h = max(28, 10 + line_height * len(title_lines))
    titled = Image.new("RGB", (canvas.width, canvas.height + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(titled)
    y = 6
    for line in title_lines:
        draw.text((12, y), line, fill=(0, 0, 0), font=font)
        y += line_height
    titled.paste(canvas, (0, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    titled.save(out_path, quality=95)


def infer_query(
    bundle: Dict[str, Any],
    image_path: Path,
    query: str,
    max_new_tokens: int,
    num_beams: int,
) -> Dict[str, Any]:
    torch = bundle["torch"]
    processor = bundle["processor"]
    device = bundle["device"]
    dtype = bundle["dtype"]

    image = Image.open(image_path).convert("RGB")
    prompt = f"{TASK_PROMPT}{query}"
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = move_batch_to_device(inputs, torch, device, dtype)

    with torch.inference_mode():
        generated_ids = generate_with_florence2(
            bundle=bundle,
            inputs=inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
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
    polygons = extract_answer_polygons(task_answer)
    mask = rasterize_polygons(polygons, image.size)
    return {
        "mask": mask,
        "polygons": polygons,
        "raw_text": generated_text,
        "image_size": image.size,
    }


def build_prediction_record(
    item: Dict[str, Any],
    mask_relpath: str,
    pred_area: int,
    num_polygons: int,
    polygons: Sequence[Sequence[float]],
    vis_relpath: str | None,
    raw_text: str | None,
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
        "num_polygons": num_polygons,
        "polygons": polygons,
    }
    if vis_relpath is not None:
        rec["vis_path"] = vis_relpath
    if raw_text is not None:
        rec["raw_text"] = raw_text
    return rec


def run_eval(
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


def main() -> None:
    args = parse_args()
    queries_jsonl = args.queries_jsonl.resolve()
    benchmark_root = args.benchmark_root.resolve()
    eval_script = args.eval_script.resolve()
    subset_tag = build_subset_tag(args)

    out_dir = (args.out_dir or default_out_dir(queries_jsonl)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    legacy_mask_dir = out_dir / "pred_masks"
    if not args.keep_pred_masks and args.overwrite and legacy_mask_dir.exists():
        shutil.rmtree(legacy_mask_dir)
    mask_dir = out_dir / "pred_masks" if args.keep_pred_masks else out_dir / ".tmp_pred_masks"
    if not args.keep_pred_masks and mask_dir.exists():
        shutil.rmtree(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = (args.vis_dir.resolve() if args.vis_dir is not None else out_dir / "vis")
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

    bundle = load_florence2(args)
    print(
        f"[INFO] Loaded Florence-2 from {bundle['model_dir']} with mode={bundle['load_mode_used']} "
        f"on {bundle['device']} and dtype={bundle['dtype']}."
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
    start_time = time.time()

    for idx, item in progress_iter(selected_queries, disabled=args.no_progress):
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
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            )
            mask_path = mask_dir / f"{qid}.png"
            result["mask"].save(mask_path)
            pred_area = int((np.array(result["mask"]) > 0).sum())
            mask_relpath = str(mask_path.relative_to(out_dir))
            vis_relpath = None
            if args.save_vis and (args.max_vis <= 0 or saved_vis < args.max_vis):
                vis_path = vis_dir / f"{qid}.jpg"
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
            out_rows.append(
                build_prediction_record(
                    item=item,
                    mask_relpath=mask_relpath,
                    pred_area=pred_area,
                    num_polygons=len(result["polygons"]),
                    polygons=result["polygons"],
                    vis_relpath=vis_relpath,
                    raw_text=result["raw_text"] if args.save_raw_output else None,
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
        "model": "Florence-2",
        "model_path": str(args.model_path),
        "resolved_model_dir": str(bundle["model_dir"]),
        "load_mode": args.load_mode,
        "load_mode_used": bundle["load_mode_used"],
        "task_prompt": TASK_PROMPT,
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
        "num_queries_total_in_file": len(all_queries),
        "num_queries_selected": len(selected_queries),
        "num_predictions_total": len(out_rows),
        "num_processed_now": processed_now,
        "num_skipped_existing": skipped_existing,
        "num_failures": len(failures),
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "device": str(bundle["device"]),
        "dtype": str(bundle["dtype"]),
        "elapsed_sec": round(elapsed_sec, 3),
        "failures": failures[:100],
    }
    write_json(run_summary_json, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.skip_eval:
        run_eval(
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
