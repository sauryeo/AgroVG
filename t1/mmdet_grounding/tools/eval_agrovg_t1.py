#!/usr/bin/env python3
"""Run AgroVG T1 query-aligned evaluation for Grounding models.

This wrapper aligns Grounding evaluation with the MLLM pipeline by:
1. converting ``queries_*.jsonl`` into an ODVG-style test jsonl,
2. running MMDetection test with a query-level dump metric, and
3. scoring the dumped predictions with ``t1/mllm/evaluate_grounding_predictions.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import os.path as osp
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from mmdet.registry import RUNNERS
from mmdet.utils import setup_cache_size_limit_of_dynamo

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from agrovg_mmdet import DumpAgroVGT1Results  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_SCRIPT = ROOT / 'mllm' / 'evaluate_grounding_predictions.py'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Align Grounding evaluation with AgroVG T1 scoring.')
    parser.add_argument('config', help='Test config file path.')
    parser.add_argument('checkpoint', help='Checkpoint file.')
    parser.add_argument(
        '--queries-jsonl',
        type=Path,
        required=True,
        help='AgroVG queries_*.jsonl used by the MLLM evaluation pipeline.')
    parser.add_argument(
        '--benchmark-root',
        type=Path,
        required=True,
        help='Root directory joined with each record\'s rgb_relpath.')
    parser.add_argument(
        '--work-dir',
        type=Path,
        default=None,
        help='MMEngine work directory for the temporary test run.')
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=None,
        help='Directory to store converted annotations, dumped predictions, '
        'and official evaluation outputs.')
    parser.add_argument(
        '--odvg-jsonl',
        type=Path,
        default=None,
        help='Optional explicit path for the converted ODVG test jsonl.')
    parser.add_argument(
        '--predictions-jsonl',
        type=Path,
        default=None,
        help='Optional explicit path for the dumped T1 predictions jsonl.')
    parser.add_argument(
        '--eval-script',
        type=Path,
        default=DEFAULT_EVAL_SCRIPT,
        help='Path to t1/mllm/evaluate_grounding_predictions.py.')
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.05,
        help='Score threshold applied before query-level NMS.')
    parser.add_argument(
        '--nms-thr',
        type=float,
        default=0.5,
        help='IoU threshold used for query-level class-agnostic NMS.')
    parser.add_argument(
        '--max-per-query',
        type=int,
        default=30,
        help='Maximum number of boxes kept for each query.')
    parser.add_argument(
        '--num-workers',
        type=int,
        default=2,
        help='Number of workers for the temporary test dataloader.')
    parser.add_argument(
        '--skip-official-eval',
        action='store_true',
        help='Only dump predictions, do not invoke the MLLM scorer.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override settings in the config file.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='Job launcher.')
    parser.add_argument(
        '--local_rank',
        '--local-rank',
        type=int,
        default=0)
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite generated files if they already exist.')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def _normalize_relpath(path_str: str) -> str:
    return path_str.replace('\\', '/')


def _sanitize_boxes(boxes: Any) -> List[List[float]]:
    if not isinstance(boxes, list):
        return []
    out: List[List[float]] = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except Exception:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        out.append([x1, y1, x2, y2])
    return out


def get_qid(rec: Dict[str, Any]) -> str:
    for key in ('query_id', 'qid', 'id'):
        value = rec.get(key)
        if value is not None:
            return str(value)
    raise KeyError('Query record has no query_id/qid/id')


def convert_queries_to_odvg(queries_jsonl: Path, odvg_jsonl: Path) -> Dict[str, Any]:
    queries = load_jsonl(queries_jsonl)
    rows: List[Dict[str, Any]] = []
    empty_queries = 0

    for rec in queries:
        qid = get_qid(rec)
        query = str(rec.get('query', '')).strip()
        if not query:
            raise ValueError(f'Query record without text: {qid}')

        filename = rec.get('rgb_relpath') or rec.get('image_path')
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f'Query record without rgb_relpath/image_path: {qid}')

        target_boxes = _sanitize_boxes(rec.get('target_boxes', []))
        if len(target_boxes) == 0:
            empty_queries += 1

        rows.append({
            'filename': _normalize_relpath(filename.strip()),
            'height': int(rec['height']),
            'width': int(rec['width']),
            'grounding': {
                'caption': query,
                'regions': [{
                    'phrase': query,
                    'tokens_positive': [[0, len(query)]],
                    'bbox': target_boxes,
                }],
            },
            'qid': qid,
            'query_id': qid,
            'image_id': rec.get('image_id'),
            'source': rec.get('source'),
            'split': rec.get('benchmark_split') or rec.get('split'),
            'scene_family': rec.get('scene_family'),
            'sensor_type': rec.get('sensor_type'),
            'group_id': rec.get('group_id'),
            'query': query,
            'query_type': rec.get('query_type'),
            'query_bucket': rec.get('query_bucket'),
            'program_type': rec.get('program_type'),
            'template_id': rec.get('template_id'),
            'target_count': int(rec.get('target_count', len(target_boxes))),
            'is_empty': bool(rec.get('is_empty', len(target_boxes) == 0)),
            'meta': rec.get('meta', {}),
        })

    write_jsonl(odvg_jsonl, rows)
    return {
        'num_queries': len(rows),
        'num_empty_queries': empty_queries,
        'odvg_jsonl': str(odvg_jsonl),
    }


def unwrap_dataset_cfg(dataset_cfg):
    cur = dataset_cfg
    while 'dataset' in cur:
        cur = cur['dataset']
    return cur


def ensure_test_pipeline(test_pipeline: List[dict]) -> List[dict]:
    pipeline = copy.deepcopy(test_pipeline)

    has_load_ann = False
    has_load_text = False
    pack_idx = None
    for idx, transform in enumerate(pipeline):
        t = transform['type']
        if t == 'LoadAnnotations':
            has_load_ann = True
        elif t == 'LoadTextAnnotations':
            has_load_text = True
        elif t == 'PackDetInputs':
            pack_idx = idx

    if not has_load_ann:
        raise ValueError('The test pipeline must contain LoadAnnotations.')
    if not has_load_text:
        if pack_idx is None:
            raise ValueError('The test pipeline must contain PackDetInputs.')
        pipeline.insert(pack_idx, dict(type='LoadTextAnnotations'))
        pack_idx += 1

    if pack_idx is None:
        raise ValueError('The test pipeline must contain PackDetInputs.')

    meta_keys = list(pipeline[pack_idx].get(
        'meta_keys',
        ('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')))
    extra_keys = [
        'text', 'custom_entities', 'tokens_positive', 'dataset_mode',
        'query_id', 'qid', 'image_id', 'source', 'split', 'scene_family',
        'query', 'query_type', 'query_bucket', 'program_type',
    ]
    for key in extra_keys:
        if key not in meta_keys:
            meta_keys.append(key)
    pipeline[pack_idx]['meta_keys'] = tuple(meta_keys)
    return pipeline


def build_runner(cfg: Config):
    if 'runner_type' not in cfg:
        return Runner.from_cfg(cfg)
    return RUNNERS.build(cfg)


def run_official_eval(eval_script: Path, queries_jsonl: Path,
                      predictions_jsonl: Path, out_dir: Path) -> None:
    cmd = [
        sys.executable,
        str(eval_script),
        '--queries-jsonl',
        str(queries_jsonl),
        '--predictions-jsonl',
        str(predictions_jsonl),
        '--out-root',
        str(out_dir),
        '--overwrite',
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    setup_cache_size_limit_of_dynamo()

    queries_jsonl = args.queries_jsonl.resolve()
    benchmark_root = args.benchmark_root.resolve()
    eval_script = args.eval_script.resolve()

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = Path('./work_dirs') / f'{Path(args.config).stem}_agrovg_t1' / queries_jsonl.stem
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    odvg_jsonl = args.odvg_jsonl or (out_dir / f'{queries_jsonl.stem}.odvg.jsonl')
    predictions_jsonl = args.predictions_jsonl or (
        out_dir / f'{queries_jsonl.stem}.predictions.jsonl')
    official_eval_dir = out_dir / 'official_eval'

    protected_paths = [odvg_jsonl, predictions_jsonl, official_eval_dir / 'summary.json']
    if not args.overwrite:
        existing = [str(path) for path in protected_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f'Refusing to overwrite existing outputs: {existing}. '
                'Use --overwrite to replace them.')

    summary = convert_queries_to_odvg(queries_jsonl, odvg_jsonl)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    cfg.load_from = args.checkpoint
    cfg.work_dir = str((args.work_dir or (out_dir / 'runner')).resolve())

    test_dataloader = copy.deepcopy(cfg.test_dataloader)
    dataset_cfg = unwrap_dataset_cfg(test_dataloader['dataset'])
    dataset_cfg['type'] = 'ODVGDataset'
    dataset_cfg['data_root'] = str(benchmark_root)
    dataset_cfg['ann_file'] = str(odvg_jsonl)
    dataset_cfg['data_prefix'] = dict(img='')
    dataset_cfg['test_mode'] = True
    dataset_cfg['return_classes'] = True
    dataset_cfg['pipeline'] = ensure_test_pipeline(dataset_cfg['pipeline'])
    dataset_cfg.pop('filter_cfg', None)

    test_dataloader['batch_size'] = 1
    test_dataloader['num_workers'] = int(args.num_workers)
    test_dataloader['persistent_workers'] = False
    test_dataloader['drop_last'] = False
    cfg.test_dataloader = test_dataloader

    cfg.test_evaluator = dict(
        type='DumpAgroVGT1Results',
        outfile_path=str(predictions_jsonl),
        score_thr=args.score_thr,
        nms_thr=args.nms_thr,
        max_per_query=args.max_per_query,
    )

    runner = build_runner(cfg)
    runner.test()

    if not args.skip_official_eval:
        run_official_eval(
            eval_script=eval_script,
            queries_jsonl=queries_jsonl,
            predictions_jsonl=predictions_jsonl,
            out_dir=official_eval_dir)
        print(f'[DONE] Official AgroVG T1 evaluation saved to {official_eval_dir}')
    else:
        print('[DONE] Prediction dump finished; official evaluation was skipped.')

    print(f'  converted test set: {odvg_jsonl}')
    print(f'  dumped predictions: {predictions_jsonl}')


if __name__ == '__main__':
    main()
