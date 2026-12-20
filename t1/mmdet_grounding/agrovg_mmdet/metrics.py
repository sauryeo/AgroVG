"""Custom MMDetection metrics used by AgroVG."""
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from mmcv.ops import batched_nms
from mmengine.evaluator import BaseMetric
from mmengine.logging import print_log

from mmdet.registry import METRICS


def _get_meta(data_sample: dict, key: str, default=None):
    try:
        return data_sample.get(key, default)
    except Exception:
        pass
    try:
        return data_sample[key]
    except Exception:
        return default


def _to_list_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    return str(val)


@METRICS.register_module()
class DumpAgroVGT1Results(BaseMetric):
    """Dump query-level grounding predictions in AgroVG/MLLM format.

    Each output row follows the permissive schema expected by
    ``MLLM/evaluate_grounding_predictions.py``:

    .. code-block:: json

        {
          "qid": "dev_T1_000001",
          "boxes": [[x1, y1, x2, y2], ...],
          "scores": [0.93, 0.82],
          "coord_system": "pixel",
          "box_format": "xyxy"
        }
    """

    default_prefix: Optional[str] = 'agrovg_t1_dump'

    def __init__(self,
                 outfile_path: str,
                 score_thr: float = 0.05,
                 nms_thr: float = 0.5,
                 max_per_query: int = 30,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.outfile_path = Path(outfile_path)
        self.score_thr = float(score_thr)
        self.nms_thr = float(nms_thr)
        self.max_per_query = int(max_per_query)

    def process(self, data_batch: Any, data_samples: Sequence[dict]) -> None:
        for data_sample in data_samples:
            pred_instances = data_sample['pred_instances']
            bboxes = pred_instances['bboxes'].detach().cpu()
            scores = pred_instances['scores'].detach().cpu()

            keep = scores > self.score_thr
            bboxes = bboxes[keep]
            scores = scores[keep]

            if len(bboxes) > 0:
                # T1 query evaluation is query-level, not phrase-label-level.
                # Use class-agnostic NMS and keep the strongest boxes for the
                # whole query.
                dummy_labels = torch.zeros(len(bboxes), dtype=torch.long)
                det_bboxes, keep = batched_nms(
                    bboxes, scores, dummy_labels,
                    dict(type='nms', iou_threshold=self.nms_thr))
                kept_scores = det_bboxes[:, -1]
                kept_bboxes = det_bboxes[:, :-1]

                if self.max_per_query > 0:
                    kept_bboxes = kept_bboxes[:self.max_per_query]
                    kept_scores = kept_scores[:self.max_per_query]

                boxes_out = [[round(float(v), 2) for v in box]
                             for box in kept_bboxes.tolist()]
                scores_out = [round(float(v), 4) for v in kept_scores.tolist()]
            else:
                boxes_out = []
                scores_out = []

            query_text = _get_meta(data_sample, 'query')
            if query_text is None:
                query_text = _get_meta(data_sample, 'text')

            result = {
                'qid': _to_list_str(
                    _get_meta(data_sample, 'query_id',
                              _get_meta(data_sample, 'qid'))),
                'image_id': _get_meta(data_sample, 'image_id'),
                'query': query_text,
                'query_type': _get_meta(data_sample, 'query_type'),
                'program_type': _get_meta(data_sample, 'program_type'),
                'source': _get_meta(data_sample, 'source'),
                'scene_family': _get_meta(data_sample, 'scene_family'),
                'boxes': boxes_out,
                'scores': scores_out,
                'coord_system': 'pixel',
                'box_format': 'xyxy',
            }
            self.results.append(result)

    def compute_metrics(self, results: list) -> dict:
        self.outfile_path.parent.mkdir(parents=True, exist_ok=True)
        with self.outfile_path.open('w', encoding='utf-8') as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print_log(
            f'AgroVG T1 predictions saved to {self.outfile_path}.',
            logger='current')
        return {}
