# T1 MMDetection Grounding

This directory contains the MMDetection-based T1 grounding runner and the
GroundingDINO configuration used for AgroVG. It is kept separate from the
generic MLLM T1 runner in `../mllm`.

The full MMDetection source tree is not vendored. Install MMDetection from the
official OpenMMLab project, then run the AgroVG wrappers in this directory. The
local `agrovg_mmdet` package only registers the custom metric used to dump
query-level T1 predictions before official AgroVG scoring.

The public AgroVG dataset layout expected by these scripts is:

```text
<DATASET_ROOT>/t1/
  images/
  queries/
    queries_dev.jsonl
    queries_test.jsonl
```

Example OWLv2 T1 evaluation:

```bash
python t1/mmdet_grounding/tools/eval_agrovg_t1_owlv2.py \
  --queries-jsonl <DATASET_ROOT>/t1/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t1 \
  --model-path <MODEL_ROOT>/owlv2 \
  --out-dir outputs/t1/owlv2/test \
  --device cuda:0 \
  --overwrite
```

Example Florence-2 T1 evaluation:

```bash
python t1/mmdet_grounding/tools/eval_agrovg_t1_florence2.py \
  --queries-jsonl <DATASET_ROOT>/t1/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t1 \
  --model-path <MODEL_ROOT>/florence2 \
  --out-dir outputs/t1/florence2/test \
  --device cuda:0 \
  --overwrite
```

For GroundingDINO fine-tuning, first convert AgroVG queries into ODVG format and
place them under `data/odvg/annotations/`, or set `AGROVG_ODVG_ROOT` to the
converted ODVG root. The pretrained GroundingDINO checkpoint is not included in
this repository; set `GROUNDING_DINO_PRETRAIN` to the local checkpoint path.

Example GroundingDINO evaluation:

```bash
python t1/mmdet_grounding/tools/eval_agrovg_t1.py \
  t1/mmdet_grounding/configs/mm_grounding_dino/custom/grounding_dino_swin-t_finetune_4xb4_12e_ags_rec.py \
  <CHECKPOINT>.pth \
  --queries-jsonl <DATASET_ROOT>/t1/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t1 \
  --out-dir outputs/t1/groundingdino/test \
  --overwrite
```
