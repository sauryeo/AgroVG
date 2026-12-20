# AgroVG T2 Evaluation

This directory contains the official T2 mask evaluator and task-level model
runners.

```text
t2/
  evaluate_masks.py   # official T2 mask scorer
  run_florence2.py    # Florence-2 referring-expression segmentation runner
  tools/              # T2 model runner entrypoints
  segmllm/            # model-specific implementation modules
```

Evaluate an existing T2 prediction file:

```bash
python t2/evaluate_masks.py \
  --queries-jsonl <DATASET_ROOT>/t2/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t2 \
  --predictions-jsonl outputs/t2/model/test/predictions.jsonl \
  --prediction-root outputs/t2/model/test \
  --out-dir outputs/t2/model/test/eval \
  --overwrite
```

Use `summary.json` → `paper_metrics` for the six T2 columns. Only the 603 positive
test queries enter the overlap metrics. E-Acc uses the 106 target-absent queries.

Pass `--keep-pred-masks` during inference if you want to score the saved masks
again. Temporary mask paths alone cannot reproduce the evaluation.

Run a model-specific T2 baseline from `t2/tools/`, for example:

```bash
python t2/tools/eval_agrovg_t2_lisa.py \
  --lisa-repo <EXTERNAL_REPOS>/LISA \
  --model-path <MODEL_ROOT>/lisa-13b \
  --queries-jsonl <DATASET_ROOT>/t2/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t2 \
  --out-dir outputs/t2/lisa-13b/test \
  --device cuda:0 \
  --keep-pred-masks
```
