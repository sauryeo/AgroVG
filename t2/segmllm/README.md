# T2 Segmentation MLLM Modules

This directory contains model-specific implementation modules used by the T2
runners in `../tools/`. The runners write prediction JSONL files compatible
with `../evaluate_masks.py`:

```json
{"query_id": "...", "mask_path": "pred_masks/example.png"}
```

The public AgroVG dataset layout expected by these scripts is:

```text
<DATASET_ROOT>/t2/
  images/
  instance_maps/
  queries/
    queries_dev.jsonl
    queries_test.jsonl
```

External model repositories and checkpoints are not committed. Download them to
local paths outside this repository, then pass the paths through the
corresponding command-line arguments. See `third_party/README.md` for source
URLs and the expected runner arguments.

Commands below are shown from the repository root.

Example evaluator-only command:

```bash
python t2/evaluate_masks.py \
  --queries-jsonl <DATASET_ROOT>/t2/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t2 \
  --predictions-jsonl outputs/t2/model/test/predictions.jsonl \
  --prediction-root outputs/t2/model/test \
  --out-dir outputs/t2/model/test/eval \
  --overwrite
```

Example LISA runner:

```bash
python t2/tools/eval_agrovg_t2_lisa.py \
  --lisa-repo <EXTERNAL_REPOS>/LISA \
  --model-path weights/lisa-13b \
  --queries-jsonl <DATASET_ROOT>/t2/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t2 \
  --out-dir outputs/t2/lisa-13b/test \
  --device cuda:0 \
  --precision bf16 \
  --overwrite
```

Example GSVA runner:

```bash
python t2/tools/eval_agrovg_t2_gsva.py \
  --gsva-repo <EXTERNAL_REPOS>/GSVA \
  --mllm-model-path weights/llava-llama-2-13b \
  --weight weights/gsva/gsva-llama2-13b-ft-gres.bin \
  --segmentation-model-path weights/sam/sam_vit_h_4b8939.pth \
  --vision-tower weights/clip-vit-large-patch14 \
  --queries-jsonl <DATASET_ROOT>/t2/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t2 \
  --out-dir outputs/t2/gsva-13b/test \
  --force-seg \
  --device cuda:0 \
  --precision bf16 \
  --overwrite
```

Use `--max-queries N` for smoke tests before running the full split.
