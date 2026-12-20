# AgroVG

**A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding**

🎉 **Accepted at ICLR 2027** · The Fifteenth International Conference on Learning Representations

[Project page](https://sauryeo.github.io/AgroVG/) · [Paper](https://arxiv.org/abs/2605.22034) · [Dataset](https://huggingface.co/datasets/sauryrs/AgroVG) · [BibTeX](AgroVG.bib) · [Evaluation protocol](docs/evaluation.md)

AgroVG evaluates whether a model can locate every agricultural target requested by a query and return an empty prediction when none matches. It contains 10,071 image–query pairs from ten datasets. Both tasks cover single-target, multi-target and target-absent queries.

| Task | Target families | Dev | Test | Paper scores |
| --- | ---: | ---: | ---: | --- |
| T1 · Bounding-box grounding | 6 | 5,238 | 1,288 | [13 configurations](tables/t1.csv) |
| T2 · Query-level mask grounding | 3 | 2,836 | 709 | [13 configurations](tables/t2.csv) |

## Score your model

Run the commands below from the repository root with Python 3.10 or newer. Scoring runs on CPU. Place the [dataset](https://huggingface.co/datasets/sauryrs/AgroVG) under `data/AgroVG/` following the [data layout](docs/data_layout.md). The scorers read the query files and, for T2, the instance maps. RGB images are needed for inference.

```bash
python -m pip install -r requirements-eval.txt
```

### T1 · Bounding boxes

Write one JSON object per query to `outputs/t1/predictions.jsonl`. Use original-image pixels and `[x1,y1,x2,y2]` coordinates. An empty prediction has `"boxes":[]`. This example illustrates the file format.

```json
{"query_id":"test_T1_000001","coord_system":"pixel","box_format":"xyxy","boxes":[[42,435,270,648]]}
```

```bash
python t1/mllm/evaluate_grounding_predictions.py --benchmark-root data/AgroVG/t1 --split test --predictions-jsonl outputs/t1/predictions.jsonl --out-root outputs/t1/eval --duplicate-policy error
```

### T2 · Foreground masks

Write one JSON object per query to `outputs/t2/predictions.jsonl`. Save one grayscale PNG per query under `outputs/t2/pred_masks/`. Use 255 for the union of selected regions and 0 for background. Save an all-zero PNG for an empty prediction.

```json
{"query_id":"test_000001_single","mask_path":"pred_masks/test_000001_single.png"}
```

```bash
python t2/evaluate_masks.py --benchmark-root data/AgroVG/t2 --queries-jsonl data/AgroVG/t2/queries/queries_test.jsonl --predictions-jsonl outputs/t2/predictions.jsonl --prediction-root outputs/t2 --out-dir outputs/t2/eval
```

### Read your results

Use `paper_metrics` in `summary.json` for comparison with the paper. T1 overall Set-F1 includes target-absent queries. T2 overlap scores use the 603 positive queries. Both tasks report empty-output accuracy separately.

Check `missing_predictions.txt`, `parse_warnings.json` and duplicate IDs before reporting scores. Use `per_query_results.jsonl` to investigate individual predictions. Use a new output directory for each run.

## Verify the published tables

Extract the optional `AgroVG-reference-ICLR2027.zip` at the repository root, creating `reference/t1/` and `reference/t2/`.

```bash
python verify_tables.py --dataset data/AgroVG --reference reference --check-maps
```

This checks 156 entries at four decimal places. T1 is rescored from predicted boxes. T2 scores are recomputed from archived areas and intersections. The original T2 prediction PNGs were discarded after evaluation. See [what can be verified](docs/evaluation.md#reference-results).

## Inference and dataset construction

- [T1 vision-language models](t1/mllm/README.md) and [detection baselines](t1/mmdet_grounding/README.md)
- [T2 mask runners](t2/README.md) and [model-specific setup](t2/segmllm/README.md)
- [Source normalization and query generation](data_tools/README.md)

Inference dependencies vary by model. Use the individual runner guides for checkpoints and external repositories. Keep API keys in local environment variables. Run the CPU tests with `python -m unittest discover -s tests`.

## Citation

If you use AgroVG in your research, please cite our paper.

```bibtex
@inproceedings{li2027agrovg,
  title     = {{AgroVG}: A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding},
  author    = {Li, Haocheng and Zheng, Juepeng and Yang, Zenghao and Du, Kaiqi and
               Xiao, Guilong and Pu, Gengmeng and Fu, Haohuan and Huang, Jianxi},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027}
}
```

## Licenses

The [MIT license](LICENSE) covers the original AgroVG code. Third-party code retains its own terms, including the [MMDetection license](t1/mmdet_grounding/LICENSE). See the dataset distribution for source-specific data terms.
