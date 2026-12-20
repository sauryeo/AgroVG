# Evaluation protocol

Use the [quick start](../README.md#score-your-model) to score a new model. Each JSONL record identifies one query. Use the development split for configuration choices and the test split for final comparisons.

## T1 · Bounding-box grounding

Use `xyxy` boxes with explicit units. The scorer accepts `pixel`, `norm1` (0–1) or `norm1000` (0–1,000). For a new model, convert to original-image pixels before scoring whenever possible.

At each IoU threshold, the scorer finds the maximum number of one-to-one matches between predicted and target boxes. Per-query Set-F1 is twice the number of matches divided by the sum of the predicted and target counts. Two empty sets score 1. One empty set scores 0.

| Column | Aggregation on the test split |
| --- | --- |
| All@.5, All@.75 | Mean Set-F1 across 1,288 queries at IoU ≥ 0.50 and ≥ 0.75 |
| Fam@.5 | Unweighted mean of the six `scene_family` means, including absent queries |
| S-Acc | Fraction of single-target queries with exactly one prediction and one match at 0.50 |
| M-F1 | Mean Set-F1 on multi-target queries at 0.50 |
| E-Acc | Fraction of the 199 absent queries with an empty predicted set |

The always-empty predictor scores 199/1,288 = 0.1545 on both overall columns. The 1,089 positive queries contribute zero to this baseline.

**Coordinates in the paper runs.** InternVL3.5-8B retains valid fractional unit-range responses. This corrects the extra division by 1,000 in two responses and changes All@.5 from 0.3963 to 0.3966. InternVL3.5-38B passes its raw response to the scorer for automatic coordinate inference, as in the original run. Qwen retains its primary coordinate handling. The appendix's alternative unit assumptions are separate sensitivity analyses.

## T2 · Query-level mask grounding

For each query, select pixels in its instance map whose IDs belong to `target_instance_local_ids`. Compare the union of these pixels with the model's single foreground mask. Separate instances and their count are outside this score.

Save predictions at the original resolution. By default the scorer converts images to grayscale, resizes mismatched masks by nearest neighbor and treats values above zero as foreground. To retain PNGs when running the provided inference scripts, use `--keep-pred-masks`.

| Column | Aggregation on the test split |
| --- | --- |
| All-mIoU | Mean query IoU across 603 positive queries |
| Fam-mIoU | Unweighted mean of positive-query mIoU by `meta.target_family` |
| cIoU | Sum of intersections divided by sum of unions over positives |
| IoU@.50, IoU@.75 | Fractions of positives with IoU ≥ 0.50 and ≥ 0.75 |
| E-Acc | Fraction of the 106 absent queries with zero predicted pixels |

The dataset groups crop and weed into one of three scene families. The T2 family average uses four target labels, counting crop and weed separately alongside fruit and disease. For the paper's All-mIoU, use `paper_metrics["All-mIoU"]` or `positive["mIoU"]`. The legacy `overall["mIoU"]` includes target-absent queries.

## Output checks

Each scorer writes `summary.json`, `per_query_results.jsonl`, `missing_predictions.txt` and `parse_warnings.json`. Use a unique ID per prediction. The T1 quick start rejects duplicate IDs. The T2 scorer keeps the last record and reports duplicates under `prediction_index.duplicate_qids`.

A missing record, an unparseable box response or an unavailable mask can lead to an empty spatial prediction. Such cases may receive credit on absent queries. Treat E-Acc as empty-output correctness under the scoring pipeline. Check the warnings and track explicit empty predictions separately from failures.

## Reference results

`verify_tables.py` compares every column in [T1](../tables/t1.csv) and [T2](../tables/t2.csv) with results computed from the optional reference archive. It checks that every model covers the same test query IDs and compares scores rounded to four decimal places.

- T1 references contain post-adapter pixel boxes. The verifier runs the T1 scorer to recompute box matches.
- T2 references contain ground-truth area, predicted area and intersection for each query. The verifier recomputes the scores using the T2 scorer's aggregation functions. With `--check-maps` it independently checks ground-truth areas against the dataset's instance maps. Without that option, only the two query JSONL files are required from the dataset.
- The archived counts cannot reconstruct predicted masks or independently establish each intersection. Florence-2-Large had one missing positive prediction (`test_000087_single`), scored as empty. To evaluate new T2 predictions, run `t2/evaluate_masks.py` on the actual PNG files.
