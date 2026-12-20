# AgroVG Data Layout

The code expects the released dataset to be downloaded separately and referenced
through command-line paths.

```text
<DATASET_ROOT>/
  README.md
  LICENSE
  CITATION.cff
  source_licenses.json
  t1/
    images/
    queries/
      queries_dev.jsonl
      queries_test.jsonl
  t2/
    images/
    instance_maps/
    queries/
      queries_dev.jsonl
      queries_test.jsonl
```

T1 queries contain referring expressions and target boxes. T2 queries contain
the same query-level identifiers plus `target_instance_local_ids`, which are
resolved against the corresponding PNG in `instance_maps/`.

All paths inside query JSONL files should be relative to the task root (`t1/` or
`t2/`) rather than absolute local filesystem paths.
