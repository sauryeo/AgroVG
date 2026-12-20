# AgroVG Data Tools

This directory contains the scripts used to normalize source datasets, build
T1/T2 source pools, audit candidate images, sample final splits, and generate
query files.

The scripts are organized by task:

```text
data_tools/
  t1_tools/
    normalized/       # source-specific T1 normalization
    process/          # T1 merge -> audit -> sample -> final split -> queries
  t2_tools/
    normalized/       # source-specific T2 normalization
    process/          # T2 merge -> audit -> review pool -> final split -> queries
```

Recommended local working layout:

```text
data/raw/             # downloaded source datasets
data/normalized/t1/   # normalized T1 sources
data/normalized/t2/   # normalized T2 sources
data/work/            # generated source pools, audits, splits, and queries
```

These directories are intentionally ignored by git. Pass explicit paths to each
script when your local layout differs.

## T1 Pipeline

1. Run the source-specific converters in `t1_tools/normalized/`.
2. Merge normalized sources:
   `python data_tools/t1_tools/process/01_merge_t1_source.py`
3. Build the image audit table:
   `python data_tools/t1_tools/process/02_build_t1_audit_table.py`
4. Sample the candidate benchmark pool:
   `python data_tools/t1_tools/process/03_sample_t1_benchmark.py`
5. Build the final split:
   `python data_tools/t1_tools/process/04_build_t1_final_split.py`
6. Generate query JSONL files:
   `python data_tools/t1_tools/process/05_generate_t1_queries.py`

## T2 Pipeline

1. Build derived instance masks where needed using scripts in `t2_tools/`.
2. Run the source-specific converters in `t2_tools/normalized/`.
3. Merge normalized T2 sources:
   `python data_tools/t2_tools/process/01_merge_t2_sources.py`
4. Build the image audit table:
   `python data_tools/t2_tools/process/02_build_t2_audit_table.py`
5. Sample the visual review pool:
   `python data_tools/t2_tools/process/03_sample_t2_review_pool.py`
6. Build the final split:
   `python data_tools/t2_tools/process/04_build_t2_final_split.py`
7. Generate query JSONL files:
   `python data_tools/t2_tools/process/05_generate_t2_queries.py`

Review visualizations are optional reproducibility aids and are not part of the
released benchmark payload.
