# AgroVG T1 MLLM Evaluation

This directory contains the generic T1 prediction runner and the official T1
box scorer.

For GPT API inference, create `t1/mllm/.env`. `config.py` loads this file
automatically, independent of the current working directory. Existing process
environment variables take priority over file entries with the same name.

```dotenv
OPENAI_API_KEY=your_api_key_here
AGROVG_OPENAI_BASE_URL=https://api.openai.com/v1
AGROVG_OPENAI_API_KEY_GPT4O=
AGROVG_OPENAI_API_KEY_GPT54=
AGROVG_OPENAI_TIMEOUT=180
```

Leave model-specific keys empty to use `OPENAI_API_KEY`; a nonempty
model-specific key takes priority. Select the model with `--model GPT-5.4`
or `--model GPT-4o`. `models/mapping.py` reads
`AGROVG_OPENAI_MODEL_GPT54` for the GPT-5.4 API model ID (default `gpt-5.4`).
`AGROVG_OPENAI_MODEL_GPT5` applies only to GPT-5.
The `.env` file is already excluded by the repository's `.gitignore`.

Evaluate an existing prediction file:

```bash
python t1/mllm/evaluate_grounding_predictions.py \
  --queries-jsonl <DATASET_ROOT>/t1/queries/queries_test.jsonl \
  --benchmark-root <DATASET_ROOT>/t1 \
  --predictions-jsonl outputs/t1/<MODEL_NAME>/predictions_test.jsonl \
  --out-root outputs/t1/<MODEL_NAME>/eval \
  --overwrite
```

Run an MLLM baseline:

```bash
python t1/mllm/eval.py \
  --model <MODEL_NAME> \
  --query-path <DATASET_ROOT>/t1/queries/queries_test.jsonl \
  --image-root <DATASET_ROOT>/t1 \
  --output-dir outputs/t1
```

For a full test run, the runner writes `outputs/t1/<MODEL_NAME>/predictions_test.jsonl`.
Use a fresh directory for each set of model settings. The runner otherwise resumes from previous records.

The reference InternVL3.5-8B adapter preserves valid fractional unit-interval responses.
InternVL3.5-38B sends raw text to the scorer with `coord_system="auto"` to reproduce
the primary evaluation. See the [evaluation guide](../../docs/evaluation.md).

External model runtimes are not vendored. For DeepSeek-VL2, clone the official
repository outside this repo and set:

```bash
export DEEPSEEK_VL2_REPO=<EXTERNAL_REPOS>/DeepSeek-VL2
```
