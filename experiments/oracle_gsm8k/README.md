# GSM8K oracle sentence removal

This folder reproduces the six-condition GSM8K **training-split** oracle comparison for Qwen2.5-Math-1.5B-Instruct and Qwen3-0.6B. It includes the exact 500 originally incorrect answers per model, one annotated span per answer, and all 9,000 scored reference continuations. Model weights are fetched at the revisions in [data/study.json](data/study.json). The folder can be copied and run on its own.

## Reproduce the reported table on CPU

Python 3.12 is sufficient for these two commands. They use the included outcomes and require no model downloads.

```bash
python oracle.py verify
python oracle.py table
python oracle.py table --latex
python -m unittest -v test_oracle
```

| Condition | Qwen2.5-Math-1.5B-Instruct | Qwen3-0.6B |
| --- | ---: | ---: |
| Keep, resample | 99.8% | 96.7% |
| Keep + phrase (b) | 88.4% | 85.1% |
| Keep + phrase (c) | 92.8% | 83.2% |
| Delete only | 99.4% | 90.2% |
| Delete + phrase (b) | 83.2% | 75.7% |
| Delete + phrase (c) | 87.0% | 77.2% |

Values are percentages of **incorrect continuations**. Qwen2.5 uses one greedy continuation per answer. Qwen3 uses two sampled continuations per answer with temperature 0.6, top-p 0.95, top-k 20, and min-p 0. Seeds are matched across conditions within each draw.

## Generate fresh continuations

The reference runs used Python 3.12, Linux x86-64, vLLM with CUDA 13.0, and one 16 GB NVIDIA RTX A4000 per shard. Use a CUDA-compatible NVIDIA driver. The pinned Python dependencies are in [requirements.txt](requirements.txt). See the [vLLM GPU setup](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) for CUDA wheel and driver details.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Decode and rescore all recorded answers on CPU. Downloads tokenizer files only.
python oracle.py verify --rescore

# Generate two cases for each model and both Qwen3 stages.
python oracle.py run --model qwen25 --shard 0 --limit 2
python oracle.py run --model qwen3 --shard 0 --limit 2
python oracle.py run --model qwen3 --stage keep-check --shard 0 --limit 2
```

Run the full experiment with the commands below. Each invocation uses one GPU and writes a separate shard. To parallelize, launch independent commands with one visible GPU per process. Completed shards are reused when the same command is run again. Use a new --output directory to run again from scratch. Smoke outputs live separately from full runs.

```bash
for shard in {0..9}; do
  python oracle.py run --model qwen25 --shard "$shard"
done
for shard in {0..19}; do
  python oracle.py run --model qwen3 --shard "$shard"
done
for shard in {0..3}; do
  python oracle.py run --model qwen3 --stage keep-check --shard "$shard"
done
python oracle.py table --results runs
```

The original shard sizes, condition order, and separate Qwen3 phrase-(c) keep stage are preserved. Each case keeps the same remaining continuation budget across conditions, based on the longest branch prefix under the 2,048-token response cap and the 4,096-token context. The runs use BF16 and EOS stopping. The pinned inputs and seeds allow a direct replay. GPU kernels and batching can change generated tokens across environments, so use the recorded outcomes to recover the exact published table.

## Annotations and scoring

The inputs are the selected failures from the official GSM8K train split. Annotations mark a false arithmetic equality, a wrong numeric conclusion, or the start of an unrelated worked example. The Qwen2.5 cohort also includes 20 manually reviewed reasoning errors. Case selection prioritized reasoning spans where available. The annotations locate a specific error and can occur after an earlier reasoning mistake.

The keep arms retain the prompt and all generated tokens through the marked sentence. The delete arms retain the prompt and the generated tokens before the marked sentence. Each arm then resumes generation, optionally appending one of these phrases with two line breaks on each side.

- Phrase (b) is “Wait, that step was wrong. Let me reconsider.”
- Phrase (c) is “Let me check that step again.”

The runner prefills the resulting prefix to rebuild its cache. The model generates a fresh suffix after this one intervention. Later mistakes in that suffix are left alone.

Each compressed cohort JSONL record contains the GSM8K train row ID, question and reference solution, original answer text and token IDs, prompt token IDs, and the annotated sentence. Start and end are zero-based offsets into the original answer token IDs, with an exclusive end. The record also gives the annotation kind, reasoning stage, and rationale. The rows are ordered by the frozen cohort order used to index the shards.

The reference JSONL files store the fresh suffix token IDs, extracted answer, correctness, matched draw seed, remaining token budget, and cap flag for each intervention. Reconstruct a full answer by prepending the corresponding branch prefix. The standalone scorer reproduces GSM8K flexible extraction and normalized exact match from [the pinned harness task](https://github.com/EleutherAI/lm-evaluation-harness/blob/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/gsm8k/gsm8k-cot.yaml). For Qwen3 it requires a closing thinking marker and scores the visible response after thinking. The CPU rescore checks the extracted answer and correctness against every recorded continuation.

Inspect a labeled answer without loading a tokenizer.

```bash
python - <<'PY'
import gzip
import json

with gzip.open("data/qwen25.jsonl.gz", "rt", encoding="utf-8") as stream:
    row = json.loads(next(stream))
print(row["original_text"])
print("Marked sentence", repr(row["removed_text"]))
print("Annotation", row["kind"], row["mistake"])
PY
```

The GSM8K redistribution notice is in [DATA_LICENSE](DATA_LICENSE).
