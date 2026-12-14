# KV-cache eviction experiment

## The question
While a small model reasons through a math problem, its KV cache grows by one entry per layer per
generated token. If we cap how many of those generated entries it may keep, how far can we cut
before accuracy drops, and does it matter *which* entries we keep?

## Design
- **Independent variables.** Policy (which entries are evicted) x budget (how many generated
  entries survive). Optionally: which layers evict (`--layers`), which model, which dataset.
- **Held fixed.** Problems (seeded sample), prompt, greedy decoding, token cap. The prompt is never
  evicted. Every setting runs on the same problems, so comparisons are paired.
- **Dependent variables.** Accuracy (primary); completion length, truncation rate, loop rate
  (secondary: does eviction make the model ramble or loop?).
- **Controls.** `baseline` = full cache. `random` = the control every informed policy has to beat;
  if `keynorm` or `attention` only matches `random`, the score carries no information.

| Policy | Keeps | Source |
|---|---|---|
| `oldest` | the most recent entries (sliding window) | naive baseline |
| `random` | a random subset | control |
| `keynorm` | entries whose keys have small L2 norm | Devoto et al. 2024 |
| `attention` | entries with the most accumulated attention, plus a recent window | H2O, Zhang et al. 2023 |

## Run
```bash
uv run pytest -q                       # 21 tests, tiny random model, ~10 s, no download

# 1. smoke test on a real model (~10 min on the Mac)
uv run correct-context evict --model qwen2.5-math-1.5b --dataset gsm8k -n 20 \
    --policies oldest,random --budgets 32,128

# 2. main grid
uv run correct-context evict --model qwen2.5-math-1.5b --dataset gsm8k -n 200 \
    --policies oldest,random,keynorm,attention --budgets 16,32,64,128,256

# 3. layer-wise: evict only in the lower or upper half (28 layers)
uv run correct-context evict --model qwen2.5-math-1.5b --dataset gsm8k -n 200 \
    --policies oldest --budgets 32 --layers 0-13
uv run correct-context evict --model qwen2.5-math-1.5b --dataset gsm8k -n 200 \
    --policies oldest --budgets 32 --layers 14-27
```
Rerunning the same command resumes where it stopped. `--ratios 0.25,0.5` keeps a fraction of the
generated entries instead of a fixed count. `--prompt-style system --dataset math500 -n -1
--max-new-tokens 2048` reproduces the steering team's setup (add `math-verify` with
`uv add math-verify` first so grading matches theirs). Other models: `uv run correct-context models`.

A sweep that includes `attention` runs every row, baseline included, with eager attention so the
rows stay comparable; it is slower. Leave `attention` out for a fast first pass.

## Read the results
`uv run correct-context summarize runs/<dir>` prints one row per setting; the same numbers are in
`summary.csv`, and every completion is in `<setting>.jsonl`.

- `acc` and `95% CI`: Wilson interval. With n=200 it is about +/-6 points, so single-setting
  differences smaller than that are not evidence.
- `win` / `loss` / `p`: problems that flipped wrong->right / right->wrong against the baseline, and
  the exact McNemar test on those flips. This paired test is the right one here and is much more
  sensitive than comparing two confidence intervals.
- `tokens`, `trunc`, `loop`: if these rise as the budget shrinks, eviction is causing collapse, not
  just wrong arithmetic.
- `kept`: fraction of generated entries still in the cache at the end; this is the memory saving.

## What to look for
1. **The knee.** Plot accuracy against budget per policy. Where does each curve leave the baseline?
2. **Policy gap at a fixed budget.** Is `keynorm`/`attention` above `random`? Is `oldest` (pure
   recency) already as good as the informed policies? Despoina's early observation says it may be.
3. **Failure mode.** Read 10 right->wrong completions at the smallest budget. Lost a number from an
   earlier step? Restarted the problem? Looped?
4. **Layers.** Does evicting in lower layers hurt more than in upper layers at the same budget?
5. **Length effect.** Split problems by baseline completion length; short solutions never hit the
   budget, so the effect should concentrate in long ones.

## How it is built
- `generate.py`: manual prefill + greedy decode loop with explicit `position_ids`, so evicted
  entries do not shift the positions of the survivors. Interventions hook in after each token.
- `eviction.py`: the policies and two removal mechanisms. `drop` deletes rows from the cache (real
  memory saving). `mask` hides them with an attention mask and is what allows per-layer eviction.
  A test checks the two give identical outputs.
- `sweep.py`: the grid, resume, statistics, summary files.
