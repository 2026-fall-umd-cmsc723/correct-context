#!/bin/zsh
# Rerun the eviction grid in float32 (eager attention), in the same folder as the attention run so
# every policy shares one baseline. Safe to rerun: finished settings are skipped.
#   scripts/rerun_float32.sh [pid-to-wait-for]
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # model and dataset are cached; no network needed
COMMON=(--model qwen2.5-math-1.5b --dataset gsm8k -n 200 --attn eager)
EAGER=runs/evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_eager
mkdir -p runs/logs

if [[ -n "$1" ]]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi

# 1. sliding window (most informative), 2. recent-window follow-up, 3. plain keynorm/random
uv run correct-context evict $COMMON --policies oldest --budgets 16,32,64,128,256 \
  > runs/logs/f32-oldest.log 2>&1
mkdir -p ${EAGER}_rf0.5 && cp -n $EAGER/baseline.jsonl ${EAGER}_rf0.5/
uv run correct-context evict $COMMON --policies keynorm,random --budgets 32,64,128,256 --recent-frac 0.5 \
  > runs/logs/f32-window.log 2>&1
uv run correct-context evict $COMMON --policies keynorm,random --budgets 256,128,64,32,16 \
  > runs/logs/f32-keynorm-random.log 2>&1
