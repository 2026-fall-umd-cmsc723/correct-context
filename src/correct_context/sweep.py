"""Eviction sweep: one model, one problem set, many (policy, budget) settings.

Everything is paired: every setting sees the same problems, the same prompt and
greedy decoding, so any difference from the baseline row is caused by eviction.

Output directory (deterministic name, so rerunning the same command resumes):
    baseline.jsonl            full-cache run
    <policy>-<size>.jsonl     one file per setting, one JSON line per problem
    summary.json / .csv       one row per setting
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from .data import load_problems
from .evaluate import evaluate_problems, summarize_records
from .eviction import Eviction
from .models import get_spec, load_model, stop_token_ids


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided McNemar (sign) test on the problems whose correctness changed."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize_setting(name: str, describe: Dict[str, Any], records: List[Dict[str, Any]],
                      baseline: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"name": name, "policy": describe.get("policy", "none"),
                           "budget": describe.get("budget"), "ratio": describe.get("ratio"),
                           "layers": describe.get("layers"), **summarize_records(records)}
    correct = sum(r["correct"] for r in records)
    row["acc_ci95"] = [round(x, 4) for x in wilson(correct, len(records))]
    kept = [r["intervention_info"]["eviction"] for r in records if r["intervention_info"].get("eviction")]
    if kept:
        # Fraction of generated-token cache entries still held at the end of generation.
        row["mean_final_kept_frac"] = sum(
            (e["final_kept"] - e["prompt_len"]) / max(1, e["final_kept"] - e["prompt_len"] + e["evicted"])
            for e in kept) / len(kept)
        row["mean_evicted"] = sum(e["evicted"] for e in kept) / len(kept)
    if baseline is not None:
        wins = sum(not b["correct"] and r["correct"] for b, r in zip(baseline, records))
        losses = sum(b["correct"] and not r["correct"] for b, r in zip(baseline, records))
        row.update(wins_vs_baseline=wins, losses_vs_baseline=losses, mcnemar_p=round(mcnemar_p(wins, losses), 4))
    return row


def run_sweep(
    model_key: str,
    dataset: str = "gsm8k",
    split: str = "test",
    n: Optional[int] = 100,
    policies: Sequence[str] = ("oldest", "random", "keynorm"),
    budgets: Sequence[int] = (32, 64, 128, 256),
    ratios: Sequence[float] = (),
    layers: Optional[List[int]] = None,
    mode: str = "drop",
    recent: Optional[int] = None,
    recent_frac: Optional[float] = None,
    max_new_tokens: int = 1024,
    seed: int = 0,
    prompt_style: str = "user",
    out_root: str = "runs",
    out_dir: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    dtype: Optional[str] = None,
    model: Any = None,
    tokenizer: Any = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    spec = get_spec(model_key)
    problems = load_problems(dataset, split=split, n=n, seed=seed)
    # Attention weights only exist with the eager implementation. Use it for *every* row of a sweep
    # that includes the attention policy, so the baseline is computed with the same kernels.
    if "attention" in policies and attn_implementation is None:
        attn_implementation = "eager"
    if model is None:
        # Eager attention in bfloat16 is numerically broken on MPS (baseline accuracy collapses), so
        # eager sweeps load the weights in float32.
        # bfloat16 with the default kernels also loses accuracy on MPS (135/200 vs 176/200 in float32 on
        # GSM8K), so pass dtype="float32" for any result that will be reported.
        torch_dtype = getattr(torch, dtype) if dtype else (
            torch.float32 if attn_implementation == "eager" else None)
        model, tokenizer = load_model(spec, dtype=torch_dtype, attn_implementation=attn_implementation)
    stops = stop_token_ids(model, tokenizer)

    layer_tag = "" if layers is None else f"_L{layers[0]}-{layers[-1]}"
    # A protected recent window changes the result, so it gets its own directory and setting names.
    if recent_frac is not None:
        layer_tag += f"_rf{recent_frac:g}"
    elif recent is not None:
        layer_tag += f"_rw{recent}"
    if dtype is not None and not (dtype == "float32" and attn_implementation == "eager"):
        layer_tag += f"_{dtype}"  # eager already implies float32, so it keeps its existing directory
    run_dir = Path(out_dir) if out_dir else Path(out_root) / (
        f"evict_{spec.key}_{dataset}-{split}_n{len(problems)}_s{seed}_{prompt_style}"
        f"_{attn_implementation or 'default'}{layer_tag}")
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"model": spec.key, "hf_id": spec.hf_id, "dataset": dataset, "split": split,
              "n": len(problems), "seed": seed, "max_new_tokens": max_new_tokens,
              "prompt_style": prompt_style, "attn_implementation": attn_implementation,
              "policies": list(policies), "budgets": list(budgets), "ratios": list(ratios),
              "layers": layers, "mode": mode, "recent": recent, "recent_frac": recent_frac,
              "dtype": str(next(model.parameters()).dtype)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    def go(name: str, intervention: Any) -> List[Dict[str, Any]]:
        if verbose:
            print(f"== {name}", flush=True)
        return evaluate_problems(model, tokenizer, spec, problems, stops, run_dir / f"{name}.jsonl",
                                 max_new_tokens, intervention, prompt_style, verbose)

    baseline = go("baseline", None)
    rows = [summarize_setting("baseline", {}, baseline, None)]
    settings = [dict(budget=b) for b in budgets] + [dict(ratio=r) for r in ratios]
    for policy in policies:
        for size in settings:
            window = recent
            if recent_frac is not None and "budget" in size:
                window = int(size["budget"] * recent_frac)
            intervention = Eviction(policy, layers=layers, mode=mode, recent=window, seed=seed, **size)
            if window is not None:
                intervention.name += f"-rw{window}"
            records = go(intervention.name, intervention)
            rows.append(summarize_setting(intervention.name, intervention.describe(), records, baseline))
            write_summary(run_dir, config, rows)
    write_summary(run_dir, config, rows)
    return {"run_dir": str(run_dir), "config": config, "rows": rows}


def write_summary(run_dir: Path, config: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    (run_dir / "summary.json").write_text(json.dumps({"config": config, "rows": rows}, indent=2))
    columns: List[str] = []
    for row in rows:
        columns.extend(k for k in row if k not in columns)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: List[Dict[str, Any]]) -> str:
    head = f"{'setting':24s} {'acc':>6s} {'95% CI':>15s} {'win':>4s} {'loss':>4s} {'p':>6s} {'tokens':>7s} {'trunc':>6s} {'loop':>6s} {'kept':>6s}"
    lines = [head, "-" * len(head)]
    for r in rows:
        ci = f"[{r['acc_ci95'][0]:.2f},{r['acc_ci95'][1]:.2f}]"
        kept = r.get("mean_final_kept_frac")
        lines.append(
            f"{r['name']:24s} {r['accuracy']:6.3f} {ci:>15s} {str(r.get('wins_vs_baseline', '')):>4s} "
            f"{str(r.get('losses_vs_baseline', '')):>4s} {str(r.get('mcnemar_p', '')):>6s} "
            f"{r['mean_tokens']:7.0f} {r['truncated_rate']:6.3f} {r['end_loop_rate']:6.3f} "
            f"{'' if kept is None else f'{kept:6.2f}':>6s}")
    return "\n".join(lines)
