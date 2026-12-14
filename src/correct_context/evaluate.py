"""Run a benchmark, grade it, and write per-problem traces + a summary.

Per-problem records include the full completion, so baseline runs on a *train*
split double as the source of the model's own D+/D- reasoning traces.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from .data import Problem, load_problems
from .generate import Intervention, generate
from .grading import extract_answer, is_correct
from .metrics import collapse_metrics, end_loop, repeated_32gram
from .models import ModelSpec, build_prompt, get_spec, load_model, stop_token_ids


def evaluate_problems(
    model: Any,
    tokenizer: Any,
    spec: ModelSpec,
    problems: List[Problem],
    stops: List[int],
    records_path: Path,
    max_new_tokens: int = 512,
    intervention: Optional[Intervention] = None,
    prompt_style: str = "user",
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Generate + grade every problem, appending one JSON line per problem to ``records_path``.

    Resumable: problems already present in ``records_path`` (matched by id, in order) are not rerun.
    """
    intervention = intervention or Intervention()
    records: List[Dict[str, Any]] = []
    if records_path.exists():
        with open(records_path) as f:
            records = [json.loads(line) for line in f if line.strip()]
        if [r["id"] for r in records] != [p.id for p in problems[: len(records)]]:
            raise ValueError(f"{records_path} holds results for different problems; use a fresh output dir")
        if records and verbose:
            print(f"  resuming {records_path.name}: {len(records)}/{len(problems)} already done", flush=True)
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with open(records_path, "a") as f:
        for i, prob in enumerate(problems):
            if i < len(records):
                continue
            prompt = build_prompt(spec, tokenizer, prob.question, style=prompt_style)
            res = generate(model, tokenizer, prompt, stops, max_new_tokens, intervention)
            pred = extract_answer(res.text)
            correct = is_correct(pred, prob.answer)
            rec = {
                **asdict(prob),
                "completion": res.text,
                "predicted": pred,
                "correct": correct,
                "num_tokens": res.num_tokens,
                "finish_reason": res.finish_reason,
                "seconds": round(res.seconds, 2),
                **collapse_metrics(res.token_ids, res.finish_reason, pred is not None),
                "end_loop": float(end_loop(res.token_ids)),
                "repeated_32gram": float(repeated_32gram(res.token_ids)),
                "intervention_info": res.info,
            }
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if verbose:
                acc = mean(r["correct"] for r in records)
                print(
                    f"  [{i + 1}/{len(problems)}] {'✓' if correct else '✗'} pred={pred!r} gold={prob.answer!r} "
                    f"tok={res.num_tokens} {res.seconds:.1f}s | running acc={acc:.3f}",
                    flush=True,
                )
    return records


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n": len(records),
        "accuracy": mean(r["correct"] for r in records),
        "mean_tokens": mean(r["num_tokens"] for r in records),
        "truncated_rate": mean(r["truncated"] for r in records),
        "no_answer_rate": mean(r["no_answer"] for r in records),
        "looping_rate": mean(r["looping"] for r in records),
        "end_loop_rate": mean(r.get("end_loop", 0.0) for r in records),
        "repeated_32gram_rate": mean(r.get("repeated_32gram", 0.0) for r in records),
        "mean_rep4": mean(r["rep4"] for r in records),
        "tokens_per_sec": sum(r["num_tokens"] for r in records) / max(1e-9, sum(r["seconds"] for r in records)),
    }


def run_eval(
    model_key: str,
    dataset: str,
    split: str = "test",
    n: Optional[int] = 50,
    max_new_tokens: int = 512,
    seed: int = 0,
    out_root: str = "runs",
    intervention: Optional[Intervention] = None,
    prompt_style: str = "user",
    verbose: bool = True,
) -> Dict[str, Any]:
    intervention = intervention or Intervention()
    spec = get_spec(model_key)
    problems = load_problems(dataset, split=split, n=n, seed=seed)
    model, tokenizer = load_model(spec)
    stops = stop_token_ids(model, tokenizer)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_root) / f"{stamp}_{spec.key}_{dataset}-{split}_{intervention.name}"
    records = evaluate_problems(model, tokenizer, spec, problems, stops, run_dir / "records.jsonl",
                                max_new_tokens, intervention, prompt_style, verbose)
    summary = {
        "model": spec.key, "hf_id": spec.hf_id, "dataset": dataset, "split": split, "seed": seed,
        "max_new_tokens": max_new_tokens, "prompt_style": prompt_style,
        "intervention": intervention.describe(),
        **summarize_records(records),
        "run_dir": str(run_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
