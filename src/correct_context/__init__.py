"""correct-context: KV-cache steering and eviction experiments for small LMs on math."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    from .models import MODEL_REGISTRY

    parser = argparse.ArgumentParser(prog="correct-context")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval", help="Run a benchmark and print the score.")
    ev.add_argument("--model", default="qwen2.5-math-1.5b", help="Registry key or HF id.")
    ev.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math"])
    ev.add_argument("--split", default="test")
    ev.add_argument("-n", type=int, default=50, help="Number of problems (seeded sample). -1 = all.")
    ev.add_argument("--max-new-tokens", type=int, default=512)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--out", default="runs")

    ev.add_argument("--prompt-style", default="user", choices=["user", "system"])

    sw = sub.add_parser("evict", help="KV-cache eviction sweep (baseline + policy x budget grid).")
    sw.add_argument("--model", default="qwen2.5-math-1.5b", help="Registry key or HF id.")
    sw.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500", "math"])
    sw.add_argument("--split", default="test")
    sw.add_argument("-n", type=int, default=100, help="Number of problems (seeded sample). -1 = all.")
    sw.add_argument("--policies", default="oldest,random,keynorm",
                    help="Comma list from: oldest,random,keynorm,attention")
    sw.add_argument("--budgets", default="32,64,128,256",
                    help="Comma list: max generated-token cache entries kept. '' for none.")
    sw.add_argument("--ratios", default="", help="Comma list: fraction of generated entries kept, e.g. 0.25,0.5")
    sw.add_argument("--layers", default="all", help="'all', a range '0-13', or a list '3,5,7' (mask mode).")
    sw.add_argument("--mode", default="drop", choices=["drop", "mask"])
    sw.add_argument("--recent", type=int, default=None, help="Newest entries never evicted.")
    sw.add_argument("--recent-frac", type=float, default=None,
                    help="Protect the newest (budget x this) entries, e.g. 0.5. Overrides --recent for budgets.")
    sw.add_argument("--max-new-tokens", type=int, default=1024)
    sw.add_argument("--seed", type=int, default=0)
    sw.add_argument("--prompt-style", default="user", choices=["user", "system"])
    sw.add_argument("--attn", default=None, choices=["eager", "sdpa"], help="Force an attention implementation.")
    sw.add_argument("--dtype", default=None, choices=["float32", "bfloat16"],
                    help="Weight precision. Default is bfloat16 on GPU/MPS, which loses accuracy on MPS; "
                         "use float32 for reported results.")
    sw.add_argument("--out", default="runs")
    sw.add_argument("--out-dir", default=None, help="Exact output directory (overrides --out).")

    sm = sub.add_parser("summarize", help="Print the table for a finished or in-progress sweep directory.")
    sm.add_argument("run_dir")

    sub.add_parser("models", help="List registered models.")

    args = parser.parse_args()
    if args.cmd == "models":
        for spec in MODEL_REGISTRY.values():
            print(f"{spec.key:20s} {spec.hf_id:40s} {spec.notes}")
        return

    if args.cmd == "summarize":
        from pathlib import Path

        from .sweep import format_table

        print(format_table(json.loads((Path(args.run_dir) / "summary.json").read_text())["rows"]))
        return

    if args.cmd == "evict":
        from .eviction import parse_layers
        from .sweep import format_table, run_sweep

        result = run_sweep(
            args.model, args.dataset, split=args.split, n=None if args.n < 0 else args.n,
            policies=[p for p in args.policies.split(",") if p],
            budgets=[int(b) for b in args.budgets.split(",") if b],
            ratios=[float(r) for r in args.ratios.split(",") if r],
            layers=parse_layers(args.layers), mode=args.mode, recent=args.recent, recent_frac=args.recent_frac,
            max_new_tokens=args.max_new_tokens, seed=args.seed, prompt_style=args.prompt_style,
            out_root=args.out, out_dir=args.out_dir, attn_implementation=args.attn, dtype=args.dtype,
        )
        print(format_table(result["rows"]))
        print(f"\nresults in {result['run_dir']}")
        return

    from .evaluate import run_eval

    summary = run_eval(
        args.model,
        args.dataset,
        split=args.split,
        n=None if args.n < 0 else args.n,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        out_root=args.out,
        prompt_style=args.prompt_style,
    )
    print(json.dumps(summary, indent=2))
