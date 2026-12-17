"""Figures for the eviction half of the report, drawn from the float32 run folders.

    uv run --with matplotlib python scripts/plots.py

Writes PDF and PNG files to report/figures/:
    accuracy_vs_budget   accuracy against the budget, one line per policy, 95% Wilson intervals
    cap_rate_vs_budget   share of outputs that hit the 1,024-token cap
    accuracy_vs_kept     accuracy against the share of generated cache entries still held at the end

Every number is recomputed from the per-problem .jsonl files. A setting whose file is missing or
incomplete is left out and named on stdout.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from correct_context.sweep import summarize_setting

F32 = "runs/evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_eager"
F32W = F32 + "_rf0.5"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

# (label, run folder, file-name policy, has recent window, colour, marker, line style)
# Colour follows the scoring rule; a dashed line means no protected recent window.
SERIES = [
    ("oldest (recency only)", F32, "oldest", False, BLUE, "o", "-"),
    ("attention + window", F32, "attention", False, ORANGE, "s", "-"),
    ("keynorm + window", F32W, "keynorm", True, AQUA, "^", "-"),
    ("random + window", F32W, "random", True, YELLOW, "D", "-"),
    ("keynorm, no window", F32, "keynorm", False, AQUA, "^", "--"),
    ("random, no window", F32, "random", False, YELLOW, "D", "--"),
]
BUDGETS = [16, 32, 64, 128, 256]


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect(root: Path):
    """Return (baseline row, {label: [row per finished budget]})."""
    baselines = {d: load(root / d / "baseline.jsonl") for d in (F32, F32W)}
    ids = [r["id"] for r in baselines[F32]]
    assert ids == [r["id"] for r in baselines[F32W]], "the two run folders use different problems"
    assert [r["correct"] for r in baselines[F32]] == [r["correct"] for r in baselines[F32W]], \
        "the two run folders have different baselines"
    base_row = summarize_setting("baseline", {}, baselines[F32], None)
    data = {}
    for label, folder, policy, window, *_ in SERIES:
        rows = []
        for budget in BUDGETS:
            name = f"{policy}-b{budget}" + (f"-rw{budget // 2}" if window else "")
            path = root / folder / f"{name}.jsonl"
            if not path.exists():
                print(f"left out (not run): {label}, budget {budget}")
                continue
            records = load(path)
            if len(records) != len(ids):
                print(f"left out (unfinished, {len(records)}/{len(ids)}): {label}, budget {budget}")
                continue
            assert [r["id"] for r in records] == ids, path
            row = summarize_setting(name, {"policy": policy, "budget": budget}, records, baselines[folder])
            assert re.fullmatch(r"[a-z]+-b\d+(-rw\d+)?", row["name"])
            rows.append(row)
        data[label] = rows
    return base_row, data


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=3)


def budget_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlim(13, 315)


def draw_lines(ax, data, xkey, ykey, errors=False):
    for label, _folder, _policy, _window, colour, marker, dash in SERIES:
        rows = data[label]
        if not rows:
            continue
        xs = [r[xkey] for r in rows]
        ys = [100 * r[ykey] for r in rows]
        if errors:
            lo = [100 * (r["accuracy"] - r["acc_ci95"][0]) for r in rows]
            hi = [100 * (r["acc_ci95"][1] - r["accuracy"]) for r in rows]
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=colour, elinewidth=0.8, capsize=2,
                        alpha=0.7, zorder=2)
        ax.plot(xs, ys, dash, color=colour, marker=marker, markersize=5, linewidth=1.6,
                markeredgecolor="white", markeredgewidth=0.7, label=label, zorder=3)


def finish(fig, ax, out: Path, name: str):
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7.5,
                        handlelength=2.6, columnspacing=1.4, bbox_to_anchor=(0.5, 1.0))
    for text in legend.get_texts():
        text.set_color(INK)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def baseline_band(ax, base_row):
    lo, hi = (100 * x for x in base_row["acc_ci95"])
    ax.axhspan(lo, hi, color=MUTED, alpha=0.15, linewidth=0, zorder=1)
    ax.axhline(100 * base_row["accuracy"], color=MUTED, linewidth=1.0, linestyle=":", zorder=1,
               label="full cache (band: 95% CI)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--out", default="report/figures")
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.root) / args.out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    base_row, data = collect(root)
    size = (3.6, 3.3)

    fig, ax = plt.subplots(figsize=size)
    baseline_band(ax, base_row)
    draw_lines(ax, data, "budget", "accuracy", errors=True)
    budget_axis(ax)
    ax.set_ylim(-3, 100)
    style(ax, "Budget (generated tokens kept, log scale)", "Accuracy (%)")
    finish(fig, ax, out, "eviction_accuracy_vs_budget")

    fig, ax = plt.subplots(figsize=size)
    ax.axhline(100 * base_row["truncated_rate"], color=MUTED, linewidth=1.0, linestyle=":", zorder=1,
               label="full cache")
    draw_lines(ax, data, "budget", "truncated_rate")
    budget_axis(ax)
    ax.set_ylim(-3, 103)
    style(ax, "Budget (generated tokens kept, log scale)", "Outputs hitting the token cap (%)")
    finish(fig, ax, out, "eviction_cap_rate_vs_budget")

    fig, ax = plt.subplots(figsize=size)
    baseline_band(ax, base_row)
    for rows in data.values():
        for r in rows:
            r["kept_pct"] = 100 * r["mean_final_kept_frac"]
    for label, _folder, _policy, _window, colour, marker, dash in SERIES:
        rows = data[label]
        if rows:
            ax.plot([r["kept_pct"] for r in rows], [100 * r["accuracy"] for r in rows], dash, color=colour,
                    marker=marker, markersize=5, linewidth=1.6, markeredgecolor="white",
                    markeredgewidth=0.7, label=label, zorder=3)
    ax.set_xlim(-3, 100)
    ax.set_ylim(-3, 100)
    style(ax, "Generated cache entries kept at the end (%)", "Accuracy (%)")
    finish(fig, ax, out, "eviction_accuracy_vs_kept")

    print(f"\nfull cache: {100 * base_row['accuracy']:.1f}%")
    print(f"{'series':24s}" + "".join(f"{b:>8d}" for b in BUDGETS))
    for label, rows in data.items():
        by_budget = {r["budget"]: r for r in rows}
        print(f"{label:24s}" + "".join(
            f"{100 * by_budget[b]['accuracy']:8.1f}" if b in by_budget else f"{'-':>8s}" for b in BUDGETS))


if __name__ == "__main__":
    main()
