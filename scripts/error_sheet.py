"""Build the manual error-analysis sheet for the eviction experiments.

One row per failed example:
  - every problem the baseline got wrong, and
  - for each chosen eviction setting, every problem the baseline solved but the setting did not.

Proposed tags are read from report/error_tags_claude.csv (columns: setting,id,tag,note) and written
to the `proposed_tag` column. The `human_tag` column is for the annotator; values already entered in
an existing sheet are kept when the script is rerun.

    uv run python scripts/error_sheet.py
    uv run python scripts/error_sheet.py --settings oldest-b64 oldest-b128 --out report/error_analysis.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = ROOT / "runs" / "evict_qwen2.5-math-1.5b_gsm8k-test_n200_s0_user_default"

COLUMNS = [
    "setting", "id", "question", "gold", "predicted", "baseline_predicted", "num_tokens",
    "hit_token_cap", "looping", "proposed_tag", "proposed_note", "human_tag", "human_note",
    "completion", "baseline_completion",
]


def load(path: Path) -> dict[str, dict]:
    with path.open() as f:
        return {row["id"]: row for row in map(json.loads, f)}


def build_rows(run_dir: Path, settings: list[str]) -> list[dict]:
    baseline = load(run_dir / "baseline.jsonl")
    rows = []
    for rid, b in baseline.items():
        if not b["correct"]:
            rows.append(_row("baseline", b, b, include_baseline_text=False))
    for setting in settings:
        for rid, r in load(run_dir / f"{setting}.jsonl").items():
            b = baseline[rid]
            if b["correct"] and not r["correct"]:
                rows.append(_row(setting, r, b, include_baseline_text=True))
    return rows


def _row(setting: str, r: dict, b: dict, include_baseline_text: bool) -> dict:
    return {
        "setting": setting,
        "id": r["id"],
        "question": r["question"],
        "gold": r["answer"],
        "predicted": r["predicted"],
        "baseline_predicted": b["predicted"],
        "num_tokens": r["num_tokens"],
        "hit_token_cap": int(r["truncated"]),
        "looping": int(r["looping"]),
        "proposed_tag": "",
        "proposed_note": "",
        "human_tag": "",
        "human_note": "",
        "completion": r["completion"],
        "baseline_completion": b["completion"] if include_baseline_text else "",
    }


def read_keyed(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {(row["setting"], row["id"]): row for row in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--settings", nargs="*", default=["oldest-b64", "oldest-b128"])
    parser.add_argument("--tags", type=Path, default=ROOT / "report" / "error_tags_claude.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "error_analysis.csv")
    args = parser.parse_args()

    rows = build_rows(args.run, args.settings)
    proposed = read_keyed(args.tags)
    previous = read_keyed(args.out)
    for row in rows:
        key = (row["setting"], row["id"])
        if key in proposed:
            row["proposed_tag"] = proposed[key]["tag"]
            row["proposed_note"] = proposed[key].get("note", "")
        if key in previous:
            row["human_tag"] = previous[key].get("human_tag", "")
            row["human_note"] = previous[key].get("human_note", "")

    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["setting"]] = counts.get(row["setting"], 0) + 1
    tagged = sum(bool(row["proposed_tag"]) for row in rows)
    print(f"wrote {len(rows)} rows to {args.out} ({counts}); {tagged} have a proposed tag")


if __name__ == "__main__":
    main()
