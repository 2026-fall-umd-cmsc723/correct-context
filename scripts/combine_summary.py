"""Rebuild one summary table for a run directory from its per-setting .jsonl files.

Several sweep processes can share a run directory, and each one writes summary.json with only its
own rows. This reads every finished setting in the directory and writes summary_all.json/.csv.

    uv run python scripts/combine_summary.py runs/<run dir> [more run dirs]
"""
import csv
import json
import re
import sys
from pathlib import Path

from correct_context.sweep import format_table, summarize_setting

POLICY_ORDER = ["oldest", "random", "keynorm", "attention"]


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def describe(name: str):
    m = re.match(r"([a-z]+)-b(\d+)(?:-rw(\d+))?$", name)
    if not m:
        return {"policy": name}
    return {"policy": m.group(1), "budget": int(m.group(2)),
            "recent": int(m.group(3)) if m.group(3) else None}


def combine(run_dir: Path):
    baseline = load(run_dir / "baseline.jsonl")
    n = len(baseline)
    rows = [summarize_setting("baseline", {}, baseline, None)]
    partial = []
    settings = []
    for path in run_dir.glob("*.jsonl"):
        if path.stem == "baseline":
            continue
        records = load(path)
        if len(records) < n:
            partial.append(f"{path.stem} ({len(records)}/{n})")
            continue
        assert [r["id"] for r in records] == [b["id"] for b in baseline], path
        settings.append((describe(path.stem), path.stem, records))
    settings.sort(key=lambda s: (POLICY_ORDER.index(s[0]["policy"]) if s[0]["policy"] in POLICY_ORDER else 99,
                                 s[0].get("budget") or 0))
    for d, name, records in settings:
        row = summarize_setting(name, d, records, baseline)
        if d.get("recent") is not None:
            row["recent"] = d["recent"]
        rows.append(row)
    (run_dir / "summary_all.json").write_text(json.dumps({"rows": rows, "unfinished": partial}, indent=2))
    columns = []
    for row in rows:
        columns.extend(k for k in row if k not in columns)
    with open(run_dir / "summary_all.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(run_dir)
    print(format_table(rows))
    if partial:
        print("unfinished, left out:", ", ".join(partial))
    print()


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        combine(Path(arg))
