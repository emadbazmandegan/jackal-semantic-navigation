from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from metrics import render_markdown_report, summarize_runs


def main() -> None:
    args = parse_args()
    runs: list[dict[str, Any]] = []
    for report_dir in args.report_dir:
        runs_path = report_dir / "runs.jsonl"
        if not runs_path.exists():
            raise SystemExit(f"Missing runs.jsonl: {runs_path}")
        with runs_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    run = json.loads(line)
                    run["source_report_dir"] = str(report_dir)
                    runs.append(run)
    if not runs:
        raise SystemExit("No runs found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_runs(runs)
    (args.output_dir / "runs.jsonl").write_text(
        "".join(json.dumps(run) + "\n" for run in runs),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "summary.md").write_text(render_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate object-find benchmark report folders.")
    parser.add_argument("report_dir", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    main()
