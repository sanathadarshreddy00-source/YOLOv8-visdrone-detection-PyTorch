"""Compare detector evaluation ``metrics.json`` reports in a Markdown summary table."""

from __future__ import annotations

import argparse

from visdrone.evaluation import (
    discover_eval_reports,
    extract_run_row,
    format_comparison_markdown,
    load_eval_report,
    sort_run_rows,
)
from visdrone.utils import paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare detector evaluation metrics.json reports side by side."
    )
    parser.add_argument(
        "reports",
        nargs="*",
        help="Optional explicit paths to evaluation metrics.json files.",
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=None,
        help="Directory containing <run_tag>/metrics.json reports (default: runs/detect/eval).",
    )
    parser.add_argument(
        "--sort-by",
        choices=["none", "mAP50", "mAP50_95", "AP_S", "fps"],
        default="none",
        help="Sort comparison rows descending by metric or FPS.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional Markdown file path to save the comparison table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_paths = (
        [paths.resolve_config_path(p) for p in args.reports]
        if args.reports
        else discover_eval_reports(args.eval_dir)
    )
    rows = [extract_run_row(load_eval_report(p)) for p in report_paths]
    sorted_rows = sort_run_rows(rows, sort_by=args.sort_by)
    markdown = format_comparison_markdown(sorted_rows)
    print(markdown)

    if args.output:
        out_path = paths.resolve_config_path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(f"{markdown}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
