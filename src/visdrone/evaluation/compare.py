"""Compare multiple detector evaluation ``metrics.json`` reports side by side."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from visdrone.utils import paths


def discover_eval_reports(eval_dir: Path | str | None = None) -> list[Path]:
    """Return sorted ``metrics.json`` report paths under ``eval_dir``."""
    base_dir = (
        paths.resolve_config_path(eval_dir) if eval_dir is not None else paths.RUNS_PROJECT / "eval"
    )
    if not base_dir.is_dir():
        return []
    return sorted(p for p in base_dir.glob("*/metrics.json") if p.is_file())


def load_eval_report(path: Path | str) -> dict[str, Any]:
    """Load an evaluation ``metrics.json`` file relative to ``PROJECT_ROOT``."""
    resolved = paths.resolve_config_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if "report_path" not in data:
        data["report_path"] = str(resolved)
    return data


def _format_mode(config: dict[str, Any]) -> str:
    runtime = config.get("runtime")
    if runtime == "onnxruntime":
        prov = str(config.get("provider", "cpu")).lower()
        tag = "cuda" if "cuda" in prov else "cpu"
        return f"onnx-{tag}"
    if runtime == "tensorrt":
        prec = str(config.get("precision", "fp16")).lower()
        return f"trt-{prec}"
    tiling = config.get("tiling")
    if isinstance(tiling, dict) and tiling.get("enabled"):
        fusion = str(tiling.get("fusion", "wbf")).lower()
        slice_size = tiling.get("slice_size", 640)
        return f"tiled-{fusion}@{slice_size}"
    return "native"


def extract_run_row(report: dict[str, Any], *, label: str | None = None) -> dict[str, Any]:
    """Extract normalized headline metrics and latency fields from a saved eval report."""
    config = report.get("config") or {}
    latency = report.get("latency") or {}
    metrics = report.get("metrics") or {}
    overall = metrics.get("overall") or {}
    subsets = metrics.get("subsets") or {}
    operating_points = metrics.get("operating_points") or {}

    resolved_label = label
    if not resolved_label:
        report_path = report.get("report_path")
        weights_path = report.get("weights")
        if report_path:
            resolved_label = Path(report_path).parent.name
        elif weights_path:
            resolved_label = Path(weights_path).parent.parent.name
        else:
            resolved_label = "run"

    traffic = subsets.get("traffic_vehicles") or {}
    mot5 = subsets.get("mot_5") or {}
    op_025 = operating_points.get("0.25") or {}

    return {
        "label": resolved_label,
        "split": report.get("split", "n/a"),
        "mode": _format_mode(config),
        "imgsz": config.get("imgsz", latency.get("imgsz")),
        "mAP50": overall.get("mAP50"),
        "mAP50_95": overall.get("mAP50_95"),
        "AP_S": overall.get("AP_S"),
        "traffic_mAP50": traffic.get("mAP50"),
        "mot5_mAP50": mot5.get("mAP50"),
        "f1_025": op_025.get("f1"),
        "mean_ms": latency.get("mean_ms"),
        "p95_ms": latency.get("p95_ms"),
        "fps": latency.get("fps"),
    }


def sort_run_rows(rows: list[dict[str, Any]], sort_by: str = "none") -> list[dict[str, Any]]:
    """Sort extracted run rows descending by a metric key while keeping missing values last."""
    valid_keys = {"none", "mAP50", "mAP50_95", "AP_S", "fps"}
    if sort_by not in valid_keys:
        raise ValueError(f"Unsupported sort_by={sort_by!r}; expected one of {sorted(valid_keys)}.")
    if sort_by == "none":
        return list(rows)
    return sorted(
        rows,
        key=lambda row: (row.get(sort_by) is not None, float(row.get(sort_by) or 0.0)),
        reverse=True,
    )


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def _fmt_num(value: Any, decimals: int) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{decimals}f}"


def format_comparison_markdown(rows: list[dict[str, Any]]) -> str:
    """Render normalized run rows as a Markdown comparison table."""
    if not rows:
        return "No evaluation reports found."

    headers = [
        "Run",
        "Split",
        "Mode",
        "imgsz",
        "mAP@0.5",
        "mAP@0.5:0.95",
        "AP_S",
        "Traffic mAP@0.5",
        "MOT-5 mAP@0.5",
        "F1@0.25",
        "Mean ms",
        "p95 ms",
        "FPS",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        cols = [
            str(row["label"]),
            str(row["split"]),
            str(row["mode"]),
            str(row["imgsz"]) if row["imgsz"] is not None else "n/a",
            _fmt_pct(row["mAP50"]),
            _fmt_pct(row["mAP50_95"]),
            _fmt_pct(row["AP_S"]),
            _fmt_pct(row["traffic_mAP50"]),
            _fmt_pct(row["mot5_mAP50"]),
            _fmt_pct(row["f1_025"]),
            _fmt_num(row["mean_ms"], 2),
            _fmt_num(row["p95_ms"], 2),
            _fmt_num(row["fps"], 1),
        ]
        lines.append("| " + " | ".join(cols) + " |")

    return "\n".join(lines)
