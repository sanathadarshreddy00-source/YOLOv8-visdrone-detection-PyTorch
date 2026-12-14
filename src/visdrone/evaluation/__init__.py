"""Evaluation modules for VisDrone detection and tracking."""

from .compare import (
    discover_eval_reports,
    extract_run_row,
    format_comparison_markdown,
    load_eval_report,
    sort_run_rows,
)
from .det_metrics import (
    DEFAULT_OPERATING_CONFS,
    TRAFFIC_VEHICLE_CLASSES,
    VISDRONE_MOT_CLASSES,
    ImageDetections,
    ImageGroundTruth,
    compute_operating_point_metrics,
    evaluate_detections,
    load_yolo_ground_truth,
)
from .evaluator import (
    collect_ultralytics_predictions,
    evaluate_detector,
    evaluate_predictions_json,
)

__all__ = [
    "DEFAULT_OPERATING_CONFS",
    "TRAFFIC_VEHICLE_CLASSES",
    "VISDRONE_MOT_CLASSES",
    "ImageDetections",
    "ImageGroundTruth",
    "collect_ultralytics_predictions",
    "compute_operating_point_metrics",
    "discover_eval_reports",
    "evaluate_detections",
    "evaluate_detector",
    "evaluate_predictions_json",
    "extract_run_row",
    "format_comparison_markdown",
    "load_eval_report",
    "load_yolo_ground_truth",
    "sort_run_rows",
]
