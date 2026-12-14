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
from .mot_metrics import (
    MOT_SLICE_CLASSES,
    MotFrameData,
    MotSequenceData,
    evaluate_mot_dataset,
    evaluate_mot_sequence,
    format_mot_ablation_markdown,
    linear_sum_assignment_np,
    load_visdrone_mot_file,
)

__all__ = [
    "DEFAULT_OPERATING_CONFS",
    "MOT_SLICE_CLASSES",
    "TRAFFIC_VEHICLE_CLASSES",
    "VISDRONE_MOT_CLASSES",
    "ImageDetections",
    "ImageGroundTruth",
    "MotFrameData",
    "MotSequenceData",
    "collect_ultralytics_predictions",
    "compute_operating_point_metrics",
    "discover_eval_reports",
    "evaluate_detections",
    "evaluate_detector",
    "evaluate_mot_dataset",
    "evaluate_mot_sequence",
    "evaluate_predictions_json",
    "extract_run_row",
    "format_comparison_markdown",
    "format_mot_ablation_markdown",
    "linear_sum_assignment_np",
    "load_eval_report",
    "load_visdrone_mot_file",
    "load_yolo_ground_truth",
    "sort_run_rows",
]
