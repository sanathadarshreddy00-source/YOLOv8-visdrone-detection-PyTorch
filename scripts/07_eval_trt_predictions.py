"""Score C++ TensorRT ``visdrone_infer_cli`` JSON predictions with ``det_metrics.py``."""

from __future__ import annotations

import argparse

from visdrone.evaluation import evaluate_predictions_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate C++ TensorRT detection JSON against VisDrone ground truth."
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to JSON output written by visdrone_infer_cli.",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test_dev"],
        default="val",
        help="Dataset split to score against.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval/default.yaml",
        help="Evaluation YAML config path.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Optional run tag prefix for the saved report directory.",
    )
    parser.add_argument(
        "--no-ignored-mask",
        action="store_true",
        help="Disable VisDrone ignored-region FP masking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_predictions_json(
        predictions_json=args.predictions,
        config_path=args.config,
        split=args.split,
        tag=args.tag,
        use_ignored_regions=False if args.no_ignored_mask else None,
    )
    overall = report["metrics"]["overall"]
    subsets = report["metrics"].get("subsets", {})
    traffic = subsets.get("traffic_vehicles", {})
    mot5 = subsets.get("mot_5", {})
    f1_025 = report["metrics"].get("operating_points", {}).get("0.25", {}).get("f1", 0.0)
    lat = report["latency"]

    print(
        f"TensorRT Eval ({report['config']['precision'].upper()}, "
        f"decoder={report['config']['decoder_type']}, imgsz={report['config']['imgsz']}): "
        f"mAP@0.5={overall['mAP50'] * 100:.2f}% | "
        f"mAP@0.5:0.95={overall['mAP50_95'] * 100:.2f}% | "
        f"AP_S={overall['AP_S'] * 100:.2f}% | "
        f"Traffic={traffic.get('mAP50', 0.0) * 100:.2f}% | "
        f"MOT-5={mot5.get('mAP50', 0.0) * 100:.2f}% | "
        f"F1@0.25={f1_025 * 100:.2f}%"
    )
    if lat:
        print(
            f"  Latency ({lat.get('gpu_name', 'cuda')}): "
            f"mean={lat.get('mean_ms', 0.0):.2f} ms | "
            f"p95={lat.get('p95_ms', 0.0):.2f} ms | "
            f"FPS={lat.get('fps', 0.0):.1f}"
        )
    print(f"  Report: {report['report_path']}")


if __name__ == "__main__":
    main()
