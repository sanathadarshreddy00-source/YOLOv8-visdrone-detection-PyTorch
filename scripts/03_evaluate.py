"""Evaluate a trained YOLO detector on validation or held-out test_dev split."""

from __future__ import annotations

import argparse

from visdrone.evaluation import evaluate_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on VisDrone.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval/default.yaml",
        help="Evaluation config YAML path (relative to project root).",
    )
    parser.add_argument("--weights", type=str, default=None, help="Path to checkpoint (.pt).")
    parser.add_argument(
        "--split",
        choices=["val", "test_dev"],
        default=None,
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference image size.")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save sample prediction visualizations.",
    )
    parser.add_argument(
        "--compare-ultralytics",
        action="store_true",
        help="Also run Ultralytics model.val() to cross-check AP numbers.",
    )
    parser.add_argument(
        "--no-ignored-mask",
        action="store_true",
        help="Disable VisDrone ignored-region FP masking.",
    )
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="Enable SAHI-style overlapping tiled inference with WBF/NMS fusion.",
    )
    parser.add_argument(
        "--slice-size",
        type=int,
        default=None,
        help="Override square tile crop size in pixels (default from eval config).",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=None,
        help="Override fractional tile overlap in [0.0, 1.0).",
    )
    parser.add_argument(
        "--fusion",
        choices=["wbf", "nms"],
        default=None,
        help="Box merging strategy for tiled inference (wbf or nms).",
    )
    parser.add_argument(
        "--no-full-frame",
        action="store_true",
        help="Disable the extra full-frame pass during tiled inference.",
    )
    return parser.parse_args()


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.2f}%"


def main() -> None:
    args = parse_args()
    report = evaluate_detector(
        weights_path=args.weights,
        config_path=args.config,
        split=args.split,
        conf=args.conf,
        imgsz=args.imgsz,
        visualize=args.visualize,
        compare_ultralytics=args.compare_ultralytics,
        use_ignored_regions=False if args.no_ignored_mask else None,
        tiled=True if args.tiled else None,
        slice_size=args.slice_size,
        overlap_ratio=args.overlap,
        fusion=args.fusion,
        include_full_frame=False if args.no_full_frame else None,
    )

    overall = report["metrics"]["overall"]
    latency = report["latency"]
    per_class = report["metrics"]["per_class"]
    confusions = report["metrics"]["confusion_matrix"]["top_class_confusions"]

    print(f"\nEvaluation Report ({report['split']}, imgsz={report['config']['imgsz']})")
    print(f"Weights: {report['weights']}")
    tiling_cfg = report["config"].get("tiling", {})
    if tiling_cfg.get("enabled"):
        print(
            "Tiling: "
            f"slice={tiling_cfg['slice_size']}px | "
            f"overlap={tiling_cfg['overlap_ratio']:.2f} | "
            f"fusion={tiling_cfg['fusion'].upper()} (iou={tiling_cfg['fusion_iou']:.2f}) | "
            f"full_frame={tiling_cfg['include_full_frame']} | "
            f"avg_tiles={latency.get('avg_tiles_per_image', 'n/a')}"
        )
    print("-" * 64)
    print(
        f"Overall: mAP@0.5={_fmt_pct(overall['mAP50'])} | "
        f"mAP@0.5:0.95={_fmt_pct(overall['mAP50_95'])} | "
        f"Recall@0.5={_fmt_pct(overall['recall50'])}"
    )
    print(
        f"Size buckets (AP@0.5:0.95): "
        f"AP_S={_fmt_pct(overall['AP_S'])} | "
        f"AP_M={_fmt_pct(overall['AP_M'])} | "
        f"AP_L={_fmt_pct(overall['AP_L'])}"
    )
    print(
        f"Size buckets (AP@0.5):      "
        f"AP50_S={_fmt_pct(overall['AP50_S'])} | "
        f"AP50_M={_fmt_pct(overall['AP50_M'])} | "
        f"AP50_L={_fmt_pct(overall['AP50_L'])}"
    )
    print(
        f"Latency ({latency['gpu_name']}, batch=1): "
        f"mean={latency['mean_ms']:.2f} ms | "
        f"p50={latency['p50_ms']:.2f} ms | "
        f"p95={latency['p95_ms']:.2f} ms | "
        f"FPS={latency['fps']:.1f}"
    )
    stage_ms = latency.get("stage_ms")
    if stage_ms:
        print(
            "Latency stages: "
            f"preprocess={stage_ms.get('preprocess_ms', 0.0):.2f} ms | "
            f"inference={stage_ms.get('inference_ms', 0.0):.2f} ms | "
            f"postprocess={stage_ms.get('postprocess_ms', 0.0):.2f} ms"
        )

    subsets = report["metrics"].get("subsets", {})
    if subsets:
        print("\nApplication Slices:")
        for label, key in (("Traffic vehicles (5-cls)", "traffic_vehicles"), ("MOT-5", "mot_5")):
            sub = subsets.get(key)
            if sub:
                print(
                    f"  {label:25s}: "
                    f"mAP@0.5={_fmt_pct(sub['mAP50'])} | "
                    f"mAP@0.5:0.95={_fmt_pct(sub['mAP50_95'])} | "
                    f"AP_S={_fmt_pct(sub['AP_S'])} | "
                    f"R@0.5={_fmt_pct(sub['recall50'])}"
                )

    operating_points = report["metrics"].get("operating_points", {})
    if operating_points:
        print("\nOperating Points (IoU=0.5):")
        for conf_key, op in operating_points.items():
            tv = op["traffic_vehicles"]
            print(
                f"  conf>={conf_key}: "
                f"All(P={_fmt_pct(op['precision'])}, R={_fmt_pct(op['recall'])}, "
                f"F1={_fmt_pct(op['f1'])}) | "
                f"Traffic(P={_fmt_pct(tv['precision'])}, R={_fmt_pct(tv['recall'])}, "
                f"F1={_fmt_pct(tv['f1'])})"
            )

    if report["unmasked_summary"] is not None:
        unm = report["unmasked_summary"]
        print(
            f"Unmasked (no ignored-region filter): "
            f"mAP@0.5={_fmt_pct(unm['mAP50'])} | "
            f"mAP@0.5:0.95={_fmt_pct(unm['mAP50_95'])} | "
            f"AP_S={_fmt_pct(unm['AP_S'])}"
        )

    if report["ultralytics_crosscheck"] is not None:
        ult = report["ultralytics_crosscheck"]
        print(
            f"Ultralytics model.val() cross-check: "
            f"mAP@0.5={_fmt_pct(ult['mAP50'])} | "
            f"mAP@0.5:0.95={_fmt_pct(ult['mAP50_95'])} | "
            f"P={_fmt_pct(ult['precision'])} | R={_fmt_pct(ult['recall'])}"
        )

    print("\nPer-Class Metrics:")
    for name, stats in per_class.items():
        print(
            f"  {name:16s} (gt={stats['gt_count']:5d}): "
            f"AP@0.5={_fmt_pct(stats['ap50']):>7s} | "
            f"AP@0.5:0.95={_fmt_pct(stats['ap50_95']):>7s} | "
            f"R@0.5={_fmt_pct(stats['recall50']):>7s}"
        )

    if confusions:
        print("\nTop Inter-Class Confusions (GT -> Pred):")
        for item in confusions[:5]:
            print(f"  {item['gt']:16s} -> {item['pred']:16s}: {item['count']}")

    print(f"\nSaved JSON report: {report['report_path']}")


if __name__ == "__main__":
    main()
