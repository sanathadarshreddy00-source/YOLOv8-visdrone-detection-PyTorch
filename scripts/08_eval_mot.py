"""Evaluate VisDrone-MOT trajectory predictions (HOTA, MOTA, IDF1, IDSW) and CMC ablations."""

from __future__ import annotations

import argparse
import json

from visdrone.evaluation import evaluate_mot_dataset, format_mot_ablation_markdown
from visdrone.utils.paths import load_paths, resolve_config_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute VisDrone-MOT metrics and optional CMC on/off ablation."
    )
    parser.add_argument(
        "--gt-dir",
        type=str,
        default=None,
        help="GT VisDrone-MOT <seq>.txt dir (defaults to paths.yaml vid_val_annotations).",
    )
    parser.add_argument(
        "--pred-dir",
        type=str,
        required=True,
        help="Directory containing tracker output <seq>.txt files (primary / WITH CMC).",
    )
    parser.add_argument(
        "--compare-dir",
        type=str,
        default=None,
        help="Optional baseline tracker directory (WITHOUT CMC) for ablation table.",
    )
    parser.add_argument(
        "--slices",
        nargs="+",
        default=["mot_5", "traffic_vehicles", "all_10"],
        choices=["mot_5", "traffic_vehicles", "all_10"],
        help="Class slices to report.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output path to save full JSON metrics report.",
    )
    parser.add_argument(
        "--no-ignored-mask",
        action="store_true",
        help="Disable VisDrone ignored-region FP masking.",
    )
    return parser.parse_args()


def _print_slice_summary(report: dict, slices: list[str]) -> None:
    for slice_name in slices:
        s = report["slices"][slice_name]
        print(
            f"[{slice_name}] HOTA={s['HOTA'] * 100:.2f}% | "
            f"MOTA={s['MOTA'] * 100:.2f}% | "
            f"IDF1={s['IDF1'] * 100:.2f}% | "
            f"P={s['Precision'] * 100:.2f}% | "
            f"R={s['Recall'] * 100:.2f}% | "
            f"IDSW={s['IDSW']} | Frag={s['Frag']} | GT={s['total_gt']}"
        )


def main() -> None:
    args = parse_args()
    paths = load_paths()
    default_gt = resolve_config_path("data/raw/VisDrone2019/VisDrone2019-VID-val/annotations")
    gt_dir = (
        resolve_config_path(args.gt_dir)
        if args.gt_dir is not None
        else (paths.vid_val_annotations or default_gt)
    )
    pred_dir = resolve_config_path(args.pred_dir)
    use_ignored = not args.no_ignored_mask

    primary = evaluate_mot_dataset(
        gt_dir=gt_dir,
        pred_dir=pred_dir,
        slices=tuple(args.slices),
        use_ignored_regions=use_ignored,
    )
    print(f"Primary MOT evaluation ({pred_dir}):")
    _print_slice_summary(primary, args.slices)

    payload: dict = {"primary": primary}
    if args.compare_dir:
        baseline_dir = resolve_config_path(args.compare_dir)
        baseline = evaluate_mot_dataset(
            gt_dir=gt_dir,
            pred_dir=baseline_dir,
            slices=tuple(args.slices),
            use_ignored_regions=use_ignored,
        )
        print(f"\nBaseline MOT evaluation ({baseline_dir}):")
        _print_slice_summary(baseline, args.slices)
        print()
        for slice_name in args.slices:
            print(format_mot_ablation_markdown(baseline, primary, slice_name=slice_name))
            print()
        payload["baseline_no_cmc"] = baseline

    if args.output_json:
        out_path = resolve_config_path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved MOT evaluation report: {out_path}")


if __name__ == "__main__":
    main()
