#!/usr/bin/env python3
"""Label-mode, leave-one-group-out feature, architecture, and GT-bucket ablations."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import VALID_ARCHITECTURES
from src.splits import (
    load_detector_predictions,
    load_qvhighlights_annotations,
    load_yaml,
    save_json,
)
from src.trainer import TrainConfig, prepare_dataset, run_cross_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run label, feature, architecture, and GT-bucket ablations.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ablation-config", type=str, default="configs/ablation_features.yaml")
    parser.add_argument("--compare-arch", action="store_true")
    parser.add_argument("--include-detector-prior", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    ab_cfg = load_yaml(args.ablation_config)
    data_cfg = cfg["data"]
    cand_cfg = cfg.get("candidates", {})

    ann_path = Path(data_cfg["annotations_path"])
    pred_path = Path(data_cfg["predictions_path"])
    if not ann_path.exists() or not pred_path.exists():
        raise FileNotFoundError(
            f"Missing inputs: annotations={ann_path}, predictions={pred_path}. See data/README.md."
        )

    base_cfg = TrainConfig.from_dict(cfg)
    if args.device is not None:
        base_cfg = replace(base_cfg, device=args.device)
    if args.include_detector_prior:
        base_cfg = replace(base_cfg, include_detector_prior=True)

    queries = load_qvhighlights_annotations(
        ann_path,
        min_gt_moments=int(data_cfg.get("min_gt_moments", 2)),
        default_duration=float(data_cfg.get("default_duration", 150.0)),
    )
    det_preds = load_detector_predictions(pred_path)
    # build candidate pool once so every ablation shares identical proposals
    prepared = prepare_dataset(
        queries,
        det_preds,
        candidate_cfg=cand_cfg,
        include_detector_prior=base_cfg.include_detector_prior,
    )

    label_results: dict[str, dict[str, Any]] = {}
    full_cv: dict[str, Any] | None = None
    for lmode in ab_cfg.get("label_modes", ["raw_hit", "new_hit", "tiou_weighted"]):
        run_cfg = replace(base_cfg, label_mode=str(lmode), disabled_feature_groups=())
        cv_out = run_cross_validation(prepared, run_cfg)
        label_results[str(lmode)] = {
            "top_k_segment_recall": cv_out["mars_metrics"]["top_k_segment_recall"],
            "full_coverage_le3_count": cv_out["mars_metrics"]["full_coverage_le3_count"],
            "gain_vs_raw_pp": cv_out["top_k_recall_gain_pp"],
        }
        if str(lmode) == "tiou_weighted":
            full_cv = cv_out

    if full_cv is None:
        raise RuntimeError("ablation_features.yaml must include 'tiou_weighted' in label_modes")
    full_rec = float(full_cv["mars_metrics"]["top_k_segment_recall"])

    feature_results: list[dict[str, Any]] = []
    for entry in ab_cfg.get("feature_groups", []):
        gname = str(entry["name"])
        run_cfg = replace(base_cfg, label_mode="tiou_weighted", disabled_feature_groups=(gname,))
        cv_out = run_cross_validation(prepared, run_cfg)
        rec = float(cv_out["mars_metrics"]["top_k_segment_recall"])
        feature_results.append(
            {
                "removed_group": gname,
                "display_name": str(entry.get("display_name", gname)),
                "top_k_segment_recall": rec,
                "delta_vs_full_pp": (rec - full_rec) * 100.0,
            }
        )

    arch_results: dict[str, dict[str, Any]] = {}
    if args.compare_arch:
        for arch in VALID_ARCHITECTURES:
            run_cfg = replace(base_cfg, arch=arch, label_mode="tiou_weighted", disabled_feature_groups=())
            cv_out = run_cross_validation(prepared, run_cfg)
            arch_results[arch] = {
                "num_params": cv_out["num_params"],
                "top_k_segment_recall": cv_out["mars_metrics"]["top_k_segment_recall"],
                "full_coverage_le3_count": cv_out["mars_metrics"]["full_coverage_le3_count"],
                "gain_vs_raw_pp": cv_out["top_k_recall_gain_pp"],
                "multi_threshold": cv_out["mars_multi_threshold"],
            }

    out_dir = Path(args.output_dir or cfg.get("output_dir", "outputs"))
    summary: dict[str, Any] = {
        "detector_name": cfg.get("detector_name", "unknown"),
        "raw_top_k_segment_recall": full_cv["raw_metrics"]["top_k_segment_recall"],
        "full_top_k_segment_recall": full_rec,
        "label_ablation": label_results,
        "feature_ablation": feature_results,
        "bucketed_gains": full_cv["bucketed_gains"],
    }
    if arch_results:
        summary["arch_comparison"] = arch_results
    save_json(summary, out_dir / "ablation_metrics.json")

    print("Label Alignment Ablation (fixed candidate pool):")
    print(f"  raw_detector     : {summary['raw_top_k_segment_recall']*100:.2f}%")
    for lmode, stats in label_results.items():
        print(
            f"  {lmode:<16s} : {stats['top_k_segment_recall']*100:.2f}% "
            f"({stats['gain_vs_raw_pp']:+.2f} pp, GT<=3 full={stats['full_coverage_le3_count']})"
        )

    print("\nFeature Group Ablation (leave-one-group-out):")
    for row in feature_results:
        print(
            f"  w/o {row['display_name']:<34s}: "
            f"{row['top_k_segment_recall']*100:.2f}% ({row['delta_vs_full_pp']:+.2f} pp)"
        )

    print("\nGT Count Bucket Breakdown:")
    for k in ("2", "3", "4+"):
        bg = full_cv["bucketed_gains"][k]
        print(
            f"  GT={k:<2s} (n={bg['num_queries']:>3d}) : "
            f"{bg['raw_recall']*100:.2f}% -> {bg['mars_recall']*100:.2f}% ({bg['gain_pp']:+.2f} pp)"
        )

    if arch_results:
        print("\nArchitecture Comparison (fixed candidate pool):")
        for arch, stats in arch_results.items():
            print(
                f"  {arch:<16s} ({stats['num_params']:>7,d} params): "
                f"{stats['top_k_segment_recall']*100:.2f}% ({stats['gain_vs_raw_pp']:+.2f} pp)"
            )

    print(f"\nSaved: {out_dir / 'ablation_metrics.json'}")


if __name__ == "__main__":
    main()
