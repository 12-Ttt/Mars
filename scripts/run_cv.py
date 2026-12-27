#!/usr/bin/env python3
"""5-fold source-video GroupKFold training and out-of-fold evaluation."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.matching import VALID_LABEL_MODES
from src.model import VALID_ARCHITECTURES
from src.splits import (
    load_detector_predictions,
    load_qvhighlights_annotations,
    load_yaml,
    save_json,
    save_jsonl,
)
from src.trainer import TrainConfig, prepare_dataset, run_cross_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5-fold GroupKFold CV for MARS.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--arch", type=str, default=None, choices=list(VALID_ARCHITECTURES))
    parser.add_argument("--label-mode", type=str, default=None, choices=list(VALID_LABEL_MODES))
    parser.add_argument("--disable-feature-groups", nargs="*", default=None)
    parser.add_argument("--include-detector-prior", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Single random seed override (default from config).")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional multiple seeds (e.g., --seeds 42 123 3407) to report mean ± std.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _aggregate_seed_runs(seed_runs: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    recalls = [float(out["mars_metrics"]["top_k_segment_recall"]) * 100.0 for _, out in seed_runs]
    gains = [float(out["top_k_recall_gain_pp"]) for _, out in seed_runs]
    full_le3 = [float(out["mars_metrics"]["full_coverage_le3_count"]) for _, out in seed_runs]

    thresholds = sorted(seed_runs[0][1]["mars_multi_threshold"].keys())
    per_thresh: dict[str, dict[str, float]] = {}
    for tkey in thresholds:
        vals = [
            float(out["mars_multi_threshold"][tkey]["top_k_segment_recall"]) * 100.0
            for _, out in seed_runs
        ]
        per_thresh[tkey] = {
            "mean_pct": float(np.mean(vals)),
            "std_pct": float(np.std(vals, ddof=0)),
        }

    return {
        "seeds": [int(s) for s, _ in seed_runs],
        "top_k_segment_recall_mean_pct": float(np.mean(recalls)),
        "top_k_segment_recall_std_pct": float(np.std(recalls, ddof=0)),
        "gain_pp_mean": float(np.mean(gains)),
        "gain_pp_std": float(np.std(gains, ddof=0)),
        "full_coverage_le3_mean": float(np.mean(full_le3)),
        "full_coverage_le3_std": float(np.std(full_le3, ddof=0)),
        "multi_threshold": per_thresh,
        "per_seed": [
            {
                "seed": int(s),
                "top_k_segment_recall_pct": float(out["mars_metrics"]["top_k_segment_recall"]) * 100.0,
                "gain_pp": float(out["top_k_recall_gain_pp"]),
                "full_coverage_le3_count": int(out["mars_metrics"]["full_coverage_le3_count"]),
            }
            for s, out in seed_runs
        ],
    }


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    data_cfg = cfg["data"]
    cand_cfg = cfg.get("candidates", {})

    ann_path = Path(data_cfg["annotations_path"])
    pred_path = Path(data_cfg["predictions_path"])
    if not ann_path.exists() or not pred_path.exists():
        raise FileNotFoundError(
            f"Missing inputs: annotations={ann_path}, predictions={pred_path}. See data/README.md."
        )

    train_cfg = TrainConfig.from_dict(cfg)
    if args.arch is not None:
        train_cfg = replace(train_cfg, arch=args.arch)
    if args.label_mode is not None:
        train_cfg = replace(train_cfg, label_mode=args.label_mode)
    if args.device is not None:
        train_cfg = replace(train_cfg, device=args.device)
    if args.include_detector_prior:
        train_cfg = replace(train_cfg, include_detector_prior=True)
    if args.disable_feature_groups is not None:
        train_cfg = replace(train_cfg, disabled_feature_groups=tuple(args.disable_feature_groups))

    if args.seed is not None and args.seeds is not None:
        raise ValueError("Specify either --seed or --seeds, not both.")
    if args.seeds is not None:
        seed_list = [int(s) for s in args.seeds]
    elif args.seed is not None:
        seed_list = [int(args.seed)]
    else:
        seed_list = [int(train_cfg.seed)]

    queries = load_qvhighlights_annotations(
        ann_path,
        min_gt_moments=int(data_cfg.get("min_gt_moments", 2)),
        default_duration=float(data_cfg.get("default_duration", 150.0)),
    )
    det_preds = load_detector_predictions(pred_path)
    prepared = prepare_dataset(
        queries,
        det_preds,
        candidate_cfg=cand_cfg,
        include_detector_prior=train_cfg.include_detector_prior,
    )

    seed_runs: list[tuple[int, dict[str, Any]]] = []
    for seed in seed_list:
        run_out = run_cross_validation(prepared, replace(train_cfg, seed=seed))
        seed_runs.append((seed, run_out))

    primary_seed, cv_out = seed_runs[0]
    out_dir = Path(args.output_dir or cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    def _build_oof_rows(run_out: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "qid": it.record.qid,
                "vid": it.record.vid,
                "source_video_id": it.record.source_video_id,
                "pred_relevant_windows": [
                    [round(s, 4), round(e, 4), round(sc, 6)]
                    for s, e, sc in run_out["oof_predictions"][it.record.qid]
                ],
            }
            for it in prepared
        ]

    if len(seed_runs) == 1:
        save_jsonl(_build_oof_rows(cv_out), out_dir / "oof_predictions.jsonl")
    else:
        for seed_val, run_out in seed_runs:
            save_jsonl(_build_oof_rows(run_out), out_dir / f"oof_predictions_seed{seed_val}.jsonl")

    payload: dict[str, Any] = {
        "detector_name": cfg.get("detector_name", "unknown"),
        "display_name": cfg.get("display_name", "unknown"),
        "venue": cfg.get("venue", ""),
        "arch": cv_out["arch"],
        "label_mode": cv_out["label_mode"],
        "seed": primary_seed,
        "include_detector_prior": cv_out["include_detector_prior"],
        "disabled_feature_groups": cv_out["disabled_feature_groups"],
        "num_params": cv_out["num_params"],
        "split_summary": cv_out["split_summary"],
        "raw_metrics": cv_out["raw_metrics"],
        "mars_metrics": cv_out["mars_metrics"],
        "raw_multi_threshold": cv_out["raw_multi_threshold"],
        "mars_multi_threshold": cv_out["mars_multi_threshold"],
        "top_k_recall_gain_pp": cv_out["top_k_recall_gain_pp"],
        "bucketed_gains": cv_out["bucketed_gains"],
        "fold_summaries": cv_out["fold_summaries"],
    }
    if len(seed_runs) > 1:
        payload["multi_seed_summary"] = _aggregate_seed_runs(seed_runs)

    save_json(payload, out_dir / "cv_metrics.json")

    raw_rec = cv_out["raw_metrics"]["top_k_segment_recall"] * 100.0
    mars_rec = cv_out["mars_metrics"]["top_k_segment_recall"] * 100.0
    split_sum = cv_out["split_summary"]
    print(
        f"[{payload['display_name']}] 5-Fold GroupKFold CV "
        f"(arch={cv_out['arch']}, label={cv_out['label_mode']})"
    )
    print(
        f"  Queries: {split_sum['num_queries']} | Source videos: {split_sum['num_unique_source_videos']} "
        f"| Params: {cv_out['num_params']:,}"
    )
    print(
        f"  Top-{train_cfg.top_k} Recall @0.3      : "
        f"{raw_rec:.2f}% -> {mars_rec:.2f}% ({cv_out['top_k_recall_gain_pp']:+.2f} pp)"
    )
    for tkey in ("0.5", "0.7"):
        if tkey in cv_out["mars_multi_threshold"]:
            r0 = cv_out["raw_multi_threshold"][tkey]["top_k_segment_recall"] * 100.0
            r1 = cv_out["mars_multi_threshold"][tkey]["top_k_segment_recall"] * 100.0
            print(f"  Top-{train_cfg.top_k} Recall @{tkey}      : {r0:.2f}% -> {r1:.2f}% ({r1 - r0:+.2f} pp)")
    print(
        f"  Full coverage (GT<=3) : "
        f"{cv_out['raw_metrics']['full_coverage_le3_count']} -> "
        f"{cv_out['mars_metrics']['full_coverage_le3_count']}"
    )
    for k in ("2", "3", "4+"):
        bg = cv_out["bucketed_gains"][k]
        print(
            f"  GT={k:<2s} (n={bg['num_queries']:>3d})        : "
            f"{bg['raw_recall']*100:.2f}% -> {bg['mars_recall']*100:.2f}% ({bg['gain_pp']:+.2f} pp)"
        )
    if "multi_seed_summary" in payload:
        ms = payload["multi_seed_summary"]
        print(
            f"  Multi-seed ({len(seed_runs)} seeds)   : "
            f"{ms['top_k_segment_recall_mean_pct']:.2f}% ± {ms['top_k_segment_recall_std_pct']:.2f}% "
            f"(gain {ms['gain_pp_mean']:+.2f} ± {ms['gain_pp_std']:.2f} pp)"
        )
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
