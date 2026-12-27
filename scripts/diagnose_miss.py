#!/usr/bin/env python3
"""Decompose Top-10 all-missed queries into ranking misses vs perception upper bound."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import diagnose_miss_attribution
from src.splits import (
    load_detector_predictions,
    load_jsonl,
    load_qvhighlights_annotations,
    load_yaml,
    save_json,
)
from src.trainer import prepare_dataset


def _load_oof_preds(path: Path) -> dict[int, list[tuple[float, float, float]]]:
    preds: dict[int, list[tuple[float, float, float]]] = {}
    for row in load_jsonl(path):
        windows = row.get("pred_relevant_windows", row.get("pred_windows", []))
        preds[int(row["qid"])] = [
            (float(w[0]), float(w[1]), float(w[2]) if len(w) >= 3 else 0.0) for w in windows
        ]
    return preds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-moment Top-10 miss attribution.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--reranked-preds", type=str, default=None)
    parser.add_argument("--top-k-miss", type=int, default=10)
    parser.add_argument("--top-k-eval", type=int, default=3)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    data_cfg = cfg["data"]
    cand_cfg = cfg.get("candidates", {})
    train_cfg = cfg.get("training", {})

    ann_path = Path(data_cfg["annotations_path"])
    pred_path = Path(data_cfg["predictions_path"])
    if not ann_path.exists() or not pred_path.exists():
        raise FileNotFoundError(
            f"Missing inputs: annotations={ann_path}, predictions={pred_path}. See data/README.md."
        )

    queries = load_qvhighlights_annotations(
        ann_path,
        min_gt_moments=int(data_cfg.get("min_gt_moments", 2)),
        default_duration=float(data_cfg.get("default_duration", 150.0)),
    )
    det_preds = load_detector_predictions(pred_path)
    prepared = prepare_dataset(queries, det_preds, candidate_cfg=cand_cfg)

    raw_by_qid = {it.record.qid: it.raw_predictions for it in prepared}
    cands_by_qid = {it.record.qid: it.candidates for it in prepared}

    out_dir = Path(cfg.get("output_dir", "outputs"))
    reranked_path = Path(args.reranked_preds) if args.reranked_preds else out_dir / "oof_predictions.jsonl"
    reranked_by_qid = _load_oof_preds(reranked_path) if reranked_path.exists() else None

    report = diagnose_miss_attribution(
        queries,
        raw_by_qid,
        cands_by_qid,
        reranked_preds_by_qid=reranked_by_qid,
        top_k_miss=args.top_k_miss,
        top_k_eval=args.top_k_eval,
        tiou_threshold=float(train_cfg.get("tiou_threshold", 0.3)),
    )
    avg_cands = sum(len(it.candidates) for it in prepared) / max(len(prepared), 1)
    report["detector_name"] = cfg.get("detector_name", "unknown")
    report["display_name"] = cfg.get("display_name", report["detector_name"])
    report["avg_candidates_per_query"] = avg_cands

    out_path = Path(args.output) if args.output else out_dir / "attribution_metrics.json"
    save_json(report, out_path)

    print(f"[{report['display_name']}] Miss Attribution")
    print(f"  Multi-moment queries     : {report['total_queries']}")
    print(f"  Avg candidates / query   : {avg_cands:.1f}")
    print(f"  Top-{args.top_k_miss} all-missed        : {report['top10_all_missed']}")
    print(
        f"  Recoverable (saliency)   : {report['recoverable_after_completion']} "
        f"({report['recoverable_rate'] * 100.0:.1f}%)"
    )
    print(f"  Perception upper bound   : {report['perception_upper_bound']}")
    if "first_hit_top3_after_rerank" in report:
        print(
            f"  First hit Top-{args.top_k_eval} (MARS)  : "
            f"{report['first_hit_top3_after_rerank']} / {report['recoverable_after_completion']}"
        )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
