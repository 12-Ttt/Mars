"""Evaluation metrics for Top-K segment recall, multi-threshold, buckets, and attribution."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.matching import bipartite_match_count, compute_tiou_matrix
from src.splits import QueryRecord


def _bucket_label(num_gt: int) -> str:
    if num_gt <= 2:
        return "2"
    if num_gt == 3:
        return "3"
    return "4+"


def evaluate_query_predictions(
    preds: Sequence[object],
    gt_windows: Sequence[tuple[float, float]],
    top_k: int | None = 3,
    tiou_threshold: float = 0.3,
) -> dict[str, Any]:
    sliced = list(preds[:top_k]) if top_k is not None else list(preds)
    n_gt = len(gt_windows)
    matched = bipartite_match_count(sliced, gt_windows, tiou_threshold=tiou_threshold)
    return {
        "matched_gt": int(matched),
        "num_gt": int(n_gt),
        "num_pred": int(len(sliced)),
        "query_recall": float(matched / n_gt) if n_gt > 0 else 0.0,
        "is_full_coverage": bool(n_gt > 0 and matched == n_gt),
    }


def evaluate_dataset(
    queries: Sequence[QueryRecord],
    predictions_by_qid: Mapping[int, Sequence[object]],
    top_k: int | None = 3,
    tiou_threshold: float = 0.3,
) -> dict[str, Any]:
    """Compute micro/macro recall, GT<=3 full coverage, and GT-bucket breakdown."""
    total_gt = 0
    total_matched = 0
    total_preds = 0
    macro_recalls: list[float] = []
    le3_total = 0
    le3_full = 0
    all_full = 0

    buckets: dict[str, dict[str, Any]] = {
        k: {"num_queries": 0, "total_gt": 0, "matched_gt": 0, "recalls": []}
        for k in ("2", "3", "4+")
    }

    for q in queries:
        res = evaluate_query_predictions(
            predictions_by_qid.get(q.qid, ()), q.gt_windows, top_k=top_k, tiou_threshold=tiou_threshold
        )
        total_gt += res["num_gt"]
        total_matched += res["matched_gt"]
        total_preds += res["num_pred"]
        macro_recalls.append(res["query_recall"])

        if res["is_full_coverage"]:
            all_full += 1
        if res["num_gt"] <= 3:
            le3_total += 1
            if res["is_full_coverage"]:
                le3_full += 1

        b = buckets[_bucket_label(res["num_gt"])]
        b["num_queries"] += 1
        b["total_gt"] += res["num_gt"]
        b["matched_gt"] += res["matched_gt"]
        b["recalls"].append(res["query_recall"])

    n_q = len(queries)
    bucket_summary = {
        k: {
            "num_queries": int(v["num_queries"]),
            "total_gt": int(v["total_gt"]),
            "matched_gt": int(v["matched_gt"]),
            "segment_recall": float(v["matched_gt"] / v["total_gt"]) if v["total_gt"] > 0 else 0.0,
            "macro_recall": float(np.mean(v["recalls"])) if v["recalls"] else 0.0,
        }
        for k, v in buckets.items()
    }

    return {
        "num_queries": int(n_q),
        "total_gt_segments": int(total_gt),
        "total_matched_segments": int(total_matched),
        "top_k": top_k,
        "tiou_threshold": float(tiou_threshold),
        "top_k_segment_recall": float(total_matched / total_gt) if total_gt > 0 else 0.0,
        "top_k_macro_recall": float(np.mean(macro_recalls)) if macro_recalls else 0.0,
        "full_coverage_le3_count": int(le3_full),
        "full_coverage_le3_total": int(le3_total),
        "full_coverage_le3_rate": float(le3_full / le3_total) if le3_total > 0 else 0.0,
        "full_coverage_all_count": int(all_full),
        "full_coverage_all_rate": float(all_full / n_q) if n_q > 0 else 0.0,
        "avg_predicted_moments": float(total_preds / n_q) if n_q > 0 else 0.0,
        "avg_gt_moments": float(total_gt / n_q) if n_q > 0 else 0.0,
        "bucketed_recall": bucket_summary,
    }


def evaluate_multi_threshold(
    queries: Sequence[QueryRecord],
    predictions_by_qid: Mapping[int, Sequence[object]],
    top_k: int | None = 3,
    thresholds: Sequence[float] = (0.3, 0.5, 0.7),
) -> dict[str, dict[str, Any]]:
    """Evaluate segment recall and full-coverage counts across multiple tIoU thresholds."""
    results: dict[str, dict[str, Any]] = {}
    for thresh in thresholds:
        key = f"{float(thresh):g}"
        m = evaluate_dataset(
            queries,
            predictions_by_qid,
            top_k=top_k,
            tiou_threshold=float(thresh),
        )
        results[key] = {
            "top_k_segment_recall": m["top_k_segment_recall"],
            "top_k_macro_recall": m["top_k_macro_recall"],
            "full_coverage_le3_count": m["full_coverage_le3_count"],
            "full_coverage_le3_rate": m["full_coverage_le3_rate"],
        }
    return results


def compute_bucketed_gains(
    raw_metrics: Mapping[str, Any],
    reranked_metrics: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    gains: dict[str, dict[str, float]] = {}
    for k in ("2", "3", "4+"):
        r0 = float(raw_metrics["bucketed_recall"][k]["segment_recall"])
        r1 = float(reranked_metrics["bucketed_recall"][k]["segment_recall"])
        gains[k] = {
            "raw_recall": r0,
            "mars_recall": r1,
            "gain_pp": (r1 - r0) * 100.0,
            "num_queries": int(raw_metrics["bucketed_recall"][k]["num_queries"]),
        }
    return gains


def _has_any_hit(
    segments: Sequence[object],
    gt_windows: Sequence[tuple[float, float]],
    tiou_threshold: float,
) -> bool:
    if len(segments) == 0 or len(gt_windows) == 0:
        return False
    return bool(float(compute_tiou_matrix(segments, gt_windows).max()) >= tiou_threshold)


def diagnose_miss_attribution(
    queries: Sequence[QueryRecord],
    raw_preds_by_qid: Mapping[int, Sequence[object]],
    completed_candidates_by_qid: Mapping[int, Sequence[object]],
    reranked_preds_by_qid: Mapping[int, Sequence[object]] | None = None,
    top_k_miss: int = 10,
    top_k_eval: int = 3,
    tiou_threshold: float = 0.3,
) -> dict[str, Any]:
    """Separate Top-10 all-missed queries into recoverable ranking misses vs perception bound."""
    missed_qids: list[int] = []
    recoverable_qids: list[int] = []
    bound_qids: list[int] = []
    first_hit_qids: list[int] = []

    for q in queries:
        raw_top = list(raw_preds_by_qid.get(q.qid, ()))[:top_k_miss]
        if _has_any_hit(raw_top, q.gt_windows, tiou_threshold):
            continue

        missed_qids.append(q.qid)
        if _has_any_hit(completed_candidates_by_qid.get(q.qid, ()), q.gt_windows, tiou_threshold):
            recoverable_qids.append(q.qid)
        else:
            bound_qids.append(q.qid)

        if reranked_preds_by_qid is not None:
            reranked_top = list(reranked_preds_by_qid.get(q.qid, ()))[:top_k_eval]
            if _has_any_hit(reranked_top, q.gt_windows, tiou_threshold):
                first_hit_qids.append(q.qid)

    n_missed = len(missed_qids)
    n_rec = len(recoverable_qids)
    out: dict[str, Any] = {
        "total_queries": len(queries),
        "top_k_miss": int(top_k_miss),
        "top_k_eval": int(top_k_eval),
        "tiou_threshold": float(tiou_threshold),
        "top10_all_missed": n_missed,
        "recoverable_after_completion": n_rec,
        "perception_upper_bound": len(bound_qids),
        "recoverable_rate": float(n_rec / n_missed) if n_missed > 0 else 0.0,
        "top10_all_missed_qids": missed_qids,
        "recoverable_qids": recoverable_qids,
        "perception_upper_bound_qids": bound_qids,
    }
    if reranked_preds_by_qid is not None:
        out["first_hit_top3_after_rerank"] = len(first_hit_qids)
        out["rescue_rate_among_recoverable"] = float(len(first_hit_qids) / n_rec) if n_rec > 0 else 0.0
        out["first_hit_top3_qids"] = first_hit_qids
    return out
