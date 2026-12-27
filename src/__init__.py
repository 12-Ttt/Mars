"""MARS package exports with lazy PyTorch imports so light utilities run without torch."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Candidate": ("src.candidates", "Candidate"),
    "compute_cross_scale_stats": ("src.candidates", "compute_cross_scale_stats"),
    "generate_candidates": ("src.candidates", "generate_candidates"),
    "normalize_saliency_curve": ("src.candidates", "normalize_saliency_curve"),
    "DETECTOR_PRIOR_NAMES": ("src.features", "DETECTOR_PRIOR_NAMES"),
    "DYNAMIC_FEATURE_DIM": ("src.features", "DYNAMIC_FEATURE_DIM"),
    "FEATURE_GROUPS": ("src.features", "FEATURE_GROUPS"),
    "FEATURE_NAMES": ("src.features", "FEATURE_NAMES"),
    "STATIC_FEATURE_DIM": ("src.features", "STATIC_FEATURE_DIM"),
    "StaticFeatureScaler": ("src.features", "StaticFeatureScaler"),
    "TOTAL_FEATURE_DIM": ("src.features", "TOTAL_FEATURE_DIM"),
    "assemble_features": ("src.features", "assemble_features"),
    "compute_union_duration": ("src.features", "compute_union_duration"),
    "extract_dynamic_features": ("src.features", "extract_dynamic_features"),
    "extract_static_features": ("src.features", "extract_static_features"),
    "get_active_feature_indices": ("src.features", "get_active_feature_indices"),
    "greedy_rerank_query": ("src.infer", "greedy_rerank_query"),
    "select_next_with_nms": ("src.infer", "select_next_with_nms"),
    "VALID_LABEL_MODES": ("src.matching", "VALID_LABEL_MODES"),
    "bipartite_match_count": ("src.matching", "bipartite_match_count"),
    "bipartite_match_score": ("src.matching", "bipartite_match_score"),
    "compute_candidate_targets": ("src.matching", "compute_candidate_targets"),
    "compute_tiou": ("src.matching", "compute_tiou"),
    "compute_tiou_matrix": ("src.matching", "compute_tiou_matrix"),
    "evaluate_dataset": ("src.metrics", "evaluate_dataset"),
    "evaluate_multi_threshold": ("src.metrics", "evaluate_multi_threshold"),
    "ListNetLoss": ("src.model", "ListNetLoss"),
    "ListwiseSetReranker": ("src.model", "ListwiseSetReranker"),
    "SetAttentionReranker": ("src.model", "SetAttentionReranker"),
    "VALID_ARCHITECTURES": ("src.model", "VALID_ARCHITECTURES"),
    "build_reranker": ("src.model", "build_reranker"),
    "DetectorPrediction": ("src.splits", "DetectorPrediction"),
    "QueryRecord": ("src.splits", "QueryRecord"),
    "create_group_kfold_splits": ("src.splits", "create_group_kfold_splits"),
    "extract_source_video_id": ("src.splits", "extract_source_video_id"),
    "filter_multi_moment_queries": ("src.splits", "filter_multi_moment_queries"),
    "load_detector_predictions": ("src.splits", "load_detector_predictions"),
    "load_qvhighlights_annotations": ("src.splits", "load_qvhighlights_annotations"),
    "verify_no_video_leakage": ("src.splits", "verify_no_video_leakage"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
