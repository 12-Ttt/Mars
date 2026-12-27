"""Tests verifying zero GT access, exact 25-dim (6/5/5/5/4) layout, and cross-scale symmetry."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from src.candidates import (
    Candidate,
    compute_cross_scale_stats,
    compute_multiscale_saliency,
    extract_scale_peaks,
    generate_candidates,
    normalize_saliency_curve,
)
from src.features import (
    DYNAMIC_FEATURE_DIM,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    STATIC_FEATURE_DIM,
    TOTAL_FEATURE_DIM,
    StaticFeatureScaler,
    assemble_features,
    compute_union_duration,
    extract_dynamic_features,
    extract_static_features,
    get_active_feature_indices,
)
from src.infer import greedy_rerank_query
from src.matching import compute_tiou

_FORBIDDEN = ("gt", "ground_truth", "relevant_window", "target", "label")


def _sample_candidates() -> list[Candidate]:
    return [
        Candidate(10.0, 24.0, 0.85, 1.0, 3.0, 0.80, 0.55, 0.72, 0.08),
        Candidate(26.0, 38.0, 0.00, 0.0, 4.0, 0.72, 0.61, 0.68, 0.05),
        Candidate(12.0, 26.0, 0.70, 1.0, 2.0, 0.65, 0.40, 0.60, 0.11),
        Candidate(90.0, 106.0, 0.00, 0.0, 3.0, 0.75, 0.52, 0.64, 0.04),
    ]


def test_feature_and_inference_apis_take_no_gt() -> None:
    for fn in (generate_candidates, extract_static_features, extract_dynamic_features, greedy_rerank_query):
        for param in inspect.signature(fn).parameters:
            assert not any(k in param.lower() for k in _FORBIDDEN), f"Unexpected GT param {param!r} in {fn.__name__}"


def test_feature_group_dims_match_6_5_5_5_4() -> None:
    assert STATIC_FEATURE_DIM == 21
    assert DYNAMIC_FEATURE_DIM == 4
    assert TOTAL_FEATURE_DIM == 25
    assert len(FEATURE_NAMES) == 25

    flat = [i for idxs in FEATURE_GROUPS.values() for i in idxs]
    assert sorted(flat) == list(range(25))
    assert len(FEATURE_GROUPS["saliency"]) == 6
    assert len(FEATURE_GROUPS["boundary"]) == 5
    assert len(FEATURE_GROUPS["temporal"]) == 5
    assert len(FEATURE_GROUPS["cross_scale"]) == 5
    assert len(FEATURE_GROUPS["dynamic_set"]) == 4


def test_step1_dynamic_features_zeroed() -> None:
    cands = _sample_candidates()
    dyn = extract_dynamic_features(cands, selected_segments=[], video_duration=150.0)
    assert dyn.shape == (len(cands), 4)
    assert np.all(dyn == 0.0)


def test_dynamic_dim4_merges_overlapping_intervals() -> None:
    cands = _sample_candidates()
    # [10, 30] U [20, 40] = [10, 40] (30s) plus [100, 120] (20s) -> 50s / 150s, not 60s / 150s
    selected = [(10.0, 30.0), (20.0, 40.0), (100.0, 120.0)]
    assert compute_union_duration(selected, video_duration=150.0) == pytest.approx(50.0)
    assert compute_union_duration([(10.0, 40.0), (15.0, 25.0)], video_duration=150.0) == pytest.approx(30.0)

    dyn = extract_dynamic_features(cands, selected, video_duration=150.0, adjacency_gap_sec=4.0)
    assert np.allclose(dyn[:, 3], 50.0 / 150.0, atol=1e-6)
    assert dyn[0, 0] == pytest.approx(14.0 / 20.0, abs=1e-5)
    assert dyn[0, 1] == pytest.approx((14.0 / 20.0 + 4.0 / 30.0) / 3.0, abs=1e-5)
    assert dyn[3, 2] == pytest.approx(1.0)


def test_static_features_and_detector_prior_ablation_toggle() -> None:
    cands = _sample_candidates()
    sal = np.linspace(0.0, 1.0, 75, dtype=np.float32)
    sf = extract_static_features(cands, sal, video_duration=150.0, clip_duration=2.0)
    df = extract_dynamic_features(cands, [(10.0, 24.0)], video_duration=150.0)

    assert sf.shape == (len(cands), 21)
    assert np.all(np.isfinite(sf))
    assert assemble_features(sf, df).shape == (len(cands), 25)

    assert len(get_active_feature_indices(["dynamic_set"])) == 21
    assert len(get_active_feature_indices(["cross_scale"])) == 20
    assert len(get_active_feature_indices(["boundary"])) == 20

    # optional 2-dim detector prior ablation switch
    sf_prior = extract_static_features(
        cands, sal, video_duration=150.0, clip_duration=2.0, include_detector_prior=True
    )
    assert sf_prior.shape == (len(cands), 23)
    assert np.allclose(sf_prior[:, 21], [0.85, 0.0, 0.70, 0.0])
    assert np.allclose(sf_prior[:, 22], [1.0, 0.0, 1.0, 0.0])
    idx_prior = get_active_feature_indices(include_detector_prior=True)
    assert len(idx_prior) == 27
    assert assemble_features(sf_prior, df, active_indices=idx_prior).shape == (len(cands), 27)

    scaler = StaticFeatureScaler().fit([sf])
    assert np.all(np.isfinite(scaler.transform(sf)))

    # empty 23-dim matrix fallback must preserve column count instead of hardcoding 21
    empty_scaler = StaticFeatureScaler().fit([np.zeros((0, 23), dtype=np.float32)])
    assert empty_scaler.mean_ is not None and empty_scaler.mean_.shape == (23,)
    assert empty_scaler.std_ is not None and empty_scaler.std_.shape == (23,)


def test_cross_scale_stats_source_symmetry() -> None:
    """Verify Top-1 self-match exclusion across coincident and non-coincident candidate spans."""
    rng = np.random.default_rng(19)
    sal = np.clip(0.12 + rng.normal(0.0, 0.04, size=75), 0.0, 1.0).astype(np.float32)
    sal[10:16] = np.array([0.55, 0.78, 0.92, 0.86, 0.71, 0.50], dtype=np.float32)
    sal[42:49] = np.array([0.48, 0.65, 0.85, 0.96, 0.80, 0.64, 0.44], dtype=np.float32)

    scales = (2, 4, 6, 8, 12)
    sal_norm = normalize_saliency_curve(sal)
    win_curves, aligned_curves = compute_multiscale_saliency(sal_norm, scales)
    peaks_by_scale = {
        s: extract_scale_peaks(win_curves[s], scale_clips=s, clip_duration=2.0, video_duration=150.0)
        for s in scales
    }

    def _assert_matches_excl_top1(span: tuple[float, float]) -> tuple[float, float, float, float, float]:
        best_per_scale = [
            max((compute_tiou(span, (p[0], p[1])) for p in peaks_by_scale[s]), default=0.0)
            for s in scales
        ]
        other_scales = sorted(best_per_scale, reverse=True)[1:]
        stats = compute_cross_scale_stats(
            span[0], span[1], peaks_by_scale, aligned_curves, scales, clip_duration=2.0, scale_support_iou=0.5
        )
        assert stats[0] == pytest.approx(float(sum(1 for v in other_scales if v >= 0.5)))
        assert stats[1] == pytest.approx(other_scales[0], abs=1e-6)
        assert stats[2] == pytest.approx(float(np.mean(other_scales)), abs=1e-6)
        return stats

    # 1. Coincident span: saliency peak vs identical detector box
    ps, pe, _ = peaks_by_scale[6][0]
    peak_stats = _assert_matches_excl_top1((ps, pe))
    assert peak_stats[1] < 1.0

    sal_only_pool = generate_candidates([], sal, video_duration=150.0, merge_iou_threshold=0.99)
    det_pool = generate_candidates([(ps, pe, 0.91)], sal, video_duration=150.0, merge_iou_threshold=0.99)
    sal_match = next(c for c in sal_only_pool if abs(c.start - ps) < 1e-6 and abs(c.end - pe) < 1e-6)
    det_match = next(c for c in det_pool if abs(c.start - ps) < 1e-6 and abs(c.end - pe) < 1e-6)

    assert det_match.source_flag == 1.0 and sal_match.source_flag == 0.0
    assert det_match.n_supporting_scales == pytest.approx(sal_match.n_supporting_scales)
    assert det_match.cross_scale_max_tiou == pytest.approx(sal_match.cross_scale_max_tiou)
    assert det_match.cross_scale_mean_tiou == pytest.approx(sal_match.cross_scale_mean_tiou)
    assert det_match.cross_scale_sal_mean == pytest.approx(sal_match.cross_scale_sal_mean)
    assert det_match.cross_scale_sal_std == pytest.approx(sal_match.cross_scale_sal_std)

    # 2. Non-coincident detector span offset from saliency peaks (tIoU < 0.75 so it stays unmerged)
    offset_span = (ps + 3.0, pe + 3.0)
    offset_stats = _assert_matches_excl_top1(offset_span)
    offset_pool = generate_candidates([(offset_span[0], offset_span[1], 0.88)], sal, video_duration=150.0)
    offset_cand = next(
        c for c in offset_pool if abs(c.start - offset_span[0]) < 1e-6 and abs(c.end - offset_span[1]) < 1e-6
    )
    assert offset_cand.n_supporting_scales == pytest.approx(offset_stats[0])
    assert offset_cand.cross_scale_max_tiou == pytest.approx(offset_stats[1])
    assert offset_cand.cross_scale_mean_tiou == pytest.approx(offset_stats[2])
