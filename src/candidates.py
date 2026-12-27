"""Multi-scale 2s saliency peak extraction and candidate pool completion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.signal import find_peaks

from src.matching import compute_tiou


@dataclass(frozen=True)
class Candidate:
    start: float
    end: float
    detector_score: float
    source_flag: float  # 1.0 if detector-sourced/merged, 0.0 if saliency-only
    n_supporting_scales: float
    cross_scale_max_tiou: float
    cross_scale_mean_tiou: float
    cross_scale_sal_mean: float
    cross_scale_sal_std: float


def normalize_saliency_curve(saliency_scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Min-max normalize per-video clip saliency to [0, 1] across detector logit scales."""
    arr = np.asarray(saliency_scores, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    s_min = float(arr.min())
    span = float(arr.max()) - s_min
    if span <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - s_min) / span).astype(np.float32)


def compute_multiscale_saliency(
    sal_norm: np.ndarray,
    window_scales: Sequence[int] = (2, 4, 6, 8, 12),
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Aggregate 2s clip saliency across window scales via prefix sums."""
    length = int(sal_norm.size)
    window_curves: dict[int, np.ndarray] = {}
    aligned_curves: dict[int, np.ndarray] = {}
    if length == 0:
        for s in window_scales:
            window_curves[int(s)] = np.zeros(0, dtype=np.float32)
            aligned_curves[int(s)] = np.zeros(0, dtype=np.float32)
        return window_curves, aligned_curves

    prefix = np.concatenate(([0.0], np.cumsum(sal_norm, dtype=np.float64)))
    idx_grid = np.arange(length, dtype=np.int64)
    ones_prefix = np.arange(length + 1, dtype=np.float64)

    for raw_scale in window_scales:
        scale = int(raw_scale)
        w = max(1, min(scale, length))
        window_curves[scale] = ((prefix[w:] - prefix[:-w]) / float(w)).astype(np.float32)

        half_l = w // 2
        half_r = w - half_l
        left = np.maximum(0, idx_grid - half_l)
        right = np.minimum(length, idx_grid + half_r)
        counts = np.maximum(1.0, ones_prefix[right] - ones_prefix[left])
        aligned_curves[scale] = ((prefix[right] - prefix[left]) / counts).astype(np.float32)

    return window_curves, aligned_curves


def extract_scale_peaks(
    window_scores: np.ndarray,
    scale_clips: int,
    clip_duration: float = 2.0,
    video_duration: float = 150.0,
    max_peaks_per_scale: int = 5,
    min_peak_distance: int = 2,
    prominence: float = 0.05,
) -> list[tuple[float, float, float]]:
    """Extract top local maxima from one scale curve, including video boundaries."""
    n_win = int(window_scores.size)
    if n_win == 0:
        return []
    if n_win == 1:
        peak_indices = [0]
    else:
        peaks, _ = find_peaks(
            window_scores,
            distance=max(1, int(min_peak_distance)),
            prominence=max(0.0, float(prominence)),
        )
        peak_set = {int(i) for i in peaks.tolist()}

        # find_peaks skips endpoints; add start/end windows when strictly above neighbor
        if window_scores[0] > window_scores[1] + prominence * 0.5:
            peak_set.add(0)
        if window_scores[-1] > window_scores[-2] + prominence * 0.5:
            peak_set.add(n_win - 1)
        if not peak_set:
            peak_set.add(int(np.argmax(window_scores)))

        ordered = sorted(peak_set, key=lambda i: float(window_scores[i]), reverse=True)
        peak_indices = []
        for idx in ordered:
            if all(abs(idx - kept) >= min_peak_distance for kept in peak_indices):
                peak_indices.append(idx)
            if len(peak_indices) >= max_peaks_per_scale:
                break

    out: list[tuple[float, float, float]] = []
    for idx in peak_indices:
        s = float(idx) * clip_duration
        e = min(video_duration, float(idx + scale_clips) * clip_duration)
        if e > s:
            out.append((s, e, float(window_scores[idx])))
    return out


def compute_cross_scale_stats(
    start: float,
    end: float,
    peaks_by_scale: dict[int, list[tuple[float, float, float]]],
    aligned_curves: dict[int, np.ndarray],
    window_scales: Sequence[int],
    clip_duration: float,
    scale_support_iou: float,
) -> tuple[float, float, float, float, float]:
    """Source-symmetric cross-scale statistics excluding the Top-1 self-match scale.

    After computing the best tIoU per scale and sorting descending, drops the
    highest-overlap (Top-1) scale and computes cross_scale_max_tiou,
    cross_scale_mean_tiou, and n_supporting_scales over ranked[1:] so saliency
    peaks and detector boxes share the exact same reference distribution.
    """
    span = (start, end)
    best_per_scale: list[float] = []
    for scale in window_scales:
        scale_peaks = peaks_by_scale.get(int(scale), [])
        best = max((compute_tiou(span, (p[0], p[1])) for p in scale_peaks), default=0.0)
        best_per_scale.append(float(best))

    ranked = sorted(best_per_scale, reverse=True)
    # exclude Top-1 scale to remove 1.0 self-match bias symmetrically across all sources
    other_scales = ranked[1:] if len(ranked) >= 2 else ranked
    supporting = sum(1 for v in other_scales if v >= scale_support_iou)
    max_tiou = other_scales[0] if other_scales else 0.0
    mean_tiou = float(np.mean(other_scales)) if other_scales else 0.0

    center_sec = 0.5 * (start + end)
    sal_vals: list[float] = []
    for scale in window_scales:
        curve = aligned_curves.get(int(scale))
        if curve is not None and curve.size > 0:
            c_idx = int(np.clip(int(center_sec // clip_duration), 0, curve.size - 1))
            sal_vals.append(float(curve[c_idx]))
    sal_mean = float(np.mean(sal_vals)) if sal_vals else 0.0
    sal_std = float(np.std(sal_vals)) if len(sal_vals) > 1 else 0.0

    return float(supporting), float(max_tiou), float(mean_tiou), sal_mean, sal_std


def generate_candidates(
    raw_predictions: Sequence[tuple[float, float, float]],
    saliency_scores: Sequence[float] | np.ndarray,
    video_duration: float = 150.0,
    clip_duration: float = 2.0,
    window_scales: Sequence[int] = (2, 4, 6, 8, 12),
    detector_top_m: int = 10,
    max_peaks_per_scale: int = 5,
    min_peak_distance: int = 2,
    peak_prominence: float = 0.05,
    scale_support_iou: float = 0.5,
    merge_iou_threshold: float = 0.75,
    max_candidates: int = 30,
) -> list[Candidate]:
    """Merge detector Top-M proposals with multi-scale saliency peak proposals."""
    sal_norm = normalize_saliency_curve(saliency_scores)
    window_curves, aligned_curves = compute_multiscale_saliency(sal_norm, window_scales)

    peaks_by_scale: dict[int, list[tuple[float, float, float]]] = {}
    all_peaks: list[tuple[float, float, float]] = []
    for scale in window_scales:
        s_int = int(scale)
        peaks = extract_scale_peaks(
            window_curves[s_int],
            scale_clips=s_int,
            clip_duration=clip_duration,
            video_duration=video_duration,
            max_peaks_per_scale=max_peaks_per_scale,
            min_peak_distance=min_peak_distance,
            prominence=peak_prominence,
        )
        peaks_by_scale[s_int] = peaks
        all_peaks.extend(peaks)

    raw_pool: list[Candidate] = []
    sorted_preds = sorted(raw_predictions, key=lambda x: float(x[2]), reverse=True)
    for start, end, score in sorted_preds[:detector_top_m]:
        s = max(0.0, min(float(start), video_duration))
        e = max(0.0, min(float(end), video_duration))
        if e <= s:
            continue
        n_sup, max_t, mean_t, sal_m, sal_sd = compute_cross_scale_stats(
            s, e, peaks_by_scale, aligned_curves, window_scales, clip_duration, scale_support_iou
        )
        raw_pool.append(Candidate(s, e, float(score), 1.0, n_sup, max_t, mean_t, sal_m, sal_sd))

    all_peaks.sort(key=lambda x: x[2], reverse=True)
    for s, e, _ in all_peaks:
        n_sup, max_t, mean_t, sal_m, sal_sd = compute_cross_scale_stats(
            s, e, peaks_by_scale, aligned_curves, window_scales, clip_duration, scale_support_iou
        )
        raw_pool.append(Candidate(float(s), float(e), 0.0, 0.0, n_sup, max_t, mean_t, sal_m, sal_sd))

    # Deduplicate overlapping boxes while keeping detector boundaries and max cross-scale support
    merged: list[Candidate] = []
    for cand in raw_pool:
        best_idx: int | None = None
        best_iou = 0.0
        for idx, ex in enumerate(merged):
            iou = compute_tiou(cand, ex)
            if iou >= merge_iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx is not None:
            ex = merged[best_idx]
            merged[best_idx] = Candidate(
                start=ex.start,
                end=ex.end,
                detector_score=max(ex.detector_score, cand.detector_score),
                source_flag=max(ex.source_flag, cand.source_flag),
                n_supporting_scales=max(ex.n_supporting_scales, cand.n_supporting_scales),
                cross_scale_max_tiou=max(ex.cross_scale_max_tiou, cand.cross_scale_max_tiou),
                cross_scale_mean_tiou=max(ex.cross_scale_mean_tiou, cand.cross_scale_mean_tiou),
                cross_scale_sal_mean=ex.cross_scale_sal_mean,
                cross_scale_sal_std=ex.cross_scale_sal_std,
            )
        elif len(merged) < max_candidates:
            merged.append(cand)

    return merged
