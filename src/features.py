"""25-dim inference-safe features: 21 static (6+5+5+5) + 4 dynamic set dims."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.candidates import Candidate, normalize_saliency_curve
from src.matching import compute_tiou

FEATURE_GROUPS: dict[str, list[int]] = {
    "saliency": [0, 1, 2, 3, 4, 5],
    "boundary": [6, 7, 8, 9, 10],
    "temporal": [11, 12, 13, 14, 15],
    "cross_scale": [16, 17, 18, 19, 20],
    "dynamic_set": [21, 22, 23, 24],
}

FEATURE_NAMES: tuple[str, ...] = (
    # saliency (6)
    "sal_peak",
    "sal_mean",
    "sal_peak_width",
    "sal_prominence",
    "sal_percentile_rank",
    "sal_ratio_to_video_mean",
    # boundary (5)
    "start_slope",
    "end_slope",
    "left_jump_ratio",
    "right_drop_ratio",
    "inside_outside_contrast",
    # temporal (5)
    "norm_start",
    "norm_end",
    "norm_center",
    "duration_ratio",
    "log_duration",
    # cross_scale (5)
    "n_supporting_scales",
    "cross_scale_max_tiou",
    "cross_scale_mean_tiou",
    "cross_scale_sal_mean",
    "cross_scale_sal_std",
    # dynamic_set (4)
    "max_iou_selected",
    "mean_iou_selected",
    "is_adjacent_selected",
    "selected_union_duration_ratio",
)

DETECTOR_PRIOR_NAMES: tuple[str, ...] = ("detector_score", "source_flag")

STATIC_FEATURE_DIM = 21
DYNAMIC_FEATURE_DIM = 4
TOTAL_FEATURE_DIM = 25

_RATIO_EPS = 0.05


def _as_span(seg: object) -> tuple[float, float]:
    if hasattr(seg, "start") and hasattr(seg, "end"):
        return (float(seg.start), float(seg.end))
    return (float(seg[0]), float(seg[1]))  # type: ignore[index]


def compute_union_duration(
    segments: Sequence[object],
    video_duration: float | None = None,
) -> float:
    """Merge overlapping spans before summing total covered duration."""
    intervals: list[tuple[float, float]] = []
    for seg in segments:
        s, e = _as_span(seg)
        if video_duration is not None:
            s = max(0.0, min(s, video_duration))
            e = max(0.0, min(e, video_duration))
        if e > s:
            intervals.append((s, e))

    if not intervals:
        return 0.0

    intervals.sort(key=lambda x: (x[0], x[1]))
    cur_s, cur_e = intervals[0]
    total = 0.0
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return float(total)


def _interval_gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, max(a[0], b[0]) - min(a[1], b[1]))


def extract_static_features(
    candidates: Sequence[Candidate],
    saliency_scores: Sequence[float] | np.ndarray,
    video_duration: float,
    clip_duration: float = 2.0,
    include_detector_prior: bool = False,
) -> np.ndarray:
    """Extract 21 static features (or 23 with optional detector_score and source_flag prior)."""
    n_cands = len(candidates)
    out_dim = STATIC_FEATURE_DIM + (len(DETECTOR_PRIOR_NAMES) if include_detector_prior else 0)
    feats = np.zeros((n_cands, out_dim), dtype=np.float32)
    if n_cands == 0:
        return feats

    safe_dur = max(float(video_duration), 1e-6)
    sal_norm = normalize_saliency_curve(saliency_scores)
    n_clips = int(sal_norm.size)
    vid_mean = float(sal_norm.mean()) if n_clips > 0 else 0.0
    vid_sum = float(sal_norm.sum()) if n_clips > 0 else 0.0

    for idx, cand in enumerate(candidates):
        s = max(0.0, min(float(cand.start), safe_dur))
        e = max(s, min(float(cand.end), safe_dur))
        dur = max(0.0, e - s)

        if n_clips > 0:
            si = int(np.clip(int(np.floor(s / clip_duration)), 0, n_clips - 1))
            ei = int(np.clip(int(np.ceil(e / clip_duration)), si + 1, n_clips))
            seg_sal = sal_norm[si:ei]

            sal_peak = float(seg_sal.max())
            sal_mean = float(seg_sal.mean())
            peak_idx = si + int(np.argmax(seg_sal))

            ctx = max(3, ei - si)
            left_min = float(sal_norm[max(0, si - ctx) : peak_idx + 1].min())
            right_min = float(sal_norm[peak_idx : min(n_clips, ei + ctx)].min())
            valley_ref = max(left_min, right_min)
            sal_prom = max(0.0, sal_peak - valley_ref)

            half_h = valley_ref + 0.5 * sal_prom
            wl = peak_idx
            while wl > 0 and sal_norm[wl - 1] >= half_h:
                wl -= 1
            wr = peak_idx
            while wr < n_clips - 1 and sal_norm[wr + 1] >= half_h:
                wr += 1
            sal_width = float((wr - wl + 1) * clip_duration) / safe_dur
            sal_pct = float(np.mean(sal_norm <= sal_peak))
            sal_ratio = sal_mean / (vid_mean + _RATIO_EPS)

            start_slope = float(sal_norm[si] - sal_norm[si - 1]) if si > 0 else 0.0
            end_slope = float(sal_norm[ei - 1] - sal_norm[ei]) if ei < n_clips else 0.0

            in_left = float(sal_norm[si : min(ei, si + 2)].mean())
            out_left = float(sal_norm[max(0, si - 2) : si].mean()) if si > 0 else vid_mean
            left_jump = (in_left + _RATIO_EPS) / (out_left + _RATIO_EPS)

            in_right = float(sal_norm[max(si, ei - 2) : ei].mean())
            out_right = float(sal_norm[ei : min(n_clips, ei + 2)].mean()) if ei < n_clips else vid_mean
            right_drop = (in_right + _RATIO_EPS) / (out_right + _RATIO_EPS)

            outside_n = n_clips - (ei - si)
            if outside_n > 0:
                outside_mean = (vid_sum - float(seg_sal.sum())) / float(outside_n)
                io_contrast = sal_mean - outside_mean
            else:
                io_contrast = 0.0
        else:
            sal_peak = sal_mean = sal_width = sal_prom = sal_pct = sal_ratio = 0.0
            start_slope = end_slope = io_contrast = 0.0
            left_jump = right_drop = 1.0

        row = [
            sal_peak,
            sal_mean,
            sal_width,
            sal_prom,
            sal_pct,
            sal_ratio,
            start_slope,
            end_slope,
            left_jump,
            right_drop,
            io_contrast,
            s / safe_dur,
            e / safe_dur,
            0.5 * (s + e) / safe_dur,
            dur / safe_dur,
            float(np.log1p(dur)),
            float(cand.n_supporting_scales),
            float(cand.cross_scale_max_tiou),
            float(cand.cross_scale_mean_tiou),
            float(cand.cross_scale_sal_mean),
            float(cand.cross_scale_sal_std),
        ]
        if include_detector_prior:
            row.extend([float(cand.detector_score), float(cand.source_flag)])
        feats[idx] = np.asarray(row, dtype=np.float32)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def extract_dynamic_features(
    candidates: Sequence[object],
    selected_segments: Sequence[object],
    video_duration: float,
    adjacency_gap_sec: float = 4.0,
) -> np.ndarray:
    """Extract 4 selected-set interaction features without using GT."""
    n_cands = len(candidates)
    dyn = np.zeros((n_cands, DYNAMIC_FEATURE_DIM), dtype=np.float32)
    if n_cands == 0 or len(selected_segments) == 0:
        return dyn

    safe_dur = max(float(video_duration), 1e-6)
    sel_spans = [_as_span(s) for s in selected_segments]
    # merge overlapping selected spans before computing coverage ratio
    union_ratio = float(
        np.clip(compute_union_duration(sel_spans, video_duration=safe_dur) / safe_dur, 0.0, 1.0)
    )

    for idx, cand in enumerate(candidates):
        c_span = _as_span(cand)
        ious = [compute_tiou(c_span, s_span) for s_span in sel_spans]
        is_adj = 1.0 if any(
            _interval_gap(c_span, s_span) <= adjacency_gap_sec and iou < 0.5
            for s_span, iou in zip(sel_spans, ious)
        ) else 0.0
        dyn[idx, 0] = float(max(ious))
        dyn[idx, 1] = float(np.mean(ious))
        dyn[idx, 2] = is_adj
        dyn[idx, 3] = union_ratio

    return dyn


def get_active_feature_indices(
    disabled_groups: Sequence[str] | None = None,
    include_detector_prior: bool = False,
) -> list[int]:
    groups: dict[str, list[int]] = {k: list(v) for k, v in FEATURE_GROUPS.items()}
    if include_detector_prior:
        # prior columns sit between static (0..20) and dynamic (23..26) after concatenation
        groups["detector_prior"] = [21, 22]
        groups["dynamic_set"] = [23, 24, 25, 26]

    disabled = set(disabled_groups or ())
    unknown = disabled - set(groups.keys())
    if unknown:
        raise ValueError(f"Unknown feature group(s): {sorted(unknown)}")
    active = [i for g, idxs in groups.items() if g not in disabled for i in idxs]
    if not active:
        raise ValueError("Cannot disable all feature groups")
    return sorted(active)


def assemble_features(
    static_feats: np.ndarray,
    dynamic_feats: np.ndarray,
    active_indices: Sequence[int] | None = None,
) -> np.ndarray:
    if static_feats.shape[0] != dynamic_feats.shape[0]:
        raise ValueError("Candidate count mismatch between static and dynamic features")
    full = np.concatenate([static_feats, dynamic_feats], axis=1).astype(np.float32)
    return full[:, list(active_indices)] if active_indices is not None else full


@dataclass
class StaticFeatureScaler:
    """Z-score scaler fit only on training-fold static features; dynamic dims stay in [0, 1]."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, static_matrices: Sequence[np.ndarray]) -> "StaticFeatureScaler":
        non_empty = [m for m in static_matrices if m.size > 0]
        if not non_empty:
            inferred_dim = next(
                (int(m.shape[1]) for m in static_matrices if m.ndim == 2),
                STATIC_FEATURE_DIM,
            )
            self.mean_ = np.zeros(inferred_dim, dtype=np.float32)
            self.std_ = np.ones(inferred_dim, dtype=np.float32)
            return self
        stacked = np.vstack(non_empty).astype(np.float64)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)
        return self

    def transform(self, static_feats: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fit before transform")
        if static_feats.size == 0:
            return static_feats.astype(np.float32)
        return ((static_feats - self.mean_) / self.std_).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "std": None if self.std_ is None else self.std_.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "StaticFeatureScaler":
        mean = None if state.get("mean") is None else np.asarray(state["mean"], dtype=np.float32)
        std = None if state.get("std") is None else np.asarray(state["std"], dtype=np.float32)
        return cls(mean_=mean, std_=std)
