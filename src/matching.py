"""Hungarian bipartite matching and marginal label construction."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

VALID_LABEL_MODES: tuple[str, ...] = ("raw_hit", "new_hit", "tiou_weighted")
_GAIN_EPS = 1e-9


def _as_span(seg: object) -> tuple[float, float]:
    if hasattr(seg, "start") and hasattr(seg, "end"):
        return (float(seg.start), float(seg.end))
    return (float(seg[0]), float(seg[1]))  # type: ignore[index]


def compute_tiou(seg_a: object, seg_b: object) -> float:
    a0, a1 = _as_span(seg_a)
    b0, b1 = _as_span(seg_b)
    if a1 <= a0 or b1 <= b0:
        return 0.0
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    if inter <= 0.0:
        return 0.0
    union = (a1 - a0) + (b1 - b0) - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_tiou_matrix(
    segs_a: Sequence[object], segs_b: Sequence[object]
) -> np.ndarray:
    na, nb = len(segs_a), len(segs_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)

    a = np.asarray([_as_span(s) for s in segs_a], dtype=np.float64)
    b = np.asarray([_as_span(s) for s in segs_b], dtype=np.float64)
    inter = np.maximum(0.0, np.minimum(a[:, 1:2], b[:, 1:2].T) - np.maximum(a[:, 0:1], b[:, 0:1].T))
    la = np.maximum(0.0, a[:, 1:2] - a[:, 0:1])
    lb = np.maximum(0.0, b[:, 1:2].T - b[:, 0:1].T)
    union = la + lb - inter

    valid = (la > 0.0) & (lb > 0.0) & (union > 0.0)
    out = np.zeros((na, nb), dtype=np.float64)
    np.divide(inter, union, out=out, where=valid)
    return out


def bipartite_match_score(
    selected: Sequence[object],
    gt_windows: Sequence[object],
    tiou_threshold: float = 0.3,
    weighted: bool = True,
) -> float:
    """Maximum-weight 1-to-1 bipartite matching between selected spans and GT."""
    if len(selected) == 0 or len(gt_windows) == 0:
        return 0.0

    tiou = compute_tiou_matrix(selected, gt_windows)
    # mask tIoU < 0.3 so low-overlap noise cannot contribute or hijack augmenting paths
    weights = np.where(tiou >= tiou_threshold, tiou, 0.0) if weighted else (tiou >= tiou_threshold).astype(np.float64)
    if not np.any(weights > 0.0):
        return 0.0

    r_ind, c_ind = linear_sum_assignment(-weights)
    return float(weights[r_ind, c_ind].sum())


def bipartite_match_count(
    selected: Sequence[object],
    gt_windows: Sequence[object],
    tiou_threshold: float = 0.3,
) -> int:
    return int(round(bipartite_match_score(selected, gt_windows, tiou_threshold, weighted=False)))


def compute_candidate_targets(
    candidates: Sequence[object],
    selected: Sequence[object],
    gt_windows: Sequence[object],
    label_mode: str = "tiou_weighted",
    tiou_threshold: float = 0.3,
) -> np.ndarray:
    """Compute candidate targets under raw_hit, new_hit, or tiou_weighted marginal gain."""
    if label_mode not in VALID_LABEL_MODES:
        raise ValueError(f"Unsupported label_mode={label_mode!r}")

    n = len(candidates)
    targets = np.zeros(n, dtype=np.float32)
    if n == 0 or len(gt_windows) == 0:
        return targets

    if label_mode == "raw_hit":
        tiou = compute_tiou_matrix(candidates, gt_windows)
        return (tiou.max(axis=1) >= tiou_threshold).astype(np.float32)

    weighted = label_mode == "tiou_weighted"
    base = bipartite_match_score(selected, gt_windows, tiou_threshold, weighted=weighted)
    sel_spans = [_as_span(s) for s in selected]

    for idx, cand in enumerate(candidates):
        score = bipartite_match_score([*sel_spans, _as_span(cand)], gt_windows, tiou_threshold, weighted=weighted)
        gain = score - base
        # clamp float subtraction noise so zero-gain steps stay exact 0.0
        targets[idx] = 0.0 if gain < _GAIN_EPS else float(gain)

    return targets


def select_oracle_candidate(
    candidates: Sequence[object],
    selected: Sequence[object],
    gt_windows: Sequence[object],
    tiou_threshold: float = 0.3,
) -> int | None:
    """Pick the next oracle candidate in chronological GT order for scheduled sampling."""
    if len(candidates) == 0 or len(gt_windows) == 0:
        return None

    gains = compute_candidate_targets(
        candidates, selected, gt_windows, label_mode="tiou_weighted", tiou_threshold=tiou_threshold
    )
    if float(gains.max()) <= 0.0:
        return None

    covered_gt: set[int] = set()
    if len(selected) > 0:
        base_tiou = compute_tiou_matrix(selected, gt_windows)
        base_w = np.where(base_tiou >= tiou_threshold, base_tiou, 0.0)
        if np.any(base_w > 0.0):
            r_ind, c_ind = linear_sum_assignment(-base_w)
            covered_gt = {int(c) for r, c in zip(r_ind, c_ind) if base_w[r, c] > 0.0}

    cand_gt = compute_tiou_matrix(candidates, gt_windows)
    for gt_idx in range(len(gt_windows)):
        if gt_idx in covered_gt:
            continue
        col = cand_gt[:, gt_idx]
        eligible = np.where((col >= tiou_threshold) & (gains > 0.0))[0]
        if len(eligible) > 0:
            return int(max(eligible.tolist(), key=lambda i: (float(gains[i]), float(col[i]))))

    return int(np.argmax(gains))
