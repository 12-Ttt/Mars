"""Greedy fixed Top-K inference with dynamic 4-dim updates and shared NMS selection."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from src.candidates import Candidate
from src.features import StaticFeatureScaler, assemble_features, extract_dynamic_features
from src.matching import compute_tiou


def select_next_with_nms(
    scores: np.ndarray | torch.Tensor,
    remaining_candidates: Sequence[object],
    selected_spans: Sequence[tuple[float, float]],
    nms_iou_threshold: float = 0.60,
) -> int:
    """Pick argmax candidate after masking items with max_iou >= nms_iou_threshold.

    Shared by greedy inference and scheduled-sampling model rollouts so training
    and test-time state transitions stay aligned. Falls back to unmasked argmax
    when all remaining candidates exceed the threshold.
    """
    score_arr = (
        scores.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(scores, torch.Tensor)
        else np.asarray(scores, dtype=np.float64)
    ).reshape(-1)
    if score_arr.size == 0:
        raise ValueError("Cannot select from an empty candidate list")

    masked = score_arr
    if selected_spans and nms_iou_threshold < 1.0:
        suppressed = np.asarray(
            [
                max(compute_tiou(cand, sel) for sel in selected_spans) >= nms_iou_threshold
                for cand in remaining_candidates
            ],
            dtype=bool,
        )
        if not np.all(suppressed):
            masked = np.where(suppressed, -np.inf, score_arr)

    return int(np.argmax(masked))


@torch.no_grad()
def greedy_rerank_query(
    model: nn.Module,
    candidates: Sequence[Candidate],
    static_features: np.ndarray,
    video_duration: float,
    top_k: int = 3,
    scaler: StaticFeatureScaler | None = None,
    active_indices: Sequence[int] | None = None,
    adjacency_gap_sec: float = 4.0,
    nms_iou_threshold: float = 0.60,
    device: str | torch.device = "cpu",
) -> list[tuple[float, float, float]]:
    """Select Top-K moments greedily while updating the 4 dynamic features at each step."""
    n = len(candidates)
    if n == 0 or top_k <= 0:
        return []

    model.eval()
    scaled_static = scaler.transform(static_features) if scaler is not None else static_features

    remaining = list(range(n))
    selected_spans: list[tuple[float, float]] = []
    selected_out: list[tuple[float, float, float]] = []

    for _ in range(min(int(top_k), n)):
        rem_cands = [candidates[i] for i in remaining]
        rem_dyn = extract_dynamic_features(
            rem_cands, selected_spans, video_duration, adjacency_gap_sec=adjacency_gap_sec
        )
        feats = assemble_features(scaled_static[remaining], rem_dyn, active_indices=active_indices)
        scores = model(torch.as_tensor(feats, dtype=torch.float32, device=device)).cpu().numpy()

        best_local = select_next_with_nms(
            scores,
            rem_cands,
            selected_spans,
            nms_iou_threshold=nms_iou_threshold,
        )
        chosen = candidates[remaining.pop(best_local)]
        chosen_score = float(scores[best_local])

        selected_spans.append((chosen.start, chosen.end))
        selected_out.append((chosen.start, chosen.end, chosen_score))

    return selected_out
