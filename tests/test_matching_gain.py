"""Tests for Hungarian matching, NMS suppression, reranker architectures, and multi-threshold eval."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from src.candidates import generate_candidates
from src.infer import select_next_with_nms
from src.matching import (
    bipartite_match_count,
    bipartite_match_score,
    compute_candidate_targets,
    compute_tiou,
)
from src.metrics import evaluate_multi_threshold
from src.model import ListNetLoss, ListwiseSetReranker, SetAttentionReranker, build_reranker
from src.splits import QueryRecord
from src.trainer import compute_oracle_prob, prepare_dataset


def test_tiou_below_threshold_masked_to_zero() -> None:
    gt = [(0.0, 10.0)]
    below = [(0.0, 2.9)]
    assert compute_tiou(below[0], gt[0]) == pytest.approx(0.29, abs=1e-6)
    assert bipartite_match_score(below, gt, tiou_threshold=0.3, weighted=True) == 0.0
    assert bipartite_match_count(below, gt, tiou_threshold=0.3) == 0

    for mode in ("raw_hit", "new_hit", "tiou_weighted"):
        assert compute_candidate_targets(below, [], gt, label_mode=mode)[0] == pytest.approx(0.0)

    at_thresh = [(0.0, 3.0)]
    assert compute_candidate_targets(at_thresh, [], gt, label_mode="raw_hit")[0] == pytest.approx(1.0)
    assert compute_candidate_targets(at_thresh, [], gt, label_mode="new_hit")[0] == pytest.approx(1.0)
    assert compute_candidate_targets(at_thresh, [], gt, label_mode="tiou_weighted")[0] == pytest.approx(0.30, abs=1e-6)


def test_hungarian_augmenting_path_reassignment() -> None:
    # s1=(2,12) matches g1=(0,10) at 8/12 and g2=(5,15) at 7/13; base assigns s1 -> g1.
    # Adding c=(0,9) (tIoU 0.9 on g1, 4/15 < 0.3 on g2) reassigns s1 -> g2 and c -> g1.
    gt = [(0.0, 10.0), (5.0, 15.0)]
    selected = [(2.0, 12.0)]
    cands = [(0.0, 9.0)]

    assert compute_tiou(cands[0], gt[1]) < 0.3
    assert bipartite_match_score(selected, gt, tiou_threshold=0.3, weighted=True) == pytest.approx(8.0 / 12.0, abs=1e-6)

    new_hit = compute_candidate_targets(cands, selected, gt, label_mode="new_hit")
    assert new_hit[0] == pytest.approx(1.0, abs=1e-6)

    tiou_gain = compute_candidate_targets(cands, selected, gt, label_mode="tiou_weighted")
    assert tiou_gain[0] == pytest.approx((0.9 + 7.0 / 13.0) - 8.0 / 12.0, abs=1e-6)


def test_label_modes_distinguish_redundant_vs_uncovered() -> None:
    gt = [(10.0, 20.0), (80.0, 90.0)]
    selected = [(10.0, 15.0)]  # matches g1 at tIoU = 0.50
    cands = [
        (10.0, 18.0),  # same g1, tIoU 0.80 -> refinement +0.30
        (10.0, 14.0),  # same g1, tIoU 0.40 -> gain 0.00
        (80.0, 86.0),  # uncovered g2, tIoU 0.60 -> gain +0.60
    ]

    assert np.allclose(compute_candidate_targets(cands, selected, gt, label_mode="raw_hit"), [1.0, 1.0, 1.0])
    assert np.allclose(compute_candidate_targets(cands, selected, gt, label_mode="new_hit"), [0.0, 0.0, 1.0])
    assert np.allclose(
        compute_candidate_targets(cands, selected, gt, label_mode="tiou_weighted"), [0.3, 0.0, 0.6], atol=1e-5
    )


def test_select_next_with_nms_suppression() -> None:
    selected = [(10.0, 22.0)]
    # index 0 overlaps selected at tIoU = 11.8/12.2 = 0.967 >= 0.60 and must be suppressed
    remaining = [(10.2, 22.2), (70.0, 84.0), (110.0, 124.0)]
    scores = torch.tensor([0.95, 0.62, 0.40])
    chosen = select_next_with_nms(scores, remaining, selected, nms_iou_threshold=0.60)
    assert chosen == 1

    # when every remaining candidate exceeds the NMS threshold, fall back to unmasked argmax
    all_dup = [(10.1, 22.1), (10.3, 22.3)]
    fallback = select_next_with_nms(np.array([0.85, 0.92]), all_dup, selected, nms_iou_threshold=0.60)
    assert fallback == 1


def test_two_stage_merge_and_nms_end_to_end() -> None:
    """Candidates in [0.60, 0.75) survive merge_iou=0.75 and are suppressed by nms_iou=0.60."""
    # tIoU((20, 32), (22, 35)) = 10 / 15 = 0.6667 in [0.60, 0.75)
    box_a = (20.0, 32.0, 0.92)
    box_b = (22.0, 35.0, 0.85)
    box_c = (96.0, 110.0, 0.70)
    iou_ab = compute_tiou((box_a[0], box_a[1]), (box_b[0], box_b[1]))
    assert 0.60 <= iou_ab < 0.75

    sal = np.full(75, 0.1, dtype=np.float32)
    sal[10:17] = 0.85
    sal[48:55] = 0.80
    pool = generate_candidates(
        raw_predictions=[box_a, box_b, box_c],
        saliency_scores=sal,
        video_duration=150.0,
        merge_iou_threshold=0.75,
    )

    idx_a = next(i for i, c in enumerate(pool) if abs(c.start - 20.0) < 1e-6 and abs(c.end - 32.0) < 1e-6)
    idx_b = next(i for i, c in enumerate(pool) if abs(c.start - 22.0) < 1e-6 and abs(c.end - 35.0) < 1e-6)
    idx_c = next(i for i, c in enumerate(pool) if abs(c.start - 96.0) < 1e-6 and abs(c.end - 110.0) < 1e-6)
    assert idx_a != idx_b

    # After picking box_a, box_b gets the highest logit but must be suppressed by nms_iou_threshold=0.60
    remaining = [c for i, c in enumerate(pool) if i != idx_a]
    rem_idx_b = next(i for i, c in enumerate(remaining) if abs(c.start - 22.0) < 1e-6 and abs(c.end - 35.0) < 1e-6)
    rem_idx_c = next(i for i, c in enumerate(remaining) if abs(c.start - 96.0) < 1e-6 and abs(c.end - 110.0) < 1e-6)

    scores = np.full(len(remaining), -1.0, dtype=np.float32)
    scores[rem_idx_b] = 5.0
    scores[rem_idx_c] = 2.5

    picked = select_next_with_nms(
        scores=scores,
        remaining_candidates=remaining,
        selected_spans=[(pool[idx_a].start, pool[idx_a].end)],
        nms_iou_threshold=0.60,
    )
    assert picked == rem_idx_c
    assert picked != rem_idx_b


def test_mlp_param_count_and_listnet_loss() -> None:
    model = build_reranker("mlp", input_dim=25, hidden_dim=256, dropout=0.1)
    assert isinstance(model, ListwiseSetReranker)
    assert model.count_parameters() == 73_729

    loss_fn = ListNetLoss()
    logits = model(torch.randn(10, 25))
    assert loss_fn(logits, torch.zeros(10)) is None

    loss = loss_fn(logits, torch.tensor([0.0, 0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    assert compute_oracle_prob(0, 25, 1.0, 0.5) == pytest.approx(1.0)
    assert compute_oracle_prob(24, 25, 1.0, 0.5) == pytest.approx(0.5)


def test_set_attention_reranker_permutation_equivariance() -> None:
    torch.manual_seed(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = build_reranker(
            "set_transformer",
            input_dim=25,
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            num_layers=2,
            dropout=0.1,
        )
        assert isinstance(model, SetAttentionReranker)
        model.eval()

        x = torch.randn(14, 25)
        with torch.no_grad():
            base_out = model(x)
            for perm in (
                torch.tensor([13, 0, 7, 2, 11, 5, 3, 9, 1, 12, 4, 8, 6, 10]),
                torch.flip(torch.arange(14), dims=[0]),
            ):
                perm_out = model(x[perm])
                assert torch.allclose(perm_out, base_out[perm], atol=1e-5)

    assert len(caught) == 0, f"Unexpected warnings from SetAttentionReranker: {[str(w.message) for w in caught]}"


def test_evaluate_multi_threshold_monotonicity() -> None:
    queries = [
        QueryRecord(0, "v0_0.0_150.0", "v0", "q0", 150.0, ((0.0, 10.0), (50.0, 60.0))),
        QueryRecord(1, "v1_0.0_150.0", "v1", "q1", 150.0, ((20.0, 30.0), (90.0, 100.0))),
    ]
    # Exact tIoUs against the 4 GTs: 0.85 (hits 0.3/0.5/0.7), 0.60 (hits 0.3/0.5), 0.35 (hits 0.3), 0.20 (miss)
    preds = {
        0: [(0.0, 8.5, 0.9), (50.0, 56.0, 0.8)],
        1: [(20.0, 23.5, 0.9), (90.0, 92.0, 0.8)],
    }
    res = evaluate_multi_threshold(queries, preds, top_k=3, thresholds=(0.3, 0.34, 0.5, 0.7))
    assert set(res.keys()) == {"0.3", "0.34", "0.5", "0.7"}
    assert res["0.3"]["top_k_segment_recall"] == pytest.approx(0.75)
    assert res["0.34"]["top_k_segment_recall"] == pytest.approx(0.75)
    assert res["0.5"]["top_k_segment_recall"] == pytest.approx(0.50)
    assert res["0.7"]["top_k_segment_recall"] == pytest.approx(0.25)
    assert res["0.3"]["top_k_segment_recall"] >= res["0.5"]["top_k_segment_recall"] >= res["0.7"]["top_k_segment_recall"]
    assert res["0.3"]["full_coverage_le3_count"] == 1
    assert res["0.5"]["full_coverage_le3_count"] == 1
    assert res["0.7"]["full_coverage_le3_count"] == 0

    # missing qid in detector_predictions must raise ValueError instead of silent zero fill
    with pytest.raises(ValueError, match="Missing detector prediction for qid=0"):
        prepare_dataset(queries, {})
