"""5-fold GroupKFold training loop with scheduled sampling (oracle 1.0 -> 0.5)."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.candidates import Candidate, generate_candidates
from src.features import (
    StaticFeatureScaler,
    assemble_features,
    extract_dynamic_features,
    extract_static_features,
    get_active_feature_indices,
)
from src.infer import greedy_rerank_query, select_next_with_nms
from src.matching import VALID_LABEL_MODES, compute_candidate_targets, select_oracle_candidate
from src.metrics import compute_bucketed_gains, evaluate_dataset, evaluate_multi_threshold
from src.model import ListNetLoss, build_reranker
from src.splits import (
    DetectorPrediction,
    QueryRecord,
    create_group_kfold_splits,
    summarize_splits,
)


@dataclass(frozen=True)
class PreparedQuery:
    record: QueryRecord
    raw_predictions: tuple[tuple[float, float, float], ...]
    saliency_scores: np.ndarray
    candidates: tuple[Candidate, ...]
    static_features: np.ndarray


@dataclass(frozen=True)
class TrainConfig:
    n_splits: int = 5
    top_k: int = 3
    tiou_threshold: float = 0.3
    eval_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7)
    label_mode: str = "tiou_weighted"
    arch: str = "mlp"
    hidden_dim: int = 256
    d_model: int = 128
    nhead: int = 4
    dim_feedforward: int = 256
    num_layers: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 0.01
    epochs: int = 25
    batch_size: int = 16
    grad_clip_norm: float = 5.0
    oracle_prob_start: float = 1.0
    oracle_prob_end: float = 0.5
    adjacency_gap_sec: float = 4.0
    nms_iou_threshold: float = 0.60
    seed: int = 42
    device: str = "cpu"
    use_final_epoch: bool = True
    include_detector_prior: bool = False
    disabled_feature_groups: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "TrainConfig":
        model_cfg = cfg.get("model", {})
        train_cfg = cfg.get("training", {})
        infer_cfg = cfg.get("inference", {})
        data_cfg = cfg.get("data", {})
        return cls(
            n_splits=int(data_cfg.get("n_splits", 5)),
            top_k=int(infer_cfg.get("top_k", 3)),
            tiou_threshold=float(train_cfg.get("tiou_threshold", 0.3)),
            eval_thresholds=tuple(
                float(t) for t in train_cfg.get("eval_thresholds", (0.3, 0.5, 0.7))
            ),
            label_mode=str(train_cfg.get("label_mode", "tiou_weighted")),
            arch=str(model_cfg.get("arch", "mlp")),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            d_model=int(model_cfg.get("d_model", 128)),
            nhead=int(model_cfg.get("nhead", 4)),
            dim_feedforward=int(model_cfg.get("dim_feedforward", 256)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            lr=float(train_cfg.get("lr", 1e-3)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
            epochs=int(train_cfg.get("epochs", 25)),
            batch_size=int(train_cfg.get("batch_size", 16)),
            grad_clip_norm=float(train_cfg.get("grad_clip_norm", 5.0)),
            oracle_prob_start=float(train_cfg.get("oracle_prob_start", 1.0)),
            oracle_prob_end=float(train_cfg.get("oracle_prob_end", 0.5)),
            adjacency_gap_sec=float(infer_cfg.get("adjacency_gap_sec", 4.0)),
            nms_iou_threshold=float(infer_cfg.get("nms_iou_threshold", 0.60)),
            seed=int(train_cfg.get("seed", 42)),
            device=str(train_cfg.get("device", "cpu")),
            use_final_epoch=bool(train_cfg.get("use_final_epoch", True)),
            include_detector_prior=bool(train_cfg.get("include_detector_prior", False)),
            disabled_feature_groups=tuple(train_cfg.get("disabled_feature_groups", ())),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_oracle_prob(
    epoch: int,
    num_epochs: int,
    start: float = 1.0,
    end: float = 0.5,
) -> float:
    if num_epochs <= 1:
        return float(start)
    ratio = float(np.clip(epoch / float(num_epochs - 1), 0.0, 1.0))
    return float(start + (end - start) * ratio)


def prepare_dataset(
    queries: Sequence[QueryRecord],
    detector_predictions: Mapping[int, DetectorPrediction],
    candidate_cfg: Mapping[str, Any] | None = None,
    include_detector_prior: bool = False,
) -> list[PreparedQuery]:
    c_cfg = candidate_cfg or {}
    clip_dur = float(c_cfg.get("clip_duration", 2.0))
    scales = tuple(int(s) for s in c_cfg.get("window_scales", (2, 4, 6, 8, 12)))
    det_top_m = int(c_cfg.get("detector_top_m", 10))
    max_peaks = int(c_cfg.get("max_peaks_per_scale", 5))
    min_dist = int(c_cfg.get("min_peak_distance", 2))
    prom = float(c_cfg.get("peak_prominence", 0.05))
    sup_iou = float(c_cfg.get("scale_support_iou", 0.5))
    merge_iou = float(c_cfg.get("merge_iou_threshold", 0.75))
    max_cands = int(c_cfg.get("max_candidates", 30))

    prepared: list[PreparedQuery] = []
    for rec in queries:
        if rec.qid not in detector_predictions:
            raise ValueError(
                f"Missing detector prediction for qid={rec.qid} (vid={rec.vid}). "
                "Verify predictions JSONL covers all filtered queries."
            )
        det = detector_predictions[rec.qid]
        raw_preds = det.pred_windows
        sal = det.saliency_scores
        cands = generate_candidates(
            raw_preds,
            sal,
            video_duration=rec.duration,
            clip_duration=clip_dur,
            window_scales=scales,
            detector_top_m=det_top_m,
            max_peaks_per_scale=max_peaks,
            min_peak_distance=min_dist,
            peak_prominence=prom,
            scale_support_iou=sup_iou,
            merge_iou_threshold=merge_iou,
            max_candidates=max_cands,
        )
        static_f = extract_static_features(
            cands,
            sal,
            rec.duration,
            clip_duration=clip_dur,
            include_detector_prior=include_detector_prior,
        )
        prepared.append(PreparedQuery(rec, raw_preds, sal, tuple(cands), static_f))
    return prepared


def _train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: ListNetLoss,
    train_items: Sequence[PreparedQuery],
    scaled_statics: Sequence[np.ndarray],
    active_indices: Sequence[int],
    cfg: TrainConfig,
    oracle_prob: float,
    rng: random.Random,
) -> float:
    model.train()
    device = torch.device(cfg.device)
    order = list(range(len(train_items)))
    rng.shuffle(order)

    total_loss = 0.0
    total_steps = 0

    for b_start in range(0, len(order), cfg.batch_size):
        optimizer.zero_grad(set_to_none=True)
        batch_losses: list[torch.Tensor] = []

        for q_idx in order[b_start : b_start + cfg.batch_size]:
            item = train_items[q_idx]
            n_cands = len(item.candidates)
            if n_cands == 0:
                continue

            static_mat = scaled_statics[q_idx]
            remaining = list(range(n_cands))
            selected_spans: list[tuple[float, float]] = []

            for _ in range(min(cfg.top_k, n_cands)):
                rem_cands = [item.candidates[i] for i in remaining]
                rem_dyn = extract_dynamic_features(
                    rem_cands, selected_spans, item.record.duration, adjacency_gap_sec=cfg.adjacency_gap_sec
                )
                feats = assemble_features(static_mat[remaining], rem_dyn, active_indices=active_indices)
                targets_np = compute_candidate_targets(
                    rem_cands,
                    selected_spans,
                    item.record.gt_windows,
                    label_mode=cfg.label_mode,
                    tiou_threshold=cfg.tiou_threshold,
                )

                logits = model(torch.as_tensor(feats, dtype=torch.float32, device=device))
                step_loss = loss_fn(logits, torch.as_tensor(targets_np, dtype=torch.float32, device=device))
                if step_loss is not None:
                    batch_losses.append(step_loss)

                chosen_local: int | None = None
                if rng.random() < oracle_prob:
                    chosen_local = select_oracle_candidate(
                        rem_cands, selected_spans, item.record.gt_windows, tiou_threshold=cfg.tiou_threshold
                    )
                if chosen_local is None:
                    # apply the same NMS suppression used at inference during model rollouts
                    chosen_local = select_next_with_nms(
                        logits,
                        rem_cands,
                        selected_spans,
                        nms_iou_threshold=cfg.nms_iou_threshold,
                    )

                chosen = item.candidates[remaining.pop(chosen_local)]
                selected_spans.append((chosen.start, chosen.end))

        if batch_losses:
            loss = torch.stack(batch_losses).mean()
            loss.backward()
            if cfg.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_losses)
            total_steps += len(batch_losses)

    return float(total_loss / total_steps) if total_steps > 0 else 0.0


def train_single_fold(
    fold_id: int,
    train_items: Sequence[PreparedQuery],
    val_items: Sequence[PreparedQuery],
    cfg: TrainConfig,
) -> dict[str, Any]:
    if cfg.label_mode not in VALID_LABEL_MODES:
        raise ValueError(f"Unsupported label_mode={cfg.label_mode!r}")

    set_seed(cfg.seed + fold_id)
    rng = random.Random(cfg.seed + fold_id)
    active_indices = get_active_feature_indices(
        cfg.disabled_feature_groups,
        include_detector_prior=cfg.include_detector_prior,
    )

    # fit scaler on train fold only to prevent cross-fold stat leakage
    scaler = StaticFeatureScaler().fit([it.static_features for it in train_items])
    train_scaled = [scaler.transform(it.static_features) for it in train_items]

    device = torch.device(cfg.device)
    model = build_reranker(
        arch=cfg.arch,
        input_dim=len(active_indices),
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        dim_feedforward=cfg.dim_feedforward,
        num_layers=cfg.num_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    loss_fn = ListNetLoss()

    val_records = [it.record for it in val_items]
    best_recall = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_val_preds: dict[int, list[tuple[float, float, float]]] = {}
    selected_epoch = max(0, cfg.epochs - 1)
    last_epoch_loss = 0.0
    selected_epoch_loss = 0.0

    for epoch in range(cfg.epochs):
        oracle_prob = compute_oracle_prob(epoch, cfg.epochs, cfg.oracle_prob_start, cfg.oracle_prob_end)
        last_epoch_loss = _train_epoch(
            model, optimizer, loss_fn, train_items, train_scaled, active_indices, cfg, oracle_prob, rng
        )
        scheduler.step()

        if not cfg.use_final_epoch:
            val_preds = {
                it.record.qid: greedy_rerank_query(
                    model,
                    it.candidates,
                    it.static_features,
                    it.record.duration,
                    top_k=cfg.top_k,
                    scaler=scaler,
                    active_indices=active_indices,
                    adjacency_gap_sec=cfg.adjacency_gap_sec,
                    nms_iou_threshold=cfg.nms_iou_threshold,
                    device=device,
                )
                for it in val_items
            }
            rec = float(
                evaluate_dataset(val_records, val_preds, top_k=cfg.top_k, tiou_threshold=cfg.tiou_threshold)[
                    "top_k_segment_recall"
                ]
            )
            if rec > best_recall:
                best_recall = rec
                selected_epoch = epoch + 1
                selected_epoch_loss = last_epoch_loss
                best_state = copy.deepcopy(model.state_dict())
                best_val_preds = val_preds

    if cfg.use_final_epoch:
        best_state = copy.deepcopy(model.state_dict())
        best_val_preds = {
            it.record.qid: greedy_rerank_query(
                model,
                it.candidates,
                it.static_features,
                it.record.duration,
                top_k=cfg.top_k,
                scaler=scaler,
                active_indices=active_indices,
                adjacency_gap_sec=cfg.adjacency_gap_sec,
                nms_iou_threshold=cfg.nms_iou_threshold,
                device=device,
            )
            for it in val_items
        }
    else:
        model.load_state_dict(best_state)

    final_metrics = evaluate_dataset(
        val_records, best_val_preds, top_k=cfg.top_k, tiou_threshold=cfg.tiou_threshold
    )
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fold_result: dict[str, Any] = {
        "fold": int(fold_id),
        "train_loss": float(last_epoch_loss if cfg.use_final_epoch else selected_epoch_loss),
        "num_params": int(num_params),
        "val_metrics": final_metrics,
        "val_predictions": best_val_preds,
        "model_state": best_state,
        "scaler_state": scaler.state_dict(),
    }
    if cfg.use_final_epoch:
        fold_result["final_epoch"] = int(cfg.epochs)
    else:
        fold_result["best_epoch"] = int(selected_epoch)
    return fold_result


def run_cross_validation(
    prepared_items: Sequence[PreparedQuery],
    cfg: TrainConfig,
) -> dict[str, Any]:
    records = [it.record for it in prepared_items]
    folds = create_group_kfold_splits(records, n_splits=cfg.n_splits)
    split_summary = summarize_splits(folds, records)

    oof_preds: dict[int, list[tuple[float, float, float]]] = {}
    fold_summaries: list[dict[str, Any]] = []
    num_params = 0

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        tr_items = [prepared_items[int(i)] for i in tr_idx]
        va_items = [prepared_items[int(i)] for i in va_idx]
        fold_out = train_single_fold(fold_id, tr_items, va_items, cfg)
        num_params = fold_out["num_params"]
        oof_preds.update(fold_out["val_predictions"])
        entry: dict[str, Any] = {
            "fold": fold_id,
            "train_loss": fold_out["train_loss"],
            "val_top_k_segment_recall": fold_out["val_metrics"]["top_k_segment_recall"],
            "val_full_coverage_le3_count": fold_out["val_metrics"]["full_coverage_le3_count"],
            "val_queries": fold_out["val_metrics"]["num_queries"],
        }
        if "final_epoch" in fold_out:
            entry["final_epoch"] = fold_out["final_epoch"]
        else:
            entry["best_epoch"] = fold_out["best_epoch"]
        fold_summaries.append(entry)

    raw_by_qid = {it.record.qid: it.raw_predictions for it in prepared_items}
    raw_metrics = evaluate_dataset(records, raw_by_qid, top_k=cfg.top_k, tiou_threshold=cfg.tiou_threshold)
    mars_metrics = evaluate_dataset(records, oof_preds, top_k=cfg.top_k, tiou_threshold=cfg.tiou_threshold)
    raw_multi = evaluate_multi_threshold(records, raw_by_qid, top_k=cfg.top_k, thresholds=cfg.eval_thresholds)
    mars_multi = evaluate_multi_threshold(records, oof_preds, top_k=cfg.top_k, thresholds=cfg.eval_thresholds)

    return {
        "arch": cfg.arch,
        "label_mode": cfg.label_mode,
        "include_detector_prior": cfg.include_detector_prior,
        "disabled_feature_groups": list(cfg.disabled_feature_groups),
        "num_params": int(num_params),
        "split_summary": split_summary,
        "raw_metrics": raw_metrics,
        "mars_metrics": mars_metrics,
        "raw_multi_threshold": raw_multi,
        "mars_multi_threshold": mars_multi,
        "top_k_recall_gain_pp": (
            mars_metrics["top_k_segment_recall"] - raw_metrics["top_k_segment_recall"]
        )
        * 100.0,
        "bucketed_gains": compute_bucketed_gains(raw_metrics, mars_metrics),
        "fold_summaries": fold_summaries,
        "oof_predictions": oof_preds,
    }
