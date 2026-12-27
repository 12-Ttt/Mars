# MARS: Multi-Moment Attribution and Set Reranking

[Why MARS?](#why-mars) · [Method](#method) · [Results](#results) · [Repository Structure](#repository-structure) · [Usage](#usage)

Code for multi-moment error attribution and lightweight set reranking on QVHighlights under fixed Top-K budgets (typical in content moderation and livestream clipping). Without retraining upstream video detectors, MARS completes missed candidates from 2s multi-scale saliency curves and trains a 74K-parameter Listwise MLP reranker with Hungarian maximum-weight bipartite matching gains.

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="Overall framework of MARS"/>
  <br/>
  <em>Figure 1. Overall MARS pipeline: multi-scale 2 s saliency candidate completion, 25-dim zero-GT feature extraction, Hungarian marginal bipartite supervision with L1-normalized ListNet loss, and iterative greedy Top-3 set reranking.</em>
</p>

## Why MARS?

In multi-moment temporal grounding (`GT ≥ 2`), detectors rank spans independently by confidence and return a fixed Top-K list, often clustering predictions on one salient event while missing others. Existing open-source works on QVHighlights mainly fall into end-to-end DETR detectors (`Moment-DETR`, `QD-DETR`, `CG-DETR`), specialized multi-moment models such as `FlashMMR` (evaluated on the `QV-M2` benchmark), or inference-time post-processing (`NMS`, `Soft-NMS`). MARS takes a complementary post-detection approach:

1. **No backbone retraining (74K plug-in)**: Trains a 74K-parameter MLP directly on exported detector predictions and 2s saliency curves (sub-millisecond CPU inference). Transfers across three DETR generations (`Moment-DETR`, `QD-DETR`, `CG-DETR`), where QD-DETR + MARS (`37.0%`) approaches raw CG-DETR (`36.8%`) without backbone retraining.
2. **Label alignment instead of static filtering**: Static NMS only drops overlapping boxes at inference time and cannot recover missed segments. MARS combines saliency-based candidate completion with marginal bipartite matching labels and zero-GT set features so training aligns directly with fixed Top-K set coverage.
3. **Leakage-free attribution split**: Releases the 474-source-video 5-fold `GroupKFold` split and diagnosis scripts to separate ranking misses (`77 / 95` recoverable on Moment-DETR) from perception upper bounds (`18 / 95`) before investing compute in backbone changes.

| Category | Representative Works | Backbone Retraining | Model-Agnostic | Top-K Redundancy Handling | Error Attribution |
| :--- | :--- | :---: | :---: | :---: | :---: |
| End-to-End DETR Detectors | Moment-DETR / QD-DETR / CG-DETR | Yes | No | Independent Top-K inference | No |
| Multi-Moment Models | FlashMMR (on QV-M2 benchmark) | Yes | No | Dedicated network | No |
| Rule-Based Post-Processing | NMS / Soft-NMS | No | Yes | Threshold filtering only | No |
| **MARS (Ours)** | **Candidate Completion + Set Reranker** | **No (74K MLP)** | **Yes (3 DETR gens)** | **Marginal bipartite gain** | **474-video GroupKFold** |

## Method

### Candidate Completion

Aggregate 2s clip saliency scores across five temporal window scales (`2 / 4 / 6 / 8 / 12` clips), extract local maxima, and merge with raw Top-10 detector boxes using pool deduplication at `IoU >= 0.75` (~20–30 candidates per query). For source symmetry between detector boxes and saliency peaks, cross-scale overlap statistics (`cross_scale_max_tiou`, `cross_scale_mean_tiou`, and `n_supporting_scales`) evaluate all five scales and exclude the Top-1 highest-overlap scale (`ranked[1:]`) to eliminate `1.0` self-match bias.

### 25-Dim Features

All 25 features are **inference-safe** (computable strictly without ground truth):

- **Static (21 dims)**: saliency (6), boundary confidence (5), temporal duration and position (5), cross-scale consistency (5). An optional `include_detector_prior` flag appends `[detector_score, source_flag]` (2 dims) for prior ablations while keeping the default model strictly at 25 dims.
- **Dynamic set interaction & coverage state (4 dims)**: the first 3 dims (`max_iou`, `mean_iou`, `is_adjacent`) measure pairwise candidate-vs-selected overlap and adjacency, while the 4th dim (`selected_union_duration_ratio = union_duration(S) / video_duration`) encodes the global selected coverage state after interval merging and interacts nonlinearly with candidate features inside the MLP.

### Marginal Bipartite Targets, Loss, and Unified Greedy Rollout

Conditioned on the already-selected set `S` and ground-truth windows `G`, each candidate `c` receives a marginal Hungarian maximum-weight matching gain (`tIoU < 0.3` masked to `0`):

$$
y(c \mid S) = \mathrm{Match}(S \cup \{c\}, G) - \mathrm{Match}(S, G)
$$

`ListNetLoss` minimizes the cross-entropy between the L1-normalized non-negative marginal gain distribution and the model's softmax score distribution (skipping steps with zero total gain):

$$
\mathcal{L}_{\mathrm{ListNet}}(s, y) = -\sum_{i} p_i \log \mathrm{softmax}(s)_i, \qquad p_i = \frac{y_i}{\sum_{j} y_j} \quad \left(\sum_{j} y_j > 0\right)
$$

Using L1 normalization rather than `softmax(y)` ensures zero-gain redundant candidates receive exact zero target probability instead of `exp(0)` mass.

- **Architectures**: Default primary model is a 3-layer MLP (`25 → 256 → 256 → 1`, LayerNorm, ReLU, dropout 0.1, weight decay 0.01, exact `73,729` params). An optional 2-layer Pre-LN permutation-equivariant `SetAttentionReranker` (`d_model=128`, `nhead=4`, `dim_feedforward=256`, `--arch set_transformer`) is also provided for cross-candidate self-attention ablations.
- **Two-stage IoU thresholds & unified rollout**: Candidate pool merging deduplicates near-identical spans at `merge_iou_threshold = 0.75`, while greedy selection suppresses overlapping spans against `S` at `nms_iou_threshold = 0.60`. Training uses scheduled sampling (`oracle_prob: 1.0 → 0.5`) and calls the same `select_next_with_nms` routine during both training rollouts and Top-3 inference.

## Results

All DETR results below are evaluated on the 530 multi-moment queries (`GT ≥ 2`) in QVHighlights val under strict 5-fold cross-validation grouped by all 474 unique source videos (zero cross-fold video overlap) and a fixed Top-3 budget.

- **Error attribution**: Out of 95 Moment-DETR Top-10 all-missed queries (`tIoU < 0.3`), 77 (81.1%) contain valid candidates on multi-scale saliency curves (18 form the perception upper bound), and 28 / 77 hit Top-3 for the first time after reranking.
- **Label alignment**: Replacing `raw_hit (Any-GT)` targets with `tiou_weighted (MARS)` marginal Hungarian bipartite gain lifts Moment-DETR Top-3 segment recall from `25.52%` to `30.68%` (`+5.16 pp`) and increases `GT ≤ 3` full-coverage queries from `43` to `73`.
- **Cross-detector & Video-LLM transfer**: The same 74K-parameter pipeline transfers without backbone retraining to QD-DETR (`32.7% → 37.0%`, `+4.3 pp`) and CG-DETR (`36.8% → 40.7%`, `+3.9 pp`); zero-shot Qwen3-VL-8B outputs only `1.3` moments on average (GT `2.7`) with `9.6%` full-coverage recall under unbudgeted output, showing multi-moment under-recall persists in generative Video-LLMs.

<p align="center">
  <img src="assets/timeline_comparison.png" width="92%" alt="Timeline comparison between raw detector Top-3 and MARS Top-3"/>
  <br/>
  <em>Figure 2. Qualitative comparison on 150 s (2 s clip) timelines showing rescue of Top-10 all-missed queries, recovery from Top-3 redundancy collapse, and improved coverage on dense multi-moment queries.</em>
</p>

### Cross-Detector Generalization

| Base Detector | Venue | Raw Top-3 Recall | + MARS Top-3 Recall | Gain | Recoverable Rate (Top-10 Missed) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Moment-DETR | NeurIPS 2021 | 25.52% | **30.68%** | +5.16 pp | 81.1% (77 / 95) |
| QD-DETR | CVPR 2023 | 32.7% | **37.0%** | +4.3 pp | 67.4% (31 / 46) |
| CG-DETR | PR 2026 | 36.8% | **40.7%** | +3.9 pp | 61.3% (19 / 31) |

- Full-coverage queries (`GT ≤ 3`, Moment-DETR): `43 → 73`.
- Rescued Top-10-missed queries hitting Top-3 (Moment-DETR): `28 / 77` (`36.4%`).
- Bucketed Top-3 recall gain by GT count (Moment-DETR): `2 segments: +3.0 pp`, `3 segments: +6.2 pp`, `4+ segments: +8.5 pp`.
- Across detector generations, both total Top-10 misses (`95 → 46 → 31`) and perception upper bounds (`18 → 15 → 12`) drop as the base detector improves. The recoverable ratio also decreases (`81.1% → 67.4% → 61.3%`) because stronger detectors recover easier ranking misses themselves, while ~4 pp gains from set reranking remain consistent.

<p align="center">
  <img src="assets/cross_detector_bars.png" width="78%" alt="Cross-detector Top-3 segment recall comparison"/>
  <br/>
  <em>Figure 3. Cross-detector Top-3 segment recall (@ tIoU ≥ 0.3) across three DETR generations; QD-DETR + MARS (37.0%) approaches raw CG-DETR (36.8%) without backbone retraining.</em>
</p>

<p align="center">
  <img src="assets/attribution_funnel.png" width="92%" alt="Error attribution funnel and cross-generation recoverable share"/>
  <br/>
  <em>Figure 4. (a) Moment-DETR Top-10 all-missed attribution funnel separating recoverable ranking misses from perception upper bounds; (b) monotonic decline in recoverable share across detector generations.</em>
</p>

### Label Alignment (Fixed Candidate Pool, Moment-DETR)

| Label Scheme | Top-3 Recall | Gain vs. Raw (25.52%) |
| :--- | :---: | :---: |
| Raw detector order | 25.52% | — |
| `raw_hit (Any-GT)` | 27.54% | +2.02 pp |
| `new_hit (Bipartite)` | 30.23% | +4.71 pp |
| **`tiou_weighted (MARS)`** | **30.68%** | **+5.16 pp** |

### Feature Group Ablation (Moment-DETR, Top-2 Most Impactful Groups)

| Variant | Top-3 Recall | Drop vs. Full (30.68%) |
| :--- | :---: | :---: |
| **MARS Full (25 dims, 5 groups)** | **30.68%** | — |
| w/o Selected-Set IoU & Coverage (4 dims) | 28.58% | −2.1 pp |
| w/o Cross-Scale Consistency (5 dims) | 29.38% | −1.3 pp |

The table highlights the top-2 most impactful groups; `scripts/run_ablation.py` runs leave-one-group-out evaluation across all 5 feature groups by default.

<p align="center">
  <img src="assets/ablation_breakdown.png" width="92%" alt="Label alignment, feature group removal, and GT segment count scaling"/>
  <br/>
  <em>Figure 5. Moment-DETR ablations on a fixed candidate pool: (a) supervision label progression from raw detector order through raw_hit (Any-GT), new_hit (Bipartite), and tiou_weighted (MARS), and (b) diverging comparison of leave-one-group-out recall drops and GT-count scaling gains.</em>
</p>

### Video-LLM Zero-Shot Reference (530 Multi-Moment Queries)

Unlike the fixed Top-3 DETR evaluations above, Qwen3-VL-8B is evaluated under **unbudgeted / variable-length output (`top_k=None`)** across all emitted timestamps.

| Model | Setting | Avg. Predicted Segments (GT = 2.7) | Full-Coverage Recall (tIoU ≥ 0.3) |
| :--- | :--- | :---: | :---: |
| Qwen3-VL-8B | Zero-shot, unbudgeted / variable-length (`top_k=None`) | 1.3 | 9.6% |

## Repository Structure

| Path | Description |
| :--- | :--- |
| [src/splits.py](src/splits.py) | QVHighlights I/O and 474-source-video 5-fold `GroupKFold` with zero-leakage assertions |
| [src/candidates.py](src/candidates.py) | 2s multi-scale saliency peak completion (`2 / 4 / 6 / 8 / 12` clips) and Top-1-excluded cross-scale stats |
| [src/features.py](src/features.py) | 25-dim zero-GT feature extractor (21 static + 4 dynamic set/coverage dims, merged union ratio) |
| [src/matching.py](src/matching.py) | Hungarian maximum-weight bipartite matching (`tIoU < 0.3` masked) and `raw_hit` / `new_hit` / `tiou_weighted` targets |
| [src/model.py](src/model.py) | 73,729-param `ListwiseSetReranker`, optional Pre-LN `SetAttentionReranker`, and L1-normalized `ListNetLoss` |
| [src/infer.py](src/infer.py) | Greedy Top-3 set selection with dynamic 4-dim updates and shared `select_next_with_nms` (`IoU >= 0.60`) |
| [src/trainer.py](src/trainer.py) | 5-fold CV loop with train-fold-only scaling, scheduled sampling (`1.0 → 0.5`), and unified rollout NMS |
| [src/metrics.py](src/metrics.py) | Top-K segment recall, multi-threshold (`@0.3 / @0.5 / @0.7`), GT-bucket gains, and miss attribution |
| [scripts/convert_upstream_preds.py](scripts/convert_upstream_preds.py) | Upstream DETR submission normalizer with 2s saliency length validation (`±1` clip tolerance) |
| [tests/](tests/) | Unit tests for source-video disjointness, zero-GT APIs, cross-scale symmetry, two-stage NMS, matching, and equivariance |

## Usage

```bash
pip install -r requirements.txt

# run anti-leakage, feature symmetry, two-stage NMS, and matching unit tests
pytest tests/

# normalize and validate upstream detector submission JSONL (verifies 2s saliency length)
python scripts/convert_upstream_preds.py \
  --input /path/to/hl_val_submission.jsonl \
  --annotations data/raw/highlight_val_release.jsonl \
  --output data/predictions/moment_detr_val_preds.jsonl

# 5-fold GroupKFold training and evaluation (default single seed; generates oof_predictions.jsonl and @0.3/@0.5/@0.7 metrics)
python scripts/run_cv.py --config configs/moment_detr.yaml --label-mode tiou_weighted
python scripts/run_cv.py --config configs/qd_detr.yaml --label-mode tiou_weighted
python scripts/run_cv.py --config configs/cg_detr.yaml --label-mode tiou_weighted

# error attribution (reads oof_predictions.jsonl generated above to report 28 / 77 Top-3 first hits)
python scripts/diagnose_miss.py --config configs/moment_detr.yaml

# optional: multi-seed stability check (mean ± std; saves oof_predictions_seed{seed}.jsonl) and SetAttentionReranker ablation
python scripts/run_cv.py --config configs/moment_detr.yaml --seeds 42 123 3407
python scripts/run_cv.py --config configs/moment_detr.yaml --arch set_transformer

# label, feature-group (all 5 groups), GT-bucket, and optional architecture ablations
python scripts/run_ablation.py --config configs/moment_detr.yaml --compare-arch

# zero-shot Qwen3-VL-8B reference (unbudgeted / variable-length output, top_k=None)
python scripts/eval_qwen3vl_zeroshot.py \
  --mode infer \
  --annotations data/raw/highlight_val_release.jsonl \
  --video-dir /path/to/qvhighlights_val_videos \
  --predictions data/predictions/qwen3vl_zeroshot_val_preds.jsonl
python scripts/eval_qwen3vl_zeroshot.py \
  --mode evaluate \
  --annotations data/raw/highlight_val_release.jsonl \
  --predictions data/predictions/qwen3vl_zeroshot_val_preds.jsonl
```

See [data/README.md](data/README.md) for QVHighlights annotation and upstream prediction formatting details.

## References

- **Moment-DETR** (NeurIPS 2021) & QVHighlights annotations: [jayleicn/moment_detr](https://github.com/jayleicn/moment_detr)
- **QD-DETR** (CVPR 2023): [wjun0830/QD-DETR](https://github.com/wjun0830/QD-DETR)
- **CG-DETR** (Pattern Recognition 2026): [wjun0830/CGDETR](https://github.com/wjun0830/CGDETR)
- **QV-M2 / FlashMMR** (NeurIPS 2025): [arXiv:2510.17218](https://arxiv.org/abs/2510.17218)
