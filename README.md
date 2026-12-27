# MARS: Multi-Moment Attribution and Set Reranking

[![Unit Tests](https://github.com/12-Ttt/MARS/actions/workflows/ci.yml/badge.svg)](https://github.com/12-Ttt/MARS/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-4A9470)](LICENSE)

[Why MARS?](#why-mars) · [Method](#method) · [Results](#results) · [Quick Start](#quick-start)

Lightweight, training-free-backbone set reranking and error attribution for multi-moment video temporal grounding (`GT ≥ 2`) on QVHighlights. MARS completes missed spans from 2s multi-scale saliency curves and trains a **74K-parameter Listwise MLP** (sub-millisecond CPU inference) with Hungarian marginal bipartite matching gains.

<p align="center">
  <img src="assets/architecture.png" width="94%" alt="Overall framework of MARS"/>
  <br/>
  <em>Figure 1. MARS pipeline: 2 s multi-scale saliency completion, 25-dim zero-GT features, Hungarian marginal bipartite supervision, and iterative Top-3 greedy reranking.</em>
</p>

## Why MARS?

DETR-based temporal grounding detectors rank segments independently by confidence and return a fixed Top-K list, often clustering predictions on one salient event while missing others. Compared to retraining heavy multi-moment architectures or using static NMS:

| Approach | Examples | Backbone Retrain | Plug-and-Play | Set Redundancy Handling | Miss Attribution |
| :--- | :--- | :---: | :---: | :---: | :---: |
| DETR Detectors | Moment-DETR / QD-DETR / CG-DETR | Yes | No | Independent Top-K | No |
| Multi-Moment Models | FlashMMR (QV-M2 benchmark) | Yes | No | Dedicated network | No |
| Rule Post-Processing | NMS / Soft-NMS | No | Yes | Hard filtering only | No |
| **MARS (Ours)** | **Completion + 74K MLP Reranker** | **No** | **Yes (3 DETR gens)** | **Bipartite marginal gain** | **474-video GroupKFold** |

- **High ROI, zero backbone retraining**: Plugs directly onto exported detector predictions and 2s saliency curves; lifts QD-DETR (`32.7% → 37.0%`) to approach raw CG-DETR (`36.8%`).
- **Label-metric alignment**: Replaces independent hit labels with continuous Hungarian marginal gains so training matches fixed Top-K set coverage.
- **Leakage-free diagnosis**: Strict 5-fold `GroupKFold` across all 474 unique source videos separates recoverable ranking misses (`77 / 95`) from perception upper bounds (`18 / 95`).

## Method

- **Candidate Completion**: Aggregate 2s saliency curves over 5 window scales (`2 / 4 / 6 / 8 / 12` clips), extract peaks, and merge with raw Top-10 boxes at `merge_iou_threshold = 0.75` (~20–30 candidates/query). Cross-scale overlap stats exclude the Top-1 scale (`ranked[1:]`) to prevent `1.0` self-match bias between peaks and detector boxes.
- **25-Dim Zero-GT Features** (inference-safe): 21 static dims — saliency (6), boundary (5), temporal (5), cross-scale consistency (5) — plus 4 dynamic dims: pairwise `max_iou`, `mean_iou`, `is_adjacent` against selected set `S`, and merged global coverage ratio `union_duration(S) / video_duration` interacting nonlinearly inside the MLP. *(Optional `--include-detector-prior` adds 2 prior dims for ablations.)*
- **Marginal Bipartite Supervision & Two-Stage NMS**: Conditioned on selected set `S` and ground truth `G` (`tIoU < 0.3` masked to `0`), each candidate `c` receives a marginal Hungarian matching gain optimized via L1-normalized `ListNetLoss`:

$$
y(c \mid S) = \mathrm{Match}(S \cup \{c\}, G) - \mathrm{Match}(S, G)
$$

$$
\mathcal{L}_{\mathrm{ListNet}}(s, y) = -\sum_{i} p_i \log \mathrm{softmax}(s)_i, \qquad p_i = \frac{y_i}{\sum_{j} y_j} \quad \left(\sum_{j} y_j > 0\right)
$$

The default reranker is a 3-layer MLP (`25 → 256 → 256 → 1`, LayerNorm, ReLU, dropout 0.1; exact **73,729** params; optional Pre-LN `SetAttentionReranker` via `--arch set_transformer`). Scheduled sampling (`oracle_prob: 1.0 → 0.5`) and greedy Top-3 inference share the same `select_next_with_nms` step at `nms_iou_threshold = 0.60`.

## Results

Evaluated on the 530 multi-moment queries (`GT ≥ 2`) in QVHighlights val under 5-fold source-video `GroupKFold` (474 unique videos) and a fixed Top-3 budget (`tIoU ≥ 0.3`).

### Main Results & Cross-Detector Transfer

| Detector | Venue | Raw Top-3 | + MARS Top-3 | Gain | Top-10 Missed → Recoverable |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Moment-DETR | NeurIPS 2021 | 25.52% | **30.68%** | **+5.16 pp** | 95 → 77 (81.1%, 28 hit Top-3) |
| QD-DETR | CVPR 2023 | 32.7% | **37.0%** | **+4.3 pp** | 46 → 31 (67.4%) |
| CG-DETR | PR 2026 | 36.8% | **40.7%** | **+3.9 pp** | 31 → 19 (61.3%) |

- **Moment-DETR coverage**: `GT ≤ 3` full-coverage queries increase from **`43 → 73`**; Top-3 recall gains scale with GT density (`2 / 3 / 4+` segments: **`+3.0 / +6.2 / +8.5 pp`**).
- **Video-LLM zero-shot reference** (unbudgeted / variable-length output, `top_k=None`): `Qwen3-VL-8B` predicts only **`1.3`** segments on average (GT `2.7`) with **`9.6%`** full-coverage recall, confirming multi-moment under-recall persists in generative Video-LLMs.

<p align="center">
  <img src="assets/cross_detector_bars.png" width="76%" alt="Cross-detector Top-3 segment recall comparison"/>
  <br/>
  <em>Figure 2. Cross-detector Top-3 segment recall (@ tIoU ≥ 0.3); QD-DETR + MARS (37.0%) approaches raw CG-DETR (36.8%) without backbone retraining.</em>
</p>

<p align="center">
  <img src="assets/timeline_comparison.png" width="90%" alt="Timeline comparison between raw detector Top-3 and MARS Top-3"/>
  <br/>
  <em>Figure 3. Qualitative 150 s timeline examples showing rescue of Top-10 all-missed queries, recovery from Top-3 redundancy collapse, and multi-moment coverage.</em>
</p>

### Ablations (Fixed Candidate Pool, Moment-DETR)

| Setting | Variant | Top-3 Recall | Delta |
| :--- | :--- | :---: | :---: |
| **Label Alignment** | Raw detector order | 25.52% | — |
| | `raw_hit (Any-GT)` | 27.54% | +2.02 pp |
| | `new_hit (Bipartite)` | 30.23% | +4.71 pp |
| | **`tiou_weighted (MARS)`** | **30.68%** | **+5.16 pp** |
| **Feature Removal** *(Top-2 groups)* | w/o Selected-Set IoU & Coverage (4d) | 28.58% | −2.1 pp vs. Full |
| | w/o Cross-Scale Consistency (5d) | 29.38% | −1.3 pp vs. Full |

*(Note: `scripts/run_ablation.py` evaluates leave-one-group-out across all 5 feature groups by default; the table highlights the top-2 most impactful groups.)*

<details>
<summary><b>More plots: Error Attribution Funnel & Full Ablation Breakdown</b></summary>
<br/>
<p align="center">
  <img src="assets/attribution_funnel.png" width="90%" alt="Error attribution funnel and recoverable share"/>
  <br/>
  <em>Error attribution on Moment-DETR (95 missed → 77 recoverable + 18 perception bound → 28 Top-3 first hits) and recoverable share across detectors.</em>
</p>
<p align="center">
  <img src="assets/ablation_breakdown.png" width="90%" alt="Label alignment, feature removal, and GT-count scaling"/>
  <br/>
  <em>Label progression, top-2 feature group removal drops, and GT-count scaling gains.</em>
</p>
</details>

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/   # 18 unit tests: anti-leakage, zero-GT APIs, symmetry, two-stage NMS, matching

# 1. Normalize & validate upstream DETR submission JSONL (see data/README.md)
python scripts/convert_upstream_preds.py \
  --input /path/to/hl_val_submission.jsonl \
  --annotations data/raw/highlight_val_release.jsonl \
  --output data/predictions/moment_detr_val_preds.jsonl

# 2. 5-fold source-video GroupKFold CV (~3–4 min on CPU)
python scripts/run_cv.py --config configs/moment_detr.yaml --label-mode tiou_weighted
python scripts/run_cv.py --config configs/qd_detr.yaml --label-mode tiou_weighted
python scripts/run_cv.py --config configs/cg_detr.yaml --label-mode tiou_weighted

# 3. Miss attribution (reads oof_predictions.jsonl from step 2) & full ablations
python scripts/diagnose_miss.py --config configs/moment_detr.yaml
python scripts/run_ablation.py --config configs/moment_detr.yaml --compare-arch
```

<details>
<summary><b>Optional commands (Multi-seed, Set-Attention, Qwen3-VL) & Repository Layout</b></summary>

```bash
# Multi-seed stability check & optional SetAttentionReranker
python scripts/run_cv.py --config configs/moment_detr.yaml --seeds 42 2218 612
python scripts/run_cv.py --config configs/moment_detr.yaml --arch set_transformer

# Zero-shot Qwen3-VL-8B reference (unbudgeted, top_k=None)
python scripts/eval_qwen3vl_zeroshot.py --mode infer \
  --annotations data/raw/highlight_val_release.jsonl \
  --video-dir /path/to/qvhighlights_val_videos \
  --predictions data/predictions/qwen3vl_zeroshot_val_preds.jsonl
python scripts/eval_qwen3vl_zeroshot.py --mode evaluate \
  --annotations data/raw/highlight_val_release.jsonl \
  --predictions data/predictions/qwen3vl_zeroshot_val_preds.jsonl
```

```text
├── configs/   # moment_detr / qd_detr / cg_detr / ablation_features YAML configs
├── data/      # data/README.md (QVHighlights & upstream JSONL schemas)
├── src/       # splits, candidates, features, matching, model, infer, trainer, metrics
├── scripts/   # convert_upstream_preds, run_cv, diagnose_miss, run_ablation, eval_qwen3vl_zeroshot
└── tests/     # 18 unit tests (video disjointness, zero-GT features, symmetry, two-stage NMS)
```

</details>

## References

- **Moment-DETR** (NeurIPS 2021) & QVHighlights: [jayleicn/moment_detr](https://github.com/jayleicn/moment_detr)
- **QD-DETR** (CVPR 2023): [wjun0830/QD-DETR](https://github.com/wjun0830/QD-DETR)
- **CG-DETR** (Pattern Recognition 2026): [wjun0830/CGDETR](https://github.com/wjun0830/CGDETR)
- **QV-M2 / FlashMMR** (NeurIPS 2025): [arXiv:2510.17218](https://arxiv.org/abs/2510.17218)
