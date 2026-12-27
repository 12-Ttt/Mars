# Data Format and Setup

MARS takes public QVHighlights annotations and validation predictions exported by Moment-DETR, QD-DETR, or CG-DETR. Raw video features are not needed for reranker training or evaluation.

## Directory Layout

```text
data/
├── raw/
│   └── highlight_val_release.jsonl
└── predictions/
    ├── moment_detr_val_preds.jsonl
    ├── qd_detr_val_preds.jsonl
    ├── cg_detr_val_preds.jsonl
    └── qwen3vl_zeroshot_val_preds.jsonl
```

Filtering `highlight_val_release.jsonl` by `len(relevant_windows) >= 2` selects the 530 multi-moment validation queries covering 474 unique source videos (`source_video_id` is parsed by stripping the trailing `_<start>_<end>` suffix from `vid`).

## Sources and Upstream Saliency Export Notes

- **QVHighlights val annotations**: download `highlight_val_release.jsonl` from [jayleicn/moment_detr](https://github.com/jayleicn/moment_detr) and put it under `data/raw/`.
- **Moment-DETR / QD-DETR / CG-DETR predictions**: run validation inference from [jayleicn/moment_detr](https://github.com/jayleicn/moment_detr), [wjun0830/QD-DETR](https://github.com/wjun0830/QD-DETR), or [wjun0830/CGDETR](https://github.com/wjun0830/CGDETR) to export `hl_val_submission.jsonl`.
- **Important note on `pred_saliency_scores`**: standard QVHighlights evaluation scripts write both `pred_relevant_windows` and `pred_saliency_scores` into `hl_val_submission.jsonl`, but some downstream forks strip `pred_saliency_scores` when computing MR-only metrics. Make sure clip-level saliency scores are retained during export and match `round(duration / 2.0)` (75 clips for standard 150s QVHighlights videos).

## Normalizing and Validating Upstream Exports

Run `scripts/convert_upstream_preds.py` on raw upstream submission files before training or attribution. The script canonicalizes `pred_windows` / `pred_relevant_windows` and `saliency_scores` / `pred_saliency_scores`, checks that every multi-moment `qid` is present, and verifies that `pred_saliency_scores` is non-empty with length within `±1` clip of `round(duration / 2.0)` (warning on a 1-clip offset and raising on larger mismatches):

```bash
python scripts/convert_upstream_preds.py \
  --input /path/to/moment_detr_hl_val_submission.jsonl \
  --annotations data/raw/highlight_val_release.jsonl \
  --output data/predictions/moment_detr_val_preds.jsonl

python scripts/convert_upstream_preds.py \
  --input /path/to/qd_detr_hl_val_submission.jsonl \
  --annotations data/raw/highlight_val_release.jsonl \
  --output data/predictions/qd_detr_val_preds.jsonl

python scripts/convert_upstream_preds.py \
  --input /path/to/cg_detr_hl_val_submission.jsonl \
  --annotations data/raw/highlight_val_release.jsonl \
  --output data/predictions/cg_detr_val_preds.jsonl
```

## JSONL Schemas

### `data/raw/highlight_val_release.jsonl`

```json
{
  "qid": 2579,
  "query": "A woman folds paper on a wooden desk.",
  "duration": 150,
  "vid": "NUsG9BgSes0_210.0_360.0",
  "relevant_windows": [[12, 26], [66, 80], [118, 132]]
}
```

### `data/predictions/*_val_preds.jsonl`

```json
{
  "qid": 2579,
  "pred_relevant_windows": [
    [13.4, 27.1, 0.914],
    [11.8, 25.6, 0.872],
    [14.2, 28.5, 0.831]
  ],
  "pred_saliency_scores": [0.12, 0.15, 0.08]
}
```

> Note: Only the first three values of `pred_saliency_scores` are shown above for brevity; a standard 150 s QVHighlights video contains 75 two-second clip scores.

`pred_relevant_windows` stores `[start_sec, end_sec, score]` spans sorted by confidence descending, and `pred_saliency_scores` (or `saliency_scores`) stores the full 2s clip-level saliency sequence.

### `data/predictions/qwen3vl_zeroshot_val_preds.jsonl`

```json
{
  "qid": 2579,
  "pred_windows": [[12.0, 26.0]],
  "raw_response": "[[12.0, 26.0]]"
}
```

If `pred_windows` is absent, `scripts/eval_qwen3vl_zeroshot.py` parses timestamp intervals from `raw_response`.
