#!/usr/bin/env python3
"""Normalize and validate Moment-DETR / QD-DETR / CG-DETR validation JSONL exports."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.splits import load_jsonl, load_qvhighlights_annotations, save_jsonl


def normalize_upstream_predictions(
    raw_rows: list[dict[str, Any]],
    annotations_path: Path,
    clip_duration: float = 2.0,
    min_gt_moments: int = 2,
    default_duration: float = 150.0,
) -> list[dict[str, Any]]:
    """Canonicalize field names and validate 2s saliency curves against annotations."""
    queries = load_qvhighlights_annotations(
        annotations_path,
        min_gt_moments=min_gt_moments,
        default_duration=default_duration,
    )
    query_by_qid = {q.qid: q for q in queries}

    raw_by_qid: dict[int, dict[str, Any]] = {}
    for row in raw_rows:
        if "qid" not in row:
            raise ValueError("Upstream prediction record missing required key 'qid'")
        raw_by_qid[int(row["qid"])] = row

    missing_qids = [q.qid for q in queries if q.qid not in raw_by_qid]
    if missing_qids:
        raise ValueError(
            f"Missing {len(missing_qids)} multi-moment qids in upstream predictions "
            f"(first 5: {missing_qids[:5]})."
        )

    normalized: list[dict[str, Any]] = []
    for q in queries:
        row = raw_by_qid[q.qid]
        raw_windows = row.get("pred_relevant_windows")
        if raw_windows is None:
            raw_windows = row.get("pred_windows")
        if raw_windows is None:
            raise ValueError(
                f"qid={q.qid}: missing 'pred_relevant_windows' (or 'pred_windows')."
            )

        cleaned_windows: list[list[float]] = []
        for w in raw_windows:
            if len(w) < 2:
                continue
            s = max(0.0, min(float(w[0]), q.duration))
            e = max(0.0, min(float(w[1]), q.duration))
            score = float(w[2]) if len(w) >= 3 else 0.0
            if e > s:
                cleaned_windows.append([round(s, 4), round(e, 4), round(score, 6)])
        cleaned_windows.sort(key=lambda item: item[2], reverse=True)

        sal_raw = row.get("pred_saliency_scores")
        if sal_raw is None:
            sal_raw = row.get("saliency_scores")
        if sal_raw is None or len(sal_raw) == 0:
            raise ValueError(
                f"qid={q.qid}: missing or empty 'pred_saliency_scores'. "
                "Export clip-level saliency scores from the upstream detector eval script "
                "(e.g., retain 'pred_saliency_scores' in hl_val_submission.jsonl; see data/README.md)."
            )

        expected_clips = int(round(q.duration / clip_duration))
        clip_diff = abs(len(sal_raw) - expected_clips)
        if clip_diff > 1:
            raise ValueError(
                f"qid={q.qid}: pred_saliency_scores length {len(sal_raw)} differs by {clip_diff} clips "
                f"from expected round(duration / {clip_duration}) = {expected_clips} "
                f"(duration={q.duration}s)."
            )
        if clip_diff == 1:
            warnings.warn(
                f"qid={q.qid}: pred_saliency_scores length {len(sal_raw)} differs by 1 clip "
                f"from expected {expected_clips} (duration={q.duration}s); keeping record.",
                UserWarning,
                stacklevel=2,
            )

        normalized.append(
            {
                "qid": q.qid,
                "vid": q.vid,
                "pred_relevant_windows": cleaned_windows,
                "pred_saliency_scores": [float(v) for v in sal_raw],
            }
        )

    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize and validate upstream DETR validation JSONL exports."
    )
    parser.add_argument("--input", type=str, required=True, help="Raw upstream JSONL submission file.")
    parser.add_argument(
        "--annotations",
        type=str,
        default="data/raw/highlight_val_release.jsonl",
        help="QVHighlights validation annotations JSONL.",
    )
    parser.add_argument("--output", type=str, required=True, help="Normalized output JSONL path.")
    parser.add_argument("--clip-duration", type=float, default=2.0)
    parser.add_argument("--min-gt-moments", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    ann_path = Path(args.annotations)
    if not in_path.exists() or not ann_path.exists():
        raise FileNotFoundError(
            f"Missing input file(s): input={in_path}, annotations={ann_path}"
        )

    raw_rows = load_jsonl(in_path)
    cleaned = normalize_upstream_predictions(
        raw_rows=raw_rows,
        annotations_path=ann_path,
        clip_duration=args.clip_duration,
        min_gt_moments=args.min_gt_moments,
    )
    out_path = Path(args.output)
    save_jsonl(cleaned, out_path)
    print(f"Validated and wrote {len(cleaned)} multi-moment prediction records -> {out_path}")


if __name__ == "__main__":
    main()
