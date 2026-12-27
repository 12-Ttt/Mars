"""QVHighlights loading and source-video GroupKFold splitting."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

# QVHighlights vid format: <youtube_id>_<start>_<end>; greedy group 1 keeps underscores in YouTube IDs.
_QVH_VID_RE = re.compile(r"^(.+)_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class QueryRecord:
    qid: int
    vid: str
    source_video_id: str
    query: str
    duration: float
    gt_windows: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class DetectorPrediction:
    qid: int
    pred_windows: tuple[tuple[float, float, float], ...]
    saliency_scores: np.ndarray


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}") from exc
    return records


def save_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def extract_source_video_id(vid: str) -> str:
    """Strip trailing clip timestamps from a QVHighlights vid."""
    m = _QVH_VID_RE.match(vid.strip())
    return m.group(1) if m else vid.strip()


def load_qvhighlights_annotations(
    path: str | Path,
    min_gt_moments: int = 2,
    default_duration: float = 150.0,
) -> list[QueryRecord]:
    """Load QVHighlights JSONL and keep queries with at least min_gt_moments windows."""
    queries: list[QueryRecord] = []
    for item in load_jsonl(path):
        duration = float(item.get("duration", default_duration))
        windows: list[tuple[float, float]] = []
        for w in item.get("relevant_windows", []):
            s = max(0.0, min(float(w[0]), duration))
            e = max(0.0, min(float(w[1]), duration))
            if e > s:
                windows.append((s, e))
        if len(windows) < min_gt_moments:
            continue
        windows.sort(key=lambda x: (x[0], x[1]))
        vid = str(item["vid"])
        queries.append(
            QueryRecord(
                qid=int(item["qid"]),
                vid=vid,
                source_video_id=extract_source_video_id(vid),
                query=str(item.get("query", "")),
                duration=duration,
                gt_windows=tuple(windows),
            )
        )
    return queries


def load_detector_predictions(path: str | Path) -> dict[int, DetectorPrediction]:
    """Load detector predictions JSONL (Moment-DETR / QD-DETR / CG-DETR format)."""
    preds: dict[int, DetectorPrediction] = {}
    for item in load_jsonl(path):
        qid = int(item["qid"])
        windows: list[tuple[float, float, float]] = []
        for w in item.get("pred_relevant_windows", []):
            if len(w) < 2:
                continue
            s, e = float(w[0]), float(w[1])
            score = float(w[2]) if len(w) >= 3 else 0.0
            if e > s:
                windows.append((s, e, score))
        windows.sort(key=lambda x: x[2], reverse=True)

        sal_raw = item.get("pred_saliency_scores")
        if sal_raw is None:
            sal_raw = item.get("saliency_scores", [])
        sal = np.asarray(sal_raw, dtype=np.float32).reshape(-1)
        preds[qid] = DetectorPrediction(
            qid=qid,
            pred_windows=tuple(windows),
            saliency_scores=sal,
        )
    return preds


def filter_multi_moment_queries(
    queries: Sequence[Any], min_gt_moments: int = 2
) -> list[Any]:
    out: list[Any] = []
    for q in queries:
        windows = q["relevant_windows"] if isinstance(q, dict) else q.gt_windows
        if len(windows) >= min_gt_moments:
            out.append(q)
    return out


def _source_vid(record: Any) -> str:
    if isinstance(record, dict):
        return str(record.get("source_video_id") or extract_source_video_id(str(record["vid"])))
    if hasattr(record, "source_video_id") and record.source_video_id:
        return str(record.source_video_id)
    return extract_source_video_id(str(record.vid))


def verify_no_video_leakage(
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    queries: Sequence[Any],
) -> None:
    """Assert zero source_video_id overlap between train and val in every fold."""
    n = len(queries)
    src_vids = [_source_vid(q) for q in queries]
    all_val: list[int] = []

    for fold_id, (train_idx, val_idx) in enumerate(folds):
        train_set = {int(i) for i in train_idx}
        val_set = {int(i) for i in val_idx}
        if not train_set.isdisjoint(val_set):
            raise AssertionError(f"Fold {fold_id}: overlapping train/val indices")
        if len(train_set) + len(val_set) != n:
            raise AssertionError(f"Fold {fold_id}: incomplete index partition")

        train_vids = {src_vids[i] for i in train_set}
        val_vids = {src_vids[i] for i in val_set}
        leaked = train_vids & val_vids
        if leaked:
            raise AssertionError(
                f"Fold {fold_id}: source_video_id leakage detected: {sorted(leaked)[:5]}"
            )
        all_val.extend(val_set)

    if len(all_val) != n or set(all_val) != set(range(n)):
        raise AssertionError("Validation folds do not cover every query exactly once")


def create_group_kfold_splits(
    queries: Sequence[Any],
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build 5-fold GroupKFold splits grouped by source_video_id."""
    if len(queries) < n_splits:
        raise ValueError(f"Need at least {n_splits} queries, got {len(queries)}")
    groups = np.asarray([_source_vid(q) for q in queries], dtype=object)
    if len(set(groups.tolist())) < n_splits:
        raise ValueError(f"Need at least {n_splits} unique source videos")

    gkf = GroupKFold(n_splits=n_splits)
    folds = [
        (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
        for tr, va in gkf.split(np.zeros(len(queries), dtype=np.int8), groups=groups)
    ]
    verify_no_video_leakage(folds, queries)
    return folds


def summarize_splits(
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    queries: Sequence[Any],
) -> dict[str, Any]:
    src_vids = [_source_vid(q) for q in queries]
    per_fold = []
    for fold_id, (tr, va) in enumerate(folds):
        tr_v = {src_vids[int(i)] for i in tr}
        va_v = {src_vids[int(i)] for i in va}
        per_fold.append(
            {
                "fold": fold_id,
                "train_queries": int(len(tr)),
                "val_queries": int(len(va)),
                "train_source_videos": len(tr_v),
                "val_source_videos": len(va_v),
                "source_video_overlap": len(tr_v & va_v),
            }
        )
    return {
        "num_queries": len(queries),
        "num_unique_source_videos": len(set(src_vids)),
        "n_splits": len(folds),
        "folds": per_fold,
    }
