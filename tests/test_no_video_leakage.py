"""Tests for 474-source-video 5-fold GroupKFold split and leakage assertions."""

from __future__ import annotations

import numpy as np
import pytest

from src.splits import (
    QueryRecord,
    create_group_kfold_splits,
    extract_source_video_id,
    filter_multi_moment_queries,
    summarize_splits,
    verify_no_video_leakage,
)


def _make_qvh_like_530() -> list[QueryRecord]:
    records: list[QueryRecord] = []
    for idx in range(474):
        src = f"yt_{idx:03d}_abc" if idx % 7 == 0 else f"ytVid{idx:04d}"
        vid = f"{src}_0.0_150.0"
        records.append(
            QueryRecord(idx, vid, extract_source_video_id(vid), f"q{idx}", 150.0, ((10.0, 24.0), (80.0, 96.0)))
        )
    for extra in range(56):
        src_idx = extra * 3
        src = f"yt_{src_idx:03d}_abc" if src_idx % 7 == 0 else f"ytVid{src_idx:04d}"
        start = 150.0 if extra % 2 == 0 else 0.0
        vid = f"{src}_{start}_{start + 150.0}"
        records.append(
            QueryRecord(
                474 + extra,
                vid,
                extract_source_video_id(vid),
                f"extra{extra}",
                150.0,
                ((16.0, 30.0), (62.0, 78.0), (114.0, 130.0)),
            )
        )
    return records


def test_extract_source_video_id() -> None:
    assert extract_source_video_id("NUsG9BgSes0_210.0_360.0") == "NUsG9BgSes0"
    assert extract_source_video_id("ab_cd_ef123_60.0_210.0") == "ab_cd_ef123"
    assert extract_source_video_id("vid_12_34_0_150") == "vid_12_34"
    assert extract_source_video_id("plain_video_id") == "plain_video_id"


def test_filter_multi_moment_queries() -> None:
    raw = [
        {"qid": 1, "vid": "v1_0.0_150.0", "relevant_windows": [[10, 20]]},
        {"qid": 2, "vid": "v2_0.0_150.0", "relevant_windows": [[10, 20], [50, 60]]},
        {"qid": 3, "vid": "v3_0.0_150.0", "relevant_windows": [[10, 20], [50, 60], [90, 100]]},
    ]
    assert [r["qid"] for r in filter_multi_moment_queries(raw, min_gt_moments=2)] == [2, 3]


def test_five_fold_group_kfold_disjoint_source_videos() -> None:
    queries = _make_qvh_like_530()
    assert len(queries) == 530
    assert len({q.source_video_id for q in queries}) == 474

    folds = create_group_kfold_splits(queries, n_splits=5)
    assert len(folds) == 5

    val_seen: set[int] = set()
    for tr_idx, va_idx in folds:
        tr_vids = {queries[int(i)].source_video_id for i in tr_idx}
        va_vids = {queries[int(i)].source_video_id for i in va_idx}
        assert tr_vids.isdisjoint(va_vids)
        val_seen.update(int(i) for i in va_idx)

    assert val_seen == set(range(530))
    summary = summarize_splits(folds, queries)
    assert summary["num_unique_source_videos"] == 474
    assert all(f["source_video_overlap"] == 0 for f in summary["folds"])


def test_verify_no_video_leakage_raises_on_same_source_split() -> None:
    queries = [
        QueryRecord(0, "sameSrc_0.0_150.0", "sameSrc", "q0", 150.0, ((0, 10), (20, 30))),
        QueryRecord(1, "sameSrc_150.0_300.0", "sameSrc", "q1", 150.0, ((10, 20), (40, 50))),
        QueryRecord(2, "otherA_0.0_150.0", "otherA", "q2", 150.0, ((0, 10), (20, 30))),
        QueryRecord(3, "otherB_0.0_150.0", "otherB", "q3", 150.0, ((0, 10), (20, 30))),
    ]
    bad_folds = [
        (np.array([0, 2]), np.array([1, 3])),
        (np.array([1, 3]), np.array([0, 2])),
    ]
    with pytest.raises(AssertionError, match="source_video_id leakage"):
        verify_no_video_leakage(bad_folds, queries)
