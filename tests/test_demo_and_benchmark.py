"""Tests for the model-free logic behind the demo and the encoder benchmark."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.encoder_export.metrics import (
    latency_summary,
    mean_cosine,
    retrieval_metrics,
    retrieval_ranks,
)
from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED
from data.config.search_weights import RRF_K
from demo.index_video import assign_shots, parse_showinfo_times
from demo.search_video import collapse_to_shots, format_time, fuse_anchors, load_index


def unit(*values: float) -> list[float]:
    vector = np.asarray(values, dtype=np.float32)
    return (vector / np.linalg.norm(vector)).tolist()


def test_perfect_encoder_ranks_every_target_first():
    gallery = np.eye(4)
    assert retrieval_ranks(gallery, gallery, np.arange(4)).tolist() == [1, 1, 1, 1]


def test_metrics_follow_the_rank_of_the_target():
    gallery = np.asarray([unit(1, 0), unit(0.8, 0.6), unit(0, 1)])
    queries = np.asarray([unit(1, 0)])
    scores = retrieval_metrics(queries, gallery, np.asarray([1]))
    assert scores["recall_at_1"] == 0.0
    assert scores["recall_at_5"] == 1.0
    assert scores["mrr"] == pytest.approx(0.5)


def test_constant_encoder_cannot_win_on_ties():
    gallery = np.ones((10, 2)) / np.sqrt(2)
    queries = np.ones((1, 2)) / np.sqrt(2)
    assert retrieval_ranks(queries, gallery, np.asarray([0])).tolist() == [10]


def test_ranks_reject_mismatched_targets():
    with pytest.raises(ValueError):
        retrieval_ranks(np.eye(2), np.eye(2), np.asarray([0]))


def test_latency_summary_needs_samples():
    with pytest.raises(ValueError):
        latency_summary([])
    assert latency_summary([1.0, 2.0, 3.0]) == (2.0, pytest.approx(2.9))


def test_mean_cosine_of_identical_embeddings_is_one():
    vectors = np.asarray([unit(1, 2), unit(3, 4)])
    assert mean_cosine(vectors, vectors) == pytest.approx(1.0)


def test_showinfo_timestamps_are_parsed_in_order():
    log = "[Parsed_showinfo_1] n:0 pts:0 pts_time:0.5 \n[x] n:1 pts:9 pts_time:12.25 "
    assert parse_showinfo_times(log) == [0.5, 12.25]


def test_a_cut_starts_a_new_shot():
    assert assign_shots([0.0, 4.9, 5.0, 11.0], [5.0, 10.0]) == [0, 0, 1, 2]


def test_rrf_sums_the_reciprocal_rank_of_each_anchor():
    vectors = np.asarray([unit(1, 0), unit(0, 1), unit(1, 1)])
    anchors = np.asarray([unit(1, 0.1), unit(0.1, 1)])
    fused = fuse_anchors(anchors, vectors, limit=3)
    assert fused[2] == pytest.approx(2 / (RRF_K + 2))
    assert fused[0] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 3))


def test_a_long_shot_only_occupies_one_result():
    table = pd.DataFrame(
        {
            "frame_id": range(4),
            "shot_id": [7, 7, 7, 8],
            "time_s": [1.0, 2.0, 3.0, 4.0],
            "path": [f"f{index}.jpg" for index in range(4)],
        }
    )
    moments = collapse_to_shots({0: 0.5, 1: 0.9, 2: 0.4, 3: 0.3}, table, top_k=5)
    assert [(moment.shot_id, moment.frame_id) for moment in moments] == [(7, 1), (8, 3)]


def test_format_time():
    assert format_time(125.9) == "02:05"


def _write_index(directory, **overrides):
    vectors = np.zeros((2, CLIP_EMBEDDING_DIM), dtype=np.float32)
    table = pd.DataFrame(
        {"frame_id": [0, 1], "shot_id": [0, 0], "time_s": [0.0, 1.0], "path": ["a", "b"]}
    )
    np.save(directory / "embeddings.npy", vectors)
    table.to_parquet(directory / "frames.parquet", index=False)
    meta = {
        "model": CLIP_MODEL_NAME,
        "pretrained": CLIP_PRETRAINED,
        "dimension": CLIP_EMBEDDING_DIM,
        "rows": 2,
    }
    meta.update(overrides)
    (directory / "index.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_index_opens_when_metadata_matches(tmp_path):
    _write_index(tmp_path)
    vectors, table = load_index(tmp_path)
    assert len(vectors) == len(table) == 2


def test_index_from_another_vector_space_is_refused(tmp_path):
    _write_index(tmp_path, model="ViT-L-14")
    with pytest.raises(ValueError, match="model"):
        load_index(tmp_path)


def test_index_with_inconsistent_rows_is_refused(tmp_path):
    _write_index(tmp_path, rows=3)
    with pytest.raises(ValueError, match="row count"):
        load_index(tmp_path)
