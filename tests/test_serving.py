"""Tests for the production serving package (encoder cache, hybrid engine, DP, FastAPI)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED
from serving.app import create_app
from serving.encoder import CachedTextEncoder
from serving.engine import BM25Index, MomentSearchEngine
from serving.metrics import ServingMetrics

DIM = 8


def _deterministic_encoder(mapping: dict[str, list[float]]):
    calls: list[list[str]] = []

    def encode(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        rows = []
        for t in texts:
            if t in mapping:
                rows.append(np.asarray(mapping[t], dtype=np.float32))
            else:
                vec = np.ones(DIM, dtype=np.float32)
                vec[0] = float(len(t) + 1)
                rows.append(vec)
        return np.stack(rows, axis=0)

    enc = CachedTextEncoder(encode, backend="mock", embedding_dim=DIM, cache_size=4)
    return enc, calls


def _sample_engine(tmp_path: Path, *, with_text: bool = True):
    # 6 frames across 4 shots with orthogonal basis vectors for exact ranking verification
    vectors = np.zeros((6, DIM), dtype=np.float32)
    vectors[0, 0] = 1.0  # shot 0, t=1.0s (rabbit)
    vectors[1, 0] = 0.9  # shot 0, t=2.0s (same shot as frame 0)
    vectors[1, 1] = 0.4
    vectors[2, 1] = 1.0  # shot 1, t=5.0s (butterfly)
    vectors[3, 2] = 1.0  # shot 2, t=10.0s (squirrel)
    vectors[4, 3] = 1.0  # shot 3, t=15.0s (birds)
    vectors[5, 4] = 1.0  # shot 4, t=22.0s (cave)

    rows = {
        "shot_id": [0, 0, 1, 2, 3, 4],
        "time_s": [1.0, 2.0, 5.0, 10.0, 15.0, 22.0],
        "path": [f"f{i}.jpg" for i in range(6)],
    }
    if with_text:
        rows["caption"] = [
            "giant rabbit standing in green meadow",
            "rabbit walking on grass",
            "yellow butterfly flying near flowers",
            "brown squirrel holding acorn nut",
            "small blue birds chirping on branch",
            "dark mountain cave entrance",
        ]
    table = pd.DataFrame(rows)

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(exist_ok=True)
    for name in rows["path"]:
        (frames_dir / name).write_bytes(b"fake-jpg")

    mapping = {
        "rabbit": [1, 0, 0, 0, 0, 0, 0, 0],
        "bunny": [0.95, 0.05, 0, 0, 0, 0, 0, 0],
        "butterfly": [0, 1, 0, 0, 0, 0, 0, 0],
        "squirrel": [0, 0, 1, 0, 0, 0, 0, 0],
        "birds": [0, 0, 0, 1, 0, 0, 0, 0],
        "cave": [0, 0, 0, 0, 1, 0, 0, 0],
    }
    encoder, calls = _deterministic_encoder(mapping)
    engine = MomentSearchEngine(
        vectors=vectors,
        table=table,
        encoder=encoder,
        index_meta={"model": CLIP_MODEL_NAME, "pretrained": CLIP_PRETRAINED, "dimension": DIM},
        frames_dir=frames_dir,
    )
    return engine, calls


def test_lru_cache_partial_batch_hits_and_eviction() -> None:
    enc, calls = _deterministic_encoder(
        {
            "a": [1, 0, 0, 0, 0, 0, 0, 0],
            "b": [0, 1, 0, 0, 0, 0, 0, 0],
            "c": [0, 0, 1, 0, 0, 0, 0, 0],
            "d": [0, 0, 0, 1, 0, 0, 0, 0],
            "e": [0, 0, 0, 0, 1, 0, 0, 0],
        }
    )
    vecs1, h1, m1 = enc.encode_batch(["a", "b"])
    assert (h1, m1) == (0, 2)
    assert np.allclose(np.linalg.norm(vecs1, axis=-1), 1.0)

    # Partial batch: "a" hits cache, only "c" reaches the underlying encoder
    vecs2, h2, m2 = enc.encode_batch(["a", "c", "a"])
    assert (h2, m2) == (2, 1)
    assert calls[-1] == ["c"]
    assert np.allclose(vecs2[0], vecs1[0])
    assert np.allclose(vecs2[0], vecs2[2])

    # Trigger LRU eviction (max_size=4): insert d, e -> "b" is least recently used and evicted
    enc.encode_batch(["d", "e"])
    stats = enc.cache_stats()
    assert stats["size"] == 4
    assert stats["hit_rate"] > 0


def test_encoder_rejects_zero_or_nan_vectors() -> None:
    enc = CachedTextEncoder(
        lambda texts: np.zeros((len(texts), DIM), dtype=np.float32),
        backend="broken",
        embedding_dim=DIM,
    )
    with pytest.raises(ValueError, match="zero-norm"):
        enc.encode_batch(["anything"])


def test_bm25_index_ranks_exact_lexical_match_first() -> None:
    idx = BM25Index(
        [
            "giant rabbit in a meadow",
            "blue butterfly near yellow flowers",
            "brown squirrel holding acorn",
        ]
    )
    hits = idx.search("yellow flowers butterfly")
    assert hits[0][0] == 1
    assert hits[0][1] > 0


def test_index_loader_rejects_vector_space_mismatch(tmp_path: Path) -> None:
    np.save(tmp_path / "embeddings.npy", np.ones((2, DIM), dtype=np.float32))
    pd.DataFrame({"shot_id": [0, 1], "time_s": [1.0, 2.0], "path": ["a.jpg", "b.jpg"]}).to_parquet(
        tmp_path / "frames.parquet"
    )
    (tmp_path / "index.meta.json").write_text(
        json.dumps(
            {
                "model": "wrong-clip-model",
                "pretrained": CLIP_PRETRAINED,
                "dimension": DIM,
                "rows": 2,
            }
        ),
        encoding="utf-8",
    )
    enc, _ = _deterministic_encoder({})
    with pytest.raises(ValueError, match="Vector-space mismatch"):
        MomentSearchEngine.from_index_dir(tmp_path, enc)


def test_hybrid_search_collapses_shots_and_fuses_bm25(tmp_path: Path) -> None:
    engine, _ = _sample_engine(tmp_path, with_text=True)

    # Multi-anchor search for rabbit collapses frames 0 & 1 (both shot 0) into a single hit
    out = engine.search(["rabbit", "bunny"], top_k=5)
    shot_ids = [m.shot_id for m in out.moments]
    assert shot_ids[0] == 0
    assert len(shot_ids) == len(set(shot_ids))
    assert "vector_1" in out.moments[0].ranks and "vector_2" in out.moments[0].ranks

    # Hybrid BM25 fusion boosts exact lexical match ("acorn squirrel" -> shot 2)
    hybrid = engine.search(["butterfly"], bm25_query="squirrel acorn", bm25_weight=2.0, top_k=3)
    top_shots = {m.shot_id: m for m in hybrid.moments}
    assert 2 in top_shots
    assert top_shots[2].ranks["bm25"] == 1


def test_batch_search_encodes_all_queries_in_one_pass(tmp_path: Path) -> None:
    engine, calls = _sample_engine(tmp_path)
    results, timings, hits, misses = engine.search_batch(
        [["rabbit"], ["butterfly"], ["squirrel", "birds"]],
        top_k=2,
    )
    assert len(calls) == 1
    assert set(calls[0]) == {"rabbit", "butterfly", "squirrel", "birds"}
    assert (hits, misses) == (0, 4)
    assert results[0][0].shot_id == 0
    assert results[1][0].shot_id == 1
    assert timings.total_ms >= 0


def test_temporal_sequence_dp_enforces_strict_order(tmp_path: Path) -> None:
    engine, _ = _sample_engine(tmp_path)

    # Forward sequence: rabbit (1s) -> butterfly (5s) -> birds (15s)
    out = engine.search_sequence(["rabbit", "butterfly", "birds"], top_k=2, min_gap_s=2.0)
    assert len(out.sequences) >= 1
    best = out.sequences[0]
    assert [st.shot_id for st in best.steps] == [0, 1, 3]
    assert best.steps[0].time_s < best.steps[1].time_s < best.steps[2].time_s
    assert best.span_s == pytest.approx(14.0)

    # Reversed order cannot use (15s -> 1s); every returned chain must obey min_gap_s
    rev = engine.search_sequence(["birds", "rabbit"], top_k=2, min_gap_s=2.0)
    for seq in rev.sequences:
        assert seq.steps[1].time_s >= seq.steps[0].time_s + 2.0


def test_fastapi_endpoints_and_prometheus_metrics(tmp_path: Path) -> None:
    engine, _ = _sample_engine(tmp_path)
    client = TestClient(create_app(engine=engine))

    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True

    info = client.get("/v1/index/info").json()
    assert info["frames"] == 6 and info["shots"] == 5 and info["has_bm25"] is True

    # Single search
    resp = client.post("/v1/search", json={"queries": ["butterfly"], "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["moments"][0]["shot_id"] == 1
    assert body["moments"][0]["thumbnail_url"] == "/frames/f2.jpg"
    assert body["timings_ms"]["total_ms"] >= 0

    # Repeated search hits LRU cache
    resp2 = client.post("/v1/search", json={"queries": ["butterfly"], "top_k": 3})
    assert resp2.json()["cache_hits"] == 1 and resp2.json()["cache_misses"] == 0

    # Batch search
    batch = client.post(
        "/v1/search/batch",
        json={"items": [{"queries": ["rabbit"]}, {"queries": ["cave"]}], "top_k": 2},
    )
    assert batch.status_code == 200
    assert batch.json()["batch_size"] == 2
    assert batch.json()["results"][0][0]["shot_id"] == 0
    assert batch.json()["results"][1][0]["shot_id"] == 4

    # Sequence search
    seq = client.post(
        "/v1/search/sequence",
        json={"events": ["rabbit", "squirrel", "cave"], "top_k": 2, "min_gap_s": 2.0},
    )
    assert seq.status_code == 200
    assert [st["shot_id"] for st in seq.json()["sequences"][0]["steps"]] == [0, 2, 4]

    # Prometheus metrics exposition + JSON metrics
    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "vmr_requests_total" in prom.text
    assert "vmr_cache_hit_rate" in prom.text
    assert client.get("/metrics/json").json()["queries_total"] == 5

    # UI root & thumbnail static mount
    assert client.get("/").status_code == 200
    assert client.get("/frames/f2.jpg").status_code == 200


def test_uninitialized_app_returns_503_on_ready_and_search(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SERVING_INDEX_DIR", str(tmp_path / "does-not-exist"))
    monkeypatch.setenv("SERVING_BACKEND", "onnx")
    monkeypatch.setenv("SERVING_MODEL_PATH", str(tmp_path / "missing.onnx"))
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/v1/search", json={"queries": ["rabbit"]}).status_code == 503


def test_metrics_percentiles_and_prometheus_format() -> None:
    m = ServingMetrics()
    for lat in (5.0, 10.0, 20.0, 100.0):
        m.record(endpoint="/v1/search", status_code=200, total_ms=lat, encode_ms=lat * 0.8)
    snap = m.snapshot()
    assert snap["requests_total"] == 4
    assert snap["latency_ms"]["p95_ms"] > snap["latency_ms"]["p50_ms"]
    text = m.to_prometheus()
    assert 'vmr_requests_total{endpoint="/v1/search",status="200"} 4' in text
    assert CLIP_EMBEDDING_DIM == 512
