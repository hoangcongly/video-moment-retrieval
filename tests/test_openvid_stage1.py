"""Stage 1 copies a dataset it cannot re-check cheaply, so resume and totals are tested here."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
lance = pytest.importorskip("lance")
pq = pytest.importorskip("pyarrow.parquet")

from openvid.molab import stage1_extract as stage  # noqa: E402


class FolderStore:
    def __init__(self, root: Path) -> None:
        self.root, self.writes = root, []

    def names(self) -> list[str]:
        return [path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()]

    def put(self, local: Path, name: str) -> None:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, target)
        self.writes.append(name)

    def get_text(self, name: str) -> str:
        return (self.root / name).read_text(encoding="utf-8")


def make_dataset(path: Path, rows: int = 60, per_file: int = 2):
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(np.ones(rows * 4, dtype=np.float32)), 4)
    schema = pa.schema(
        [
            ("video_path", pa.string()), ("caption", pa.string()), ("embedding", vectors.type),
            ("seconds", pa.float64()), ("fps", pa.float64()), ("frame", pa.int64()),
            ("aesthetic_score", pa.float64()), ("motion_score", pa.float64()),
            ("temporal_consistency_score", pa.float64()), ("camera_motion", pa.string()),
            pa.field("video_blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array([f"v{i}.mp4" for i in range(rows)]), pa.array(["text"] * rows), vectors,
            pa.array([1.0] * rows), pa.array([24.0] * rows), pa.array([24] * rows),
            pa.array([1.0] * rows), pa.array([0.5] * rows), pa.array([0.5] * rows),
            pa.array(["pan"] * rows), pa.array([b"x" * 200] * rows, pa.large_binary()),
        ],
        schema=schema,
    )
    return lance.write_dataset(table, str(path), max_rows_per_file=per_file)


def test_all_rows_are_copied_without_the_video_column(tmp_path):
    dataset = make_dataset(tmp_path / "source")
    store = FolderStore(tmp_path / "store")
    assert stage.extract(dataset, store, dataset.version, workers=2) == 60
    shards = sorted((tmp_path / "store" / "features").glob("*.parquet"))
    table = pa.concat_tables([pq.read_table(path) for path in shards])
    assert table.num_rows == 60
    assert "video_blob" not in table.column_names
    assert len(set(table["_rowid"].to_pylist())) == 60


def test_a_rerun_skips_finished_shards(tmp_path):
    dataset = make_dataset(tmp_path / "source")
    store = FolderStore(tmp_path / "store")
    stage.extract(dataset, store, dataset.version, workers=1)
    store.writes.clear()
    assert stage.extract(dataset, store, dataset.version, workers=1) == 60
    assert store.writes == []


def test_a_partial_copy_is_an_error(tmp_path):
    dataset = make_dataset(tmp_path / "source")
    store = FolderStore(tmp_path / "store")
    stage.extract(dataset, store, dataset.version, workers=1)
    first = sorted((tmp_path / "store" / "features").glob("*.parquet"))[0]
    first.rename(first.with_name("shard-00000-rows-1.parquet"))
    with pytest.raises(RuntimeError, match="copied"):
        stage.extract(dataset, store, dataset.version, workers=1)


def test_resuming_against_another_source_version_is_refused(tmp_path):
    dataset = make_dataset(tmp_path / "source")
    store = FolderStore(tmp_path / "store")
    stage.extract(dataset, store, dataset.version, workers=1)
    with pytest.raises(RuntimeError, match="version"):
        stage.extract(dataset, store, dataset.version + 1, workers=1)


def test_blobs_line_up_with_rows_by_index(tmp_path):
    dataset = make_dataset(tmp_path / "source")
    blobs = dataset.take_blobs("video_blob", indices=[3, 40])
    assert [len(blob.read()) if hasattr(blob, "read") else 0 for blob in blobs] == [200, 200]


def test_retry_recovers_from_rate_limit():
    calls, naps, stats = [], [], stage.RetryStats()

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("RateLimited 429")
        return "ok"

    assert stage.with_retry(flaky, "x", stats, sleep=naps.append) == "ok"
    assert naps == [15, 30] and stats.rate_limited == 2


def test_auth_errors_are_not_retried():
    naps = []

    def denied():
        raise OSError("401 unauthorized")

    with pytest.raises(OSError):
        stage.with_retry(denied, "x", stage.RetryStats(), sleep=naps.append)
    assert naps == []


def test_similarity_separates_same_and_unrelated_spaces():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 16))
    rotated = base @ np.linalg.qr(rng.normal(size=(16, 16)))[0]
    assert stage.representational_similarity(base, rotated) == pytest.approx(1.0)
    assert abs(stage.representational_similarity(base, rng.normal(size=(60, 16)))) < 0.2


def test_middle_frame_decodes_a_real_clip():
    av = pytest.importorskip("av")
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for value in range(10):
            image = np.full((32, 32, 3), value * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    buffer.seek(0)
    assert stage.middle_frame(buffer, 10).size == (32, 32)


def test_shard_names_carry_row_counts():
    assert stage.finished_shards(["features/shard-00012-rows-345.parquet", "run.json"]) == {12: 345}
    assert json.loads(json.dumps(stage.COLUMNS))[0] == "video_path"
