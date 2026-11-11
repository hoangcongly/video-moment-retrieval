"""Stage 3a checks: held-out rows, reply parsing, blob alignment and rank fusion."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openvid.molab import stage3_vlm_queries as stage  # noqa: E402


def unit(tensor):
    return torch.nn.functional.normalize(tensor, dim=-1)


def test_query_rows_avoid_every_earlier_round():
    splits = np.asarray(["test"] * 1000)
    left = np.flatnonzero(splits == "test")
    earlier = set()
    for seed, size in zip((11, 12, 14), (200, 200, 100)):
        picked = np.random.default_rng(seed).choice(left, size, replace=False)
        earlier |= set(picked.tolist())
        left = np.setdiff1d(left, picked)
    rows = stage.stage3_query_rows(splits, count=300, used=(200, 200, 100)).tolist()
    assert len(set(rows)) == 300 and not set(rows) & earlier


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"en": "red car", "vi": "chiếc xe màu đỏ"}', {"en": "red car", "vi": "chiếc xe màu đỏ"}),
        ('```json\n{"en": "dog", "vi": "chú chó đang chạy"}\n```', {"en": "dog", "vi": "chú chó đang chạy"}),
        ('{"en": "dog"}', None),
        ('{"en": "dog", "vi": "a dog running"}', None),
        ("not json", None),
        ('{"en": "", "vi": "chiếc xe đỏ"}', None),
    ],
)
def test_replies_are_parsed_strictly(reply, expected):
    assert stage.parse_queries(reply) == expected


def test_rrf_rewards_agreement():
    gallery = torch.eye(4)
    first = gallery[[0]]
    second = unit(gallery[0] + 0.1 * gallery[1]).unsqueeze(0)
    ranks = stage.fused_ranks([(first, gallery), (second, gallery)], torch.tensor([0]), k=7, depth=4)
    assert ranks.tolist() == [1]


def test_rrf_ranks_an_unretrieved_target_last():
    gallery = torch.eye(5)
    ranks = stage.fused_ranks([(gallery[[0]], gallery)], torch.tensor([4]), depth=1)
    assert ranks.tolist() == [5]


def test_rrf_uses_each_system_gallery():
    video = torch.tensor([[0.1], [0.9], [0.5]])
    text = torch.tensor([[0.5], [0.1], [0.9]])
    query = torch.tensor([[1.0]])
    assert stage.fused_ranks([(query, video), (query, text)], torch.tensor([1]), k=7, depth=3).tolist() == [2]
    assert stage.fused_ranks([(query, video), (query, video)], torch.tensor([1]), k=7, depth=3).tolist() == [1]


def _encoded_clip(shade: int, frames: int = 8) -> bytes:
    av = pytest.importorskip("av")
    import io

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=8)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), shade, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return buffer.getvalue()


def test_blobs_are_matched_to_row_ids_in_any_request_order(tmp_path):
    pa = pytest.importorskip("pyarrow")
    lance = pytest.importorskip("lance")
    shades = [30, 120, 220]
    schema = pa.schema([("name", pa.string()), pa.field("video_blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"})])
    table = pa.Table.from_arrays(
        [pa.array(["a", "b", "c"]), pa.array([_encoded_clip(shade) for shade in shades], pa.large_binary())], schema=schema
    )
    dataset = lance.write_dataset(table, str(tmp_path / "clips"), max_rows_per_file=2)
    row_ids = dataset.to_table(columns=["name"], with_row_id=True)["_rowid"].to_pylist()
    failures = []
    clips = stage.read_clip_frames(dataset, [row_ids[2], row_ids[0]], [8, 8], failures)
    assert failures == []
    means = [float(np.asarray(clip[0]).mean()) for clip in clips]
    assert means[0] == pytest.approx(220, abs=25) and means[1] == pytest.approx(30, abs=25)
    assert all(len(clip) == 4 for clip in clips)


class _Api:
    def __init__(self, root):
        self.root = root

    def list_repo_files(self, *args, **kwargs):
        return [path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()]

    def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
        target = self.root / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(open(path_or_fileobj, "rb").read())


def test_invalid_replies_are_counted_and_finished_parts_are_skipped(tmp_path):
    pytest.importorskip("pyarrow")
    root = tmp_path / "hub"
    root.mkdir()
    api = _Api(root)
    download = lambda name: str(root / name)
    good = '{"en": "dog", "vi": "chú chó đang chạy"}'

    def read(current):
        return [None if row == 2 else ["frame"] for row in current]

    replies = iter([[good], ["bad"]])
    results, invalid = stage.cached_queries(api, np.asarray([1, 2, 3]), read, lambda clips: next(replies), tmp_path, download, part_size=2, batch=2)
    assert sorted(results) == [1] and invalid == 2

    def must_not_run(*args):
        raise AssertionError("already cached")

    again, count = stage.cached_queries(api, np.asarray([1, 2, 3]), must_not_run, must_not_run, tmp_path, download, part_size=2, batch=2)
    assert sorted(again) == [1] and count == 2


def test_rate_limited_calls_wait_and_retry():
    calls, waits = [], []

    def action():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("LanceError(IO): Generic RateLimited error: status: 429")
        return "ok"

    assert stage.with_rate_limit_retry(action, wait=lambda: waits.append(1)) == "ok"
    assert len(calls) == 3 and len(waits) == 2


def test_other_errors_are_not_retried():
    calls = []

    def action():
        calls.append(1)
        raise ValueError("no decodable frame")

    with pytest.raises(ValueError):
        stage.with_rate_limit_retry(action, wait=lambda: None)
    assert len(calls) == 1


def test_a_persistent_rate_limit_is_raised_in_the_end():
    def action():
        raise OSError("RateLimited")

    with pytest.raises(OSError):
        stage.with_rate_limit_retry(action, attempts=3, wait=lambda: None)


def test_threads_that_hit_the_limit_together_share_one_wait():
    state = dict(stage.RATE_LIMIT)
    stage.RATE_LIMIT.update({"until": 0.0, "seconds": 0.0, "count": 0})
    slept = []
    try:
        stage.wait_for_rate_limit(now=lambda: 100.0, sleep=slept.append)
        stage.wait_for_rate_limit(now=lambda: 120.0, sleep=slept.append)
        assert slept == [stage.RATE_LIMIT_WAIT, stage.RATE_LIMIT_WAIT - 20.0]
        assert stage.RATE_LIMIT["count"] == 1 and stage.RATE_LIMIT["seconds"] == stage.RATE_LIMIT_WAIT
    finally:
        stage.RATE_LIMIT.update(state)


def test_a_clip_that_is_rate_limited_while_decoding_is_read_again(monkeypatch):
    class Dataset:
        def __init__(self):
            self.single = 0

        def take_blobs(self, column, ids):
            if len(ids) == 1:
                self.single += 1
            return [Remote(f"blob-{row}".encode()) for row in ids]

    class Remote:
        def __init__(self, data):
            self.data = data

        def readall(self):
            return self.data

    attempts = []

    def fake_sample(source, frames):
        attempts.append(source)
        if len(attempts) == 1:
            raise OSError("RateLimited")
        return [source.read().decode()]

    monkeypatch.setattr(stage, "sample_frames", fake_sample)
    monkeypatch.setattr(stage, "wait_for_rate_limit", lambda: None)
    dataset, failures = Dataset(), []
    clips = stage.read_clip_frames(dataset, [7], [8], failures)
    assert clips == [["blob-7"]] and failures == []
    assert dataset.single == 2  # the first batch read, then one re-read after the limit
