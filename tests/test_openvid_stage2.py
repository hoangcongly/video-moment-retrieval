"""The numbers from stage 2 are only as honest as its split, loss and ranking code."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openvid.molab import stage2_train as stage  # noqa: E402


def unit(tensor):
    return torch.nn.functional.normalize(tensor, dim=-1)


def test_clips_of_one_source_video_stay_in_one_split():
    paths = [f"s3://x/pixabay_rock_videos_{i // 3}_{i:03d}.mp4" for i in range(600)]
    group_ids, splits = stage.split_rows(paths)
    for group in set(group_ids.tolist()):
        assert len(set(splits[group_ids == group].tolist())) == 1
    assert group_ids.max() + 1 == 200


def test_split_is_stable_and_roughly_80_10_10():
    names = [f"video{i}" for i in range(20000)]
    first = [stage.split_of(name) for name in names]
    assert first == [stage.split_of(name) for name in names]
    assert first.count("train") / len(first) == pytest.approx(0.8, abs=0.02)


def test_query_views_come_from_the_caption():
    caption = "A dog runs. It jumps high! Then it sleeps. The end."
    assert stage.first_sentence(caption) == "A dog runs."
    span = stage.random_span(caption, np.random.default_rng(0))
    assert span in caption and len(stage.sentences(span)) == 2
    assert stage.random_span("One only.", np.random.default_rng(0)) == "One only."


def test_ties_count_against_the_target():
    gallery = unit(torch.ones(5, 3))
    assert stage.ranks_of(gallery[:1], gallery, torch.tensor([2])).tolist() == [5]


def test_ranks_use_the_requested_target():
    gallery = torch.eye(4)
    assert stage.ranks_of(gallery, gallery, torch.arange(4)).tolist() == [1, 1, 1, 1]


def test_summary_reports_recall_and_interval():
    result = stage.summarize(torch.tensor([1, 3, 20, 200]))
    assert result["recall_at_1"] == 0.25 and result["recall_at_10"] == 0.5 and result["median_rank"] == 11
    low, high = result["recall_at_10_ci95"]
    assert low <= 0.5 <= high


def test_same_source_clips_are_not_negatives():
    text = unit(torch.tensor([[1.0, 0.0], [0.9, 0.1]]))
    video = unit(torch.tensor([[1.0, 0.0], [0.9, 0.1]]))
    separate = stage.contrastive_loss(text, video, 50.0, torch.tensor([0, 1]))
    masked = stage.contrastive_loss(text, video, 50.0, torch.tensor([0, 0]))
    assert masked < separate and masked == pytest.approx(0.0, abs=1e-6)


def test_ridge_recovers_a_linear_map():
    x = torch.randn(4000, 8)
    truth = torch.randn(8, 8)
    assert torch.allclose(stage.fit_ridge(x, x @ truth, 1e-6), truth, atol=1e-3)


def test_head_outputs_unit_vectors():
    head = stage.build_head(16, 32).eval()
    with torch.no_grad():
        norms = torch.linalg.norm(head(torch.randn(4, 16)), dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def _recall_at_10(queries, gallery):
    return stage.summarize(stage.ranks_of(queries, gallery, torch.arange(len(gallery))), resamples=1)["recall_at_10"]


def _train(text, video, epochs, batch, hidden):
    total = len(text)
    views = {name: text for name in stage.VIEWS}
    train, val = torch.arange(total - 1000), torch.arange(total - 1000, total)
    head, scale, _ = stage.train_head(
        views, video, torch.arange(total), train, val, epochs=epochs, batch=batch, hidden=hidden, patience=epochs,
        log=lambda *args, **kwargs: None,
    )
    with torch.no_grad():
        return head(text[val]), scale


def test_training_recovers_a_mapping_on_held_out_rows():
    torch.manual_seed(1)
    text = unit(torch.randn(6000, 64))
    video = unit(text @ torch.randn(64, 64) + 0.5 * torch.sin(text @ torch.randn(64, 64) * 3))
    queries, scale = _train(text, video, epochs=30, batch=1024, hidden=256)
    assert _recall_at_10(queries, video[-1000:]) > 0.95 and scale > 0


def test_head_learns_what_a_linear_map_cannot():
    torch.manual_seed(1)
    text = unit(torch.randn(8000, 8))
    video = unit((text @ torch.randn(8, 8)) ** 2)
    queries, _ = _train(text, video, epochs=60, batch=1024, hidden=256)
    ridge = stage.fit_ridge(text[:-1000], video[:-1000], 1e-3)
    linear = _recall_at_10(stage.apply_linear(text[-1000:], ridge), video[-1000:])
    assert _recall_at_10(queries, video[-1000:]) > linear + 0.3


def test_caption_identity_detects_copied_vectors():
    vectors = unit(torch.randn(3000, 32)).numpy()
    assert stage.caption_identity_check({"full": vectors}, vectors)["mean_cosine"] == pytest.approx(1.0, abs=1e-4)
    other = unit(torch.randn(3000, 32)).numpy()
    assert abs(stage.caption_identity_check({"full": other}, vectors)["mean_cosine"]) < 0.1


def _vector_chunk(rows):
    pa = pytest.importorskip("pyarrow")
    return pa.array(rows, type=pa.list_(pa.float32(), 2))


def test_null_vectors_do_not_shift_later_rows():
    vectors, usable = stage.dense_vectors([_vector_chunk([[1.0, 2.0], None, [3.0, 4.0]])])
    assert usable.tolist() == [True, False, True]
    assert vectors[2].tolist() == [3.0, 4.0]


def test_captions_stay_aligned_after_dropping_rows():
    vectors, usable = stage.dense_vectors([_vector_chunk([[1.0, 0.0], None]), _vector_chunk([[0.0, 2.0]])])
    captions, paths, kept = stage.select_usable(["a", "b", "c"], ["pa", "pb", "pc"], vectors, usable)
    assert captions == ["a", "c"] and paths == ["pa", "pc"]
    assert kept.tolist() == [[1.0, 0.0], [0.0, 2.0]]


def test_zero_and_nan_vectors_are_unusable():
    _, usable = stage.dense_vectors([_vector_chunk([[0.0, 0.0], [float("nan"), 1.0], [1.0, 1.0]])])
    assert usable.tolist() == [False, False, True]


def test_missing_captions_are_dropped():
    captions, _, kept = stage.select_usable(["a", None], ["p", "q"], np.ones((2, 2)), np.ones(2, dtype=bool))
    assert captions == ["a"] and len(kept) == 1


def test_too_many_unusable_rows_stops_the_run():
    count = stage.MAX_DROPPED_ROWS + 1
    with pytest.raises(RuntimeError, match="unusable"):
        stage.select_usable(["a"] * count, ["p"] * count, np.ones((count, 2)), np.zeros(count, dtype=bool))


def _fake_package(folder, name, marker):
    package = folder / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f"marker = {marker!r}\n", encoding="utf-8")


def test_installed_copy_replaces_an_already_imported_one(tmp_path, monkeypatch):
    import importlib
    import sys

    system, installed = tmp_path / "system", tmp_path / "installed"
    _fake_package(system, "fakehub", "system")
    _fake_package(installed, "fakehub", "installed")
    _fake_package(installed, "fakeanchor", "anchor")
    monkeypatch.setattr(sys, "path", [str(system), str(installed), *sys.path])
    importlib.invalidate_caches()
    assert importlib.import_module("fakehub").marker == "system"
    try:
        assert stage.prefer_site_of("fakeanchor", ("fakehub",)) == str(installed)
        assert importlib.import_module("fakehub").marker == "installed"
    finally:
        sys.modules.pop("fakehub", None)
        sys.modules.pop("fakeanchor", None)


def test_missing_anchor_is_reported():
    with pytest.raises(RuntimeError, match="not installed"):
        stage.prefer_site_of("package_that_does_not_exist", ())


def test_zero_hidden_gives_a_purely_linear_head():
    head = stage.build_head(8, 0)
    assert head.correction is None
    assert sum(parameter.numel() for parameter in head.parameters()) == 8 * 8 + 8


def test_fresh_test_rows_avoid_the_rows_stage_two_used():
    splits = np.asarray(["test"] * 900 + ["train"] * 100)
    test = np.flatnonzero(splits == "test")
    used = set(np.random.default_rng(11).choice(test, 300, replace=False).tolist())
    fresh = stage.fresh_test_rows(splits, count=200, used_count=300).tolist()
    assert len(set(fresh)) == 200 and not set(fresh) & used and max(fresh) < 900


def test_validation_can_average_several_query_languages():
    torch.manual_seed(1)
    text = unit(torch.randn(1200, 16))
    video = unit(text @ torch.randn(16, 16))
    views = {"first": text, "vi": unit(torch.randn(1200, 16))}
    _, _, history = stage.train_head(views, video, torch.arange(1200), torch.arange(1000), torch.arange(1000, 1200), epochs=3, batch=256, hidden=0, val_views=("first", "vi"), log=lambda *a, **k: None)
    assert all(0 <= item["val_recall_at_10"] <= 1 for item in history)


class _Api:
    def __init__(self, root):
        self.root, self.uploads = root, []

    def list_repo_files(self, *args, **kwargs):
        return [path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()]

    def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
        target = self.root / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(open(path_or_fileobj, "rb").read())
        self.uploads.append(path_in_repo)


def test_translation_keeps_rows_aligned_and_resumes(tmp_path):
    pytest.importorskip("pyarrow")
    root = tmp_path / "hub"
    root.mkdir()
    api, rows = _Api(root), np.asarray([10, 20, 30, 40, 50])
    english = ["ccc", "a", "eeeee", "bb", "dddd"]
    download = lambda name: str(root / name)
    first = stage.cached_vietnamese(api, rows, english, lambda texts: [f"vi:{text}" for text in texts], tmp_path, download, part_size=2, batch=1)
    assert first == [f"vi:{text}" for text in english] and len(api.uploads) == 3
    api.uploads.clear()

    def must_not_run(texts):
        raise AssertionError("already translated")

    assert stage.cached_vietnamese(api, rows, english, must_not_run, tmp_path, download, part_size=2, batch=1) == first
    assert api.uploads == []


def test_translation_cache_from_another_row_order_is_refused(tmp_path):
    pytest.importorskip("pyarrow")
    root = tmp_path / "hub"
    root.mkdir()
    api = _Api(root)
    download = lambda name: str(root / name)
    stage.cached_vietnamese(api, np.asarray([1, 2]), ["a", "bb"], lambda texts: texts, tmp_path, download, part_size=2, batch=2)
    with pytest.raises(RuntimeError, match="row order"):
        stage.cached_vietnamese(api, np.asarray([7, 8]), ["a", "bb"], lambda texts: texts, tmp_path, download, part_size=2, batch=2)


def test_third_test_rows_avoid_both_earlier_query_sets():
    splits = np.asarray(["test"] * 1000)
    test = np.flatnonzero(splits == "test")
    first = np.random.default_rng(11).choice(test, 300, replace=False)
    remaining = np.setdiff1d(test, first)
    second = np.random.default_rng(12).choice(remaining, 300, replace=False)
    third = stage.third_test_rows(splits, count=200, used_count=300, second_count=300).tolist()
    assert len(set(third)) == 200 and not set(third) & (set(first.tolist()) | set(second.tolist()))


def _bilingual(seed=1):
    torch.manual_seed(seed)
    english = unit(torch.randn(1200, 16))
    return english, unit(english + 0.3 * torch.randn(1200, 16)), unit(english @ torch.randn(16, 16))


def test_view_weights_and_consistency_train_on_requested_views():
    english, vietnamese, video = _bilingual()
    views = {"first": english, "vi": vietnamese}
    head, _, history = stage.train_head(
        views, video, torch.arange(1200), torch.arange(1000), torch.arange(1000, 1200), epochs=150, batch=256, hidden=0,
        view_weights={"first": 0.2, "vi": 0.8}, consistency=1.0, val_views=("first", "vi"), patience=150, log=lambda *a, **k: None,
    )
    assert history[-1]["loss"] < history[0]["loss"] and max(item["val_recall_at_10"] for item in history) > 0.5


def test_consistency_pulls_the_two_languages_together():
    english, vietnamese, video = _bilingual()
    views = {"first": english, "vi": vietnamese}

    def agreement(weight):
        head, _, _ = stage.train_head(
            views, video, torch.arange(1200), torch.arange(1000), torch.arange(1000, 1200), epochs=25, batch=256, hidden=64,
            consistency=weight, patience=25, log=lambda *a, **k: None,
        )
        with torch.no_grad():
            return (head(english[1000:]) * head(vietnamese[1000:])).sum(1).mean().item()

    assert agreement(5.0) > agreement(0.0)


def test_validation_can_use_a_lookup_that_training_never_sees():
    english, vietnamese, video = _bilingual()
    lookup = {"held_out": vietnamese}
    _, _, history = stage.train_head(
        {"first": english}, video, torch.arange(1200), torch.arange(1000), torch.arange(1000, 1200), epochs=2, batch=256, hidden=0,
        val_views=("held_out",), val_lookup=lookup, log=lambda *a, **k: None,
    )
    assert len(history) == 2

