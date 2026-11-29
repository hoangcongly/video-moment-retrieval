"""Stage 3b checks: held-out rows, rank bookkeeping, choices made on development rows, and costs."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openvid.molab import stage3b_agent as stage  # noqa: E402


def test_test_rows_avoid_every_earlier_round():
    splits = np.asarray(["test"] * 2000)
    left = np.flatnonzero(splits == "test")
    earlier = set()
    for seed, size in zip((11, 12, 14, 15), (300, 300, 100, 200)):
        picked = np.random.default_rng(seed).choice(left, size, replace=False)
        earlier |= set(picked.tolist())
        left = np.setdiff1d(left, picked)
    rows = stage.stage3b_test_rows(splits, count=500, used=(300, 300, 100, 200)).tolist()
    assert len(set(rows)) == 500 and not set(rows) & earlier


def test_foreign_script_is_dropped_but_vietnamese_is_kept():
    results = {1: {"vi": "Bé gái ngồi trên quả dừa và微笑着."}, 2: {"vi": "Con hươu chạy qua cánh đồng"}, 3: {"vi": "собака бежит"}}
    kept, dropped = stage.without_foreign_script(results)
    assert sorted(kept) == [2] and dropped == 2


@pytest.mark.parametrize(
    "reply, problem",
    [("nothing here", "no_json"), ('{"en": "dog", "vi": "ch', "no_json"), ('{"en": "dog", vi: 3}', "broken_json"), ('{"en": "dog"}', "missing_field"), ('{"en": "dog", "vi": "dog"}', "not_vietnamese")],
)
def test_reply_problems_are_named(reply, problem):
    assert stage.reply_problem(reply) == problem


@pytest.mark.parametrize(
    "reply, expected",
    [("A dog on a beach", "A dog on a beach"), ('English: "a red car"\n\nextra note', "a red car"), ("  \n", None), ('""', None)],
)
def test_translation_replies_are_cleaned(reply, expected):
    assert stage.parse_translation(reply) == expected


def test_fused_candidates_match_the_fused_rank():
    gallery = torch.eye(5)
    query = torch.nn.functional.normalize(gallery[0] + 0.5 * gallery[2], dim=0).unsqueeze(0)
    candidates, ranks = stage.fused_candidates([(query, gallery)], torch.tensor([2]), keep=2, depth=5)
    assert candidates.tolist() == [[0, 2]] and ranks.tolist() == [2]


def test_keep_never_exceeds_the_gallery():
    gallery = torch.eye(3)
    candidates, _ = stage.fused_candidates([(gallery[[0]], gallery)], torch.tensor([0]), keep=10, depth=3)
    assert candidates.shape == (1, 3)


def test_resorted_ranks_move_found_targets_and_keep_the_rest():
    candidates = torch.tensor([[5, 6, 7], [5, 6, 7], [5, 6, 7]])
    scores = torch.tensor([[0.1, 0.9, 0.5], [0.1, 0.9, 0.5], [0.1, 0.9, 0.5]])
    targets = torch.tensor([6, 7, 8])
    prior = torch.tensor([2, 3, 40])
    assert stage.resorted_ranks(candidates, scores, targets, prior).tolist() == [1, 2, 40]


def test_resorted_ranks_count_ties_against_the_target():
    candidates = torch.tensor([[5, 6]])
    scores = torch.tensor([[1.0, 1.0]])
    assert stage.resorted_ranks(candidates, scores, torch.tensor([5]), torch.tensor([1])).tolist() == [2]


def test_a_target_tied_out_of_the_candidates_cannot_rank_inside_them():
    candidates = torch.tensor([[5, 6]])
    scores = torch.tensor([[0.2, 0.1]])
    assert stage.resorted_ranks(candidates, scores, torch.tensor([9]), torch.tensor([2])).tolist() == [3]


def test_mix_scores_rewards_agreement_with_retrieval_order():
    scores = torch.tensor([[0.0, 2.0, 1.0]])
    assert stage.mix_scores(scores, "rerank").equal(scores)
    mixed = stage.mix_scores(scores, "rrf", k=1)
    assert mixed.argmax(1).tolist() == [1]
    assert mixed[0, 0] == pytest.approx(1 / 2 + 1 / 4)


def test_text_stage_uses_the_chosen_depth_and_sorts_best_first():
    pipeline = {"candidates": torch.tensor([[1, 2, 3, 4]]), "prior": torch.tensor([4]), "scores": torch.tensor([[0.1, 0.3, 0.2, 9.0]])}
    ranks, candidates, scores = stage.text_stage(pipeline, torch.tensor([4]), depth=3, combine="rerank")
    assert ranks.tolist() == [4] and candidates.tolist() == [[2, 3, 1]] and scores[0, 0] == pytest.approx(0.3)


def test_choose_retrieval_breaks_ties_toward_simpler_settings():
    table = [
        {"depth": 100, "combine": "rrf", "score": 0.3},
        {"depth": 50, "combine": "rrf", "score": 0.3},
        {"depth": 50, "combine": "rerank", "score": 0.3},
        {"depth": 20, "combine": "rrf", "score": 0.1},
    ]
    assert stage.choose_retrieval(table) == {"depth": 50, "combine": "rerank", "score": 0.3}


def _stage(verify, ranks=(2,)):
    candidates = torch.tensor([[5, 6, 7]] * len(ranks))
    return {"targets": torch.full((len(ranks),), 6), "ranks": torch.tensor(ranks), "candidates": candidates, "scores": torch.tensor([[3.0, 2.0, 1.0]] * len(ranks)), "verify": torch.tensor(verify)}


def test_verification_moves_the_target_up_when_the_model_supports_it():
    assert stage.verified_ranks(_stage([[-5.0, 5.0, -5.0]]), 3, 0.0).tolist() == [1]


def test_large_alpha_keeps_the_prior_order():
    assert stage.verified_ranks(_stage([[-0.1, 0.1, 0.0]]), 3, 100.0).tolist() == [2]


def test_a_failed_clip_leaves_the_query_unchanged():
    nan = float("nan")
    assert stage.verified_ranks(_stage([[nan, 5.0, -5.0]]), 3, 0.0).tolist() == [2]


def test_verification_only_changes_the_verified_top():
    item = _stage([[5.0, -5.0, 0.0]])
    assert stage.verified_ranks(item, 1, 0.0).tolist() == [2]


def test_verification_with_single_top_and_nonzero_alpha_stays_finite():
    item = _stage([[5.0, -5.0, 0.0]])
    assert stage.verified_ranks(item, 1, 1.0).tolist() == [2]


def test_choose_gate_takes_the_smallest_share_within_tolerance():
    item = {
        "targets": torch.tensor([6, 6, 6, 6]),
        "ranks": torch.tensor([2, 2, 2, 2]),
        "candidates": torch.tensor([[5, 6]] * 4),
        "scores": torch.tensor([[1.1, 1.0], [1.2, 1.0], [3.0, 1.0], [4.0, 1.0]]),
        "verify": torch.tensor([[0.0, 5.0], [0.0, 5.0], [0.0, 5.0], [0.0, 5.0]]),
    }
    original = stage.GATE_FRACTIONS
    stage.GATE_FRACTIONS = (0.25, 0.5, 1.0)
    try:
        gate = stage.choose_gate([item], 2, 0.0)
    finally:
        stage.GATE_FRACTIONS = original
    assert gate["fraction"] == 1.0 and gate["limit"] == float("inf")
    item["verify"] = torch.tensor([[0.0, 5.0], [5.0, 0.0], [5.0, 0.0], [5.0, 0.0]])
    stage.GATE_FRACTIONS = (0.25, 0.5, 1.0)
    try:
        gate = stage.choose_gate([item], 2, 0.0)
    finally:
        stage.GATE_FRACTIONS = original
    assert gate["fraction"] == 0.25


def test_paired_change_is_zero_for_identical_ranks():
    ranks = torch.tensor([1, 2, 3, 1])
    change = stage.paired_change(ranks, ranks)
    assert change["change"] == 0 and change["change_ci95"] == [0, 0]


def test_paired_change_sees_a_real_gain():
    change = stage.paired_change(torch.tensor([2, 2, 2, 1]), torch.tensor([1, 1, 2, 1]))
    assert change["before"] == 0.25 and change["after"] == 0.75 and change["change"] == 0.5


class _Agent:
    def __init__(self):
        self.calls = []

    def verify(self, items):
        self.calls += [query for query, _ in items]
        return np.arange(len(items), dtype=np.float32)


def test_verify_top_skips_unselected_queries_and_failed_reads():
    agent = _Agent()
    candidates = torch.tensor([[1, 2], [3, 4], [5, 6]])
    mask = torch.tensor([True, True, False])
    cost = stage.new_cost()
    frames = {1: ["a"], 2: ["b"], 3: None, 4: ["d"]}
    scores = stage.verify_top(agent, lambda rows: {row: frames[row] for row in rows}, ["q0", "q1", "q2"], candidates, mask, cost)
    assert agent.calls == ["q0", "q0"]
    assert scores[0].tolist() == [0.0, 1.0]
    assert scores[1:].isnan().all()
    assert cost["failed_queries"] == 1 and cost["clips_verified"] == 2 and cost["queries_verified"] == 1


def test_cost_report_counts_every_query_in_the_denominator():
    cost = {"read_seconds": 10.0, "vlm_seconds": 5.0, "clips_read": 10, "clips_verified": 20, "queries_verified": 4, "failed_queries": 1}
    report = stage.cost_report(cost, 10)
    assert report["share_of_queries_verified"] == 0.4
    assert report["clips_verified_per_query"] == 2.0
    assert report["estimated_seconds_per_query"] == pytest.approx(2.0 * (1.0 + 0.25))


def test_rerank_scores_keep_candidate_shape():
    candidates = torch.tensor([[0, 1], [2, 0]])
    captions = ["a", "b", "c"]
    scores = stage.rerank_scores(lambda pairs: np.asarray([float(ord(caption)) for _, caption in pairs], dtype=np.float32), ["q", "r"], candidates, captions)
    assert scores.tolist() == [[97.0, 98.0], [99.0, 97.0]]
