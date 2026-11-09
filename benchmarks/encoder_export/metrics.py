"""Retrieval and latency metrics, kept free of model code so they can be unit tested."""

from __future__ import annotations

from typing import Sequence

import numpy as np

SIMILARITY_BATCH = 2048


def retrieval_ranks(queries: np.ndarray, gallery: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return the 1-based gallery rank of each query's target.

    Ties are broken pessimistically: a target that merely equals other scores is
    ranked behind them, so a degenerate encoder cannot score well by accident.
    """
    if len(queries) != len(targets):
        raise ValueError("queries and targets must have the same length")
    ranks = np.empty(len(queries), dtype=np.int64)
    for start in range(0, len(queries), SIMILARITY_BATCH):
        stop = start + SIMILARITY_BATCH
        scores = queries[start:stop] @ gallery.T
        batch_targets = targets[start:stop]
        target_scores = scores[np.arange(len(batch_targets)), batch_targets]
        ranks[start:stop] = (scores >= target_scores[:, None]).sum(axis=1)
    return ranks


def retrieval_metrics(
    queries: np.ndarray, gallery: np.ndarray, targets: np.ndarray
) -> dict[str, float]:
    ranks = retrieval_ranks(queries, gallery, targets)
    return {
        "recall_at_1": float((ranks <= 1).mean()),
        "recall_at_5": float((ranks <= 5).mean()),
        "recall_at_10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def latency_summary(durations_ms: Sequence[float]) -> tuple[float, float]:
    if not durations_ms:
        raise ValueError("no latency samples")
    return float(np.percentile(durations_ms, 50)), float(np.percentile(durations_ms, 95))


def mean_cosine(left: np.ndarray, right: np.ndarray) -> float:
    """Mean pairwise cosine between two already L2-normalized embedding matrices."""
    if left.shape != right.shape:
        raise ValueError("embedding matrices must have the same shape")
    return float((left * right).sum(axis=1).mean())
