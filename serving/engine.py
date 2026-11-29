"""Hybrid multimodal local search engine: Dense CLIP + BM25 + Weighted RRF + Temporal DP."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED
from data.config.search_weights import RRF_K
from serving.encoder import CachedTextEncoder

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TEXT_COLUMNS = ("text", "caption", "ocr_text", "asr_text", "tags", "description")


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2]


class BM25Index:
    """In-memory Okapi BM25 lexical index (k1=1.5, b=0.75) over frame metadata/text."""

    def __init__(self, documents: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._doc_lens = np.zeros(self.n_docs, dtype=np.float32)

        for doc_id, text in enumerate(documents):
            tokens = _tokenize(text)
            self._doc_lens[doc_id] = float(len(tokens))
            counts = Counter(tokens)
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((doc_id, tf))

        self._avgdl = float(np.mean(self._doc_lens)) if self.n_docs else 1.0
        if self._avgdl <= 0:
            self._avgdl = 1.0

        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self._postings.items()
        }

    @property
    def is_empty(self) -> bool:
        return not self._postings

    def search(self, query: str, limit: int = 200) -> list[tuple[int, float]]:
        """Return ``[(doc_id, bm25_score), ...]`` sorted descending."""
        terms = list(dict.fromkeys(_tokenize(query)))
        if not terms or not self._postings:
            return []
        scores: dict[int, float] = {}
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self._postings[term]:
                dl = float(self._doc_lens[doc_id])
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (self.k1 + 1.0) / denom)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:limit]


@dataclass(frozen=True)
class StageTimings:
    encode_ms: float
    vector_ms: float
    bm25_ms: float
    fusion_ms: float
    total_ms: float


@dataclass(frozen=True)
class ScoredMoment:
    rank: int
    frame_id: int
    shot_id: int
    time_s: float
    score: float
    path: str
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchOutput:
    moments: list[ScoredMoment]
    timings: StageTimings
    cache_hits: int
    cache_misses: int
    backend: str


@dataclass(frozen=True)
class SequenceStep:
    event_index: int
    description: str
    frame_id: int
    shot_id: int
    time_s: float
    score: float
    path: str


@dataclass(frozen=True)
class SequenceMatch:
    rank: int
    total_score: float
    min_step_score: float
    span_s: float
    steps: list[SequenceStep]


@dataclass(frozen=True)
class SequenceOutput:
    sequences: list[SequenceMatch]
    timings: StageTimings
    cache_hits: int
    cache_misses: int
    backend: str


class MomentSearchEngine:
    """Thread-safe hybrid video moment retrieval engine over an indexed archive."""

    def __init__(
        self,
        *,
        vectors: np.ndarray,
        table: pd.DataFrame,
        encoder: CachedTextEncoder,
        index_meta: dict,
        frames_dir: Path | None = None,
        candidate_depth: int = 200,
    ) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != encoder.embedding_dim:
            raise ValueError(
                f"Vector matrix shape {arr.shape} does not match encoder dim {encoder.embedding_dim}"
            )
        if len(arr) != len(table):
            raise ValueError(f"Row mismatch: {len(arr)} vectors vs {len(table)} metadata rows")
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        if np.any(norms <= 1e-12) or not np.all(np.isfinite(arr)):
            raise ValueError("Index contains zero-norm or non-finite vectors")
        # Enforce L2-normalized invariant in memory for pure inner-product cosine search
        self.vectors = np.ascontiguousarray(arr / norms, dtype=np.float32)
        self.table = table.reset_index(drop=True)
        self.encoder = encoder
        self.index_meta = dict(index_meta)
        self.frames_dir = frames_dir
        self.candidate_depth = candidate_depth

        self._shots = self.table["shot_id"].to_numpy(dtype=np.int64)
        self._times = self.table["time_s"].to_numpy(dtype=np.float64)
        self._paths = self.table["path"].astype(str).tolist()
        self.bm25 = self._build_bm25(self.table)

    @staticmethod
    def _build_bm25(table: pd.DataFrame) -> BM25Index | None:
        present = [col for col in _TEXT_COLUMNS if col in table.columns]
        if not present:
            return None
        docs = [
            " ".join(str(val) for val in row if pd.notna(val) and str(val).strip())
            for row in table[present].itertuples(index=False, name=None)
        ]
        index = BM25Index(docs)
        return None if index.is_empty else index

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path,
        encoder: CachedTextEncoder,
        *,
        expected_model: str = CLIP_MODEL_NAME,
        expected_pretrained: str = CLIP_PRETRAINED,
    ) -> MomentSearchEngine:
        """Load index with strict vector-space metadata validation."""
        meta_path = index_dir / "index.meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Index metadata missing at {meta_path}. Run: python -m demo.index_video --download"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = {
            "model": expected_model,
            "pretrained": expected_pretrained,
            "dimension": encoder.embedding_dim,
        }
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(
                    f"Vector-space mismatch on {key!r}: index has {meta.get(key)!r}, "
                    f"engine expects {value!r}"
                )
        vectors = np.load(index_dir / "embeddings.npy")
        table = pd.read_parquet(index_dir / "frames.parquet")
        if len(vectors) != meta.get("rows") or len(table) != meta.get("rows"):
            raise ValueError("Index row count disagrees with index.meta.json")
        frames_dir = index_dir / "frames"
        return cls(
            vectors=vectors,
            table=table,
            encoder=encoder,
            index_meta=meta,
            frames_dir=frames_dir if frames_dir.is_dir() else None,
        )

    def info(self) -> dict:
        return {
            "model": self.index_meta.get("model", CLIP_MODEL_NAME),
            "pretrained": self.index_meta.get("pretrained", CLIP_PRETRAINED),
            "dimension": int(self.vectors.shape[1]),
            "frames": int(len(self.vectors)),
            "shots": int(len(np.unique(self._shots))) if len(self._shots) else 0,
            "duration_s": round(float(np.max(self._times)), 1) if len(self._times) else 0.0,
            "has_bm25": self.bm25 is not None,
            "encoder_backend": self.encoder.backend,
        }

    def health_check(self) -> dict:
        """Verify index integrity and execute a quick encoder sanity check."""
        sample_vec, _, _ = self.encoder.encode_batch(["health probe"])
        norm = float(np.linalg.norm(sample_vec[0]))
        ok = (
            len(self.vectors) > 0
            and sample_vec.shape == (1, self.encoder.embedding_dim)
            and abs(norm - 1.0) < 1e-3
        )
        return {
            "ready": ok,
            "encoder_backend": self.encoder.backend,
            "embedding_dim": self.encoder.embedding_dim,
            "probe_l2_norm": round(norm, 6),
            "indexed_frames": len(self.vectors),
            "indexed_shots": int(len(np.unique(self._shots))) if len(self._shots) else 0,
            "has_bm25": self.bm25 is not None,
        }

    def _fuse_and_collapse(
        self,
        anchor_scores: np.ndarray,
        *,
        bm25_query: str | None,
        bm25_weight: float,
        rrf_k: int,
        top_k: int,
    ) -> tuple[list[ScoredMoment], float, float]:
        t_bm25_start = time.perf_counter()
        bm25_hits: list[tuple[int, float]] = []
        if bm25_query and self.bm25 is not None and bm25_weight > 0:
            bm25_hits = self.bm25.search(bm25_query, limit=self.candidate_depth)
        bm25_ms = (time.perf_counter() - t_bm25_start) * 1000.0

        t_fuse_start = time.perf_counter()
        fused_scores: dict[int, float] = {}
        frame_ranks: dict[int, dict[str, int]] = {}
        depth = min(self.candidate_depth, anchor_scores.shape[1])

        for anchor_idx in range(anchor_scores.shape[0]):
            scores_row = anchor_scores[anchor_idx]
            branch_name = (
                "vector" if anchor_scores.shape[0] == 1 else f"vector_{anchor_idx + 1}"
            )
            order = np.argsort(-scores_row, kind="stable")[:depth]
            for pos, frame_idx in enumerate(order, start=1):
                fid = int(frame_idx)
                fused_scores[fid] = fused_scores.get(fid, 0.0) + 1.0 / (rrf_k + pos)
                frame_ranks.setdefault(fid, {})[branch_name] = pos

        for pos, (fid, _) in enumerate(bm25_hits, start=1):
            fused_scores[fid] = fused_scores.get(fid, 0.0) + bm25_weight / (rrf_k + pos)
            frame_ranks.setdefault(fid, {})["bm25"] = pos

        # Collapse frames -> shots (keep best frame per shot so one long scene never floods top-K)
        best_in_shot: dict[int, tuple[float, int]] = {}
        for fid, score in fused_scores.items():
            shot = int(self._shots[fid])
            if shot not in best_in_shot or score > best_in_shot[shot][0]:
                best_in_shot[shot] = (score, fid)

        ordered = sorted(best_in_shot.values(), key=lambda item: (-item[0], item[1]))[:top_k]
        moments = [
            ScoredMoment(
                rank=rank,
                frame_id=fid,
                shot_id=int(self._shots[fid]),
                time_s=round(float(self._times[fid]), 2),
                score=round(float(score), 5),
                path=self._paths[fid],
                ranks=frame_ranks.get(fid, {}),
            )
            for rank, (score, fid) in enumerate(ordered, start=1)
        ]
        fusion_ms = (time.perf_counter() - t_fuse_start) * 1000.0
        return moments, bm25_ms, fusion_ms

    def search(
        self,
        descriptions: list[str],
        *,
        top_k: int = 5,
        bm25_query: str | None = None,
        bm25_weight: float = 0.6,
        rrf_k: int = RRF_K,
    ) -> SearchOutput:
        """Run hybrid multi-anchor search over the indexed archive."""
        clean = [d.strip() for d in descriptions if d and d.strip()]
        if not clean:
            raise ValueError("At least one non-empty query description is required")

        t_total = time.perf_counter()

        t0 = time.perf_counter()
        anchor_vecs, hits, misses = self.encoder.encode_batch(clean)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        anchor_scores = anchor_vecs @ self.vectors.T
        vector_ms = (time.perf_counter() - t1) * 1000.0

        moments, bm25_ms, fusion_ms = self._fuse_and_collapse(
            anchor_scores,
            bm25_query=bm25_query,
            bm25_weight=bm25_weight,
            rrf_k=rrf_k,
            top_k=top_k,
        )
        total_ms = (time.perf_counter() - t_total) * 1000.0

        return SearchOutput(
            moments=moments,
            timings=StageTimings(
                encode_ms=round(encode_ms, 3),
                vector_ms=round(vector_ms, 3),
                bm25_ms=round(bm25_ms, 3),
                fusion_ms=round(fusion_ms, 3),
                total_ms=round(total_ms, 3),
            ),
            cache_hits=hits,
            cache_misses=misses,
            backend=self.encoder.backend,
        )

    def search_batch(
        self,
        queries: list[list[str]],
        *,
        top_k: int = 5,
        bm25_queries: list[str | None] | None = None,
        bm25_weight: float = 0.6,
        rrf_k: int = RRF_K,
    ) -> tuple[list[list[ScoredMoment]], StageTimings, int, int]:
        """Encode all anchors across a batch in ONE matrix forward pass, then rank per query."""
        if not queries:
            empty = StageTimings(0.0, 0.0, 0.0, 0.0, 0.0)
            return [], empty, 0, 0

        t_total = time.perf_counter()
        flat_texts: list[str] = []
        slices: list[tuple[int, int]] = []
        for anchors in queries:
            clean = [a.strip() for a in anchors if a and a.strip()]
            if not clean:
                raise ValueError("Every batch item must contain at least one non-empty query")
            start = len(flat_texts)
            flat_texts.extend(clean)
            slices.append((start, len(flat_texts)))

        t0 = time.perf_counter()
        all_vecs, hits, misses = self.encoder.encode_batch(flat_texts)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        all_scores = all_vecs @ self.vectors.T
        vector_ms = (time.perf_counter() - t1) * 1000.0

        bm25_total = 0.0
        fusion_total = 0.0
        batch_moments: list[list[ScoredMoment]] = []
        for idx, (start, end) in enumerate(slices):
            bm25_q = bm25_queries[idx] if bm25_queries and idx < len(bm25_queries) else None
            moments, b_ms, f_ms = self._fuse_and_collapse(
                all_scores[start:end],
                bm25_query=bm25_q,
                bm25_weight=bm25_weight,
                rrf_k=rrf_k,
                top_k=top_k,
            )
            bm25_total += b_ms
            fusion_total += f_ms
            batch_moments.append(moments)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        timings = StageTimings(
            encode_ms=round(encode_ms, 3),
            vector_ms=round(vector_ms, 3),
            bm25_ms=round(bm25_total, 3),
            fusion_ms=round(fusion_total, 3),
            total_ms=round(total_ms, 3),
        )
        return batch_moments, timings, hits, misses

    def search_sequence(
        self,
        events: list[str],
        *,
        top_k: int = 3,
        min_gap_s: float = 1.0,
        candidates_per_event: int = 20,
    ) -> SequenceOutput:
        """TRAKE-style temporal DP finding strictly increasing timestamp chains across events."""
        clean = [e.strip() for e in events if e and e.strip()]
        if len(clean) < 2:
            raise ValueError("Sequence search requires at least 2 ordered event descriptions")

        t_total = time.perf_counter()
        t0 = time.perf_counter()
        event_vecs, hits, misses = self.encoder.encode_batch(clean)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        sim_matrix = event_vecs @ self.vectors.T
        vector_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        # Keep top shot candidates per event
        per_event: list[list[tuple[int, float, float]]] = []  # (frame_id, time_s, cosine)
        for row_idx in range(len(clean)):
            scores = sim_matrix[row_idx]
            best_shot: dict[int, tuple[float, int]] = {}
            for fid, score in enumerate(scores.tolist()):
                shot = int(self._shots[fid])
                if shot not in best_shot or score > best_shot[shot][0]:
                    best_shot[shot] = (score, fid)
            top_cands = sorted(best_shot.values(), key=lambda x: (-x[0], x[1]))[
                :candidates_per_event
            ]
            per_event.append([(fid, float(self._times[fid]), float(sc)) for sc, fid in top_cands])

        # Exact DP over (event_idx, candidate_idx): maximize sum of scores under t_prev + gap <= t_cur
        n_events = len(clean)
        dp: list[list[tuple[float, int]]] = [
            [(cand[2], -1) for cand in per_event[0]]
        ]
        for step in range(1, n_events):
            layer: list[tuple[float, int]] = []
            prev_cands = per_event[step - 1]
            prev_dp = dp[step - 1]
            for _, t_cur, sc_cur in per_event[step]:
                best_val = -1e9
                best_prev = -1
                for p_idx, (_, t_prev, _) in enumerate(prev_cands):
                    if prev_dp[p_idx][0] > -1e8 and t_cur >= t_prev + min_gap_s:
                        cand_val = prev_dp[p_idx][0] + sc_cur
                        if cand_val > best_val:
                            best_val = cand_val
                            best_prev = p_idx
                layer.append((best_val, best_prev))
            dp.append(layer)

        # Backtrack valid chains sorted by total_score + weakest-link tie-break
        chains: list[tuple[float, float, list[SequenceStep]]] = []
        used_signatures: set[tuple[int, ...]] = set()
        final_order = sorted(
            range(len(per_event[-1])), key=lambda idx: dp[-1][idx][0], reverse=True
        )
        for end_idx in final_order:
            total_sc, _ = dp[-1][end_idx]
            if total_sc <= -1e8:
                continue
            indices = [end_idx]
            cur = end_idx
            for step in range(n_events - 1, 0, -1):
                cur = dp[step][cur][1]
                indices.append(cur)
            indices.reverse()
            sig = tuple(per_event[s][indices[s]][0] for s in range(n_events))
            if sig in used_signatures:
                continue
            used_signatures.add(sig)
            steps = [
                SequenceStep(
                    event_index=s,
                    description=clean[s],
                    frame_id=per_event[s][indices[s]][0],
                    shot_id=int(self._shots[per_event[s][indices[s]][0]]),
                    time_s=round(per_event[s][indices[s]][1], 2),
                    score=round(per_event[s][indices[s]][2], 5),
                    path=self._paths[per_event[s][indices[s]][0]],
                )
                for s in range(n_events)
            ]
            min_sc = min(st.score for st in steps)
            chains.append((total_sc, min_sc, steps))

        chains.sort(key=lambda item: (-(item[0] + item[1]), item[2][0].time_s))
        matches = [
            SequenceMatch(
                rank=rank,
                total_score=round(total_sc, 5),
                min_step_score=round(min_sc, 5),
                span_s=round(steps[-1].time_s - steps[0].time_s, 2),
                steps=steps,
            )
            for rank, (total_sc, min_sc, steps) in enumerate(chains[:top_k], start=1)
        ]
        fusion_ms = (time.perf_counter() - t2) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        return SequenceOutput(
            sequences=matches,
            timings=StageTimings(
                encode_ms=round(encode_ms, 3),
                vector_ms=round(vector_ms, 3),
                bm25_ms=0.0,
                fusion_ms=round(fusion_ms, 3),
                total_ms=round(total_ms, 3),
            ),
            cache_hits=hits,
            cache_misses=misses,
            backend=self.encoder.backend,
        )
