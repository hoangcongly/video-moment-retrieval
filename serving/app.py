"""Production FastAPI serving application for multimodal video moment retrieval.

Run locally after building the open-license demo index (``make demo``):

    python -m uvicorn serving.app:app --host 0.0.0.0 --port 8000

Switch text encoder runtime without code changes:

    SERVING_BACKEND=onnx SERVING_MODEL_PATH=serving/.cache/clip_text.onnx \
        python -m uvicorn serving.app:app --port 8000
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from data.config.search_weights import RRF_K
from demo.index_video import DEFAULT_OUTPUT as DEFAULT_DEMO_INDEX
from serving.encoder import EncoderConfig, build_encoder
from serving.engine import MomentSearchEngine
from serving.metrics import ServingMetrics

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SearchRequest(BaseModel):
    queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=8,
        description="One or more paraphrases (anchors) describing the same video moment.",
    )
    top_k: int = Field(5, ge=1, le=50)
    bm25_query: str | None = Field(
        None,
        description="Optional lexical query fused via Weighted RRF when text metadata is indexed.",
    )
    bm25_weight: float = Field(0.6, ge=0.0, le=5.0)
    rrf_k: int = Field(RRF_K, ge=1, le=200)


class MomentDTO(BaseModel):
    rank: int
    frame_id: int
    shot_id: int
    time_s: float
    timestamp: str
    score: float
    ranks: dict[str, int]
    thumbnail_url: str


class TimingsDTO(BaseModel):
    encode_ms: float
    vector_ms: float
    bm25_ms: float
    fusion_ms: float
    total_ms: float


class SearchResponse(BaseModel):
    request_id: str
    backend: str
    cache_hits: int
    cache_misses: int
    timings_ms: TimingsDTO
    moments: list[MomentDTO]


class BatchSearchItem(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=8)
    bm25_query: str | None = None


class BatchSearchRequest(BaseModel):
    items: list[BatchSearchItem] = Field(..., min_length=1, max_length=64)
    top_k: int = Field(5, ge=1, le=50)
    bm25_weight: float = Field(0.6, ge=0.0, le=5.0)
    rrf_k: int = Field(RRF_K, ge=1, le=200)


class BatchSearchResponse(BaseModel):
    request_id: str
    backend: str
    batch_size: int
    cache_hits: int
    cache_misses: int
    timings_ms: TimingsDTO
    results: list[list[MomentDTO]]


class SequenceSearchRequest(BaseModel):
    events: list[str] = Field(
        ...,
        min_length=2,
        max_length=8,
        description="Ordered list of events occurring sequentially in the video.",
    )
    top_k: int = Field(3, ge=1, le=20)
    min_gap_s: float = Field(1.0, ge=0.0, le=600.0)
    candidates_per_event: int = Field(20, ge=2, le=100)


class SequenceStepDTO(BaseModel):
    event_index: int
    description: str
    frame_id: int
    shot_id: int
    time_s: float
    timestamp: str
    score: float
    thumbnail_url: str


class SequenceMatchDTO(BaseModel):
    rank: int
    total_score: float
    min_step_score: float
    span_s: float
    steps: list[SequenceStepDTO]


class SequenceSearchResponse(BaseModel):
    request_id: str
    backend: str
    cache_hits: int
    cache_misses: int
    timings_ms: TimingsDTO
    sequences: list[SequenceMatchDTO]


def _fmt_time(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    return f"{mins:02d}:{secs:02d}"


def _thumb_url(path: str, has_frames: bool) -> str:
    return f"/frames/{path}" if has_frames and path else ""


def _load_engine_from_env() -> MomentSearchEngine:
    index_dir = Path(os.environ.get("SERVING_INDEX_DIR", str(DEFAULT_DEMO_INDEX)))
    backend = os.environ.get("SERVING_BACKEND", "pytorch")
    model_path_raw = os.environ.get("SERVING_MODEL_PATH", "").strip()
    threads = int(os.environ.get("SERVING_THREADS", "4"))
    cache_size = int(os.environ.get("SERVING_CACHE_SIZE", "2048"))

    encoder = build_encoder(
        EncoderConfig(
            backend=backend,
            model_path=Path(model_path_raw) if model_path_raw else None,
            threads=threads,
            cache_size=cache_size,
        )
    )
    return MomentSearchEngine.from_index_dir(index_dir, encoder)


def create_app(engine: MomentSearchEngine | None = None) -> FastAPI:
    """Create a configured FastAPI serving app (inject ``engine`` directly for tests)."""
    metrics = ServingMetrics()
    state: dict[str, MomentSearchEngine | str | None] = {
        "engine": engine,
        "load_error": None,
    }

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if state["engine"] is None:
            try:
                loaded = _load_engine_from_env()
                state["engine"] = loaded
                if loaded.frames_dir is not None and loaded.frames_dir.is_dir():
                    application.mount(
                        "/frames",
                        StaticFiles(directory=loaded.frames_dir),
                        name="frames",
                    )
            except Exception as exc:  # pragma: no cover - surfaced cleanly via /ready 503
                state["load_error"] = str(exc)
        yield

    application = FastAPI(
        title="Video Moment Retrieval — Serving API",
        description=(
            "Production multimodal video moment search with multi-backend CLIP "
            "(PyTorch / ONNX Runtime / OpenVINO), LRU embedding cache, Weighted RRF, "
            "temporal sequence DP, and Prometheus telemetry."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    if engine is not None and engine.frames_dir is not None and engine.frames_dir.is_dir():
        application.mount("/frames", StaticFiles(directory=engine.frames_dir), name="frames")

    def _require_engine() -> MomentSearchEngine:
        eng = state["engine"]
        if not isinstance(eng, MomentSearchEngine):
            detail = state["load_error"] or "Search engine is not initialized"
            raise HTTPException(status_code=503, detail=detail)
        return eng

    @application.get("/", include_in_schema=False)
    def root():
        index_html = STATIC_DIR / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return {"service": "video-moment-retrieval", "docs": "/docs"}

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def ready():
        eng = state["engine"]
        if not isinstance(eng, MomentSearchEngine):
            return JSONResponse(
                status_code=503,
                content={"ready": False, "error": state["load_error"] or "uninitialized"},
            )
        report = eng.health_check()
        return JSONResponse(status_code=200 if report["ready"] else 503, content=report)

    @application.get("/v1/index/info")
    def index_info() -> dict:
        eng = _require_engine()
        return {**eng.info(), "cache": eng.encoder.cache_stats()}

    @application.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        eng = state["engine"]
        cache_stats = eng.encoder.cache_stats() if isinstance(eng, MomentSearchEngine) else None
        idx_info = eng.info() if isinstance(eng, MomentSearchEngine) else None
        return metrics.to_prometheus(cache_stats=cache_stats, index_info=idx_info)

    @application.get("/metrics/json")
    def json_metrics() -> dict:
        eng = state["engine"]
        cache_stats = eng.encoder.cache_stats() if isinstance(eng, MomentSearchEngine) else None
        idx_info = eng.info() if isinstance(eng, MomentSearchEngine) else None
        return metrics.snapshot(cache_stats=cache_stats, index_info=idx_info)

    @application.post("/v1/search", response_model=SearchResponse)
    def search_endpoint(req: SearchRequest) -> SearchResponse:
        eng = _require_engine()
        t0 = time.perf_counter()
        try:
            out = eng.search(
                req.queries,
                top_k=req.top_k,
                bm25_query=req.bm25_query,
                bm25_weight=req.bm25_weight,
                rrf_k=req.rrf_k,
            )
        except ValueError as exc:
            metrics.record(
                endpoint="/v1/search",
                status_code=422,
                total_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        has_frames = eng.frames_dir is not None
        metrics.record(
            endpoint="/v1/search",
            status_code=200,
            total_ms=out.timings.total_ms,
            encode_ms=out.timings.encode_ms,
            query_count=1,
        )
        return SearchResponse(
            request_id=f"req-{uuid.uuid4().hex[:12]}",
            backend=out.backend,
            cache_hits=out.cache_hits,
            cache_misses=out.cache_misses,
            timings_ms=TimingsDTO(**out.timings.__dict__),
            moments=[
                MomentDTO(
                    rank=m.rank,
                    frame_id=m.frame_id,
                    shot_id=m.shot_id,
                    time_s=m.time_s,
                    timestamp=_fmt_time(m.time_s),
                    score=m.score,
                    ranks=m.ranks,
                    thumbnail_url=_thumb_url(m.path, has_frames),
                )
                for m in out.moments
            ],
        )

    @application.post("/v1/search/batch", response_model=BatchSearchResponse)
    def search_batch_endpoint(req: BatchSearchRequest) -> BatchSearchResponse:
        eng = _require_engine()
        t0 = time.perf_counter()
        try:
            results, timings, hits, misses = eng.search_batch(
                [item.queries for item in req.items],
                top_k=req.top_k,
                bm25_queries=[item.bm25_query for item in req.items],
                bm25_weight=req.bm25_weight,
                rrf_k=req.rrf_k,
            )
        except ValueError as exc:
            metrics.record(
                endpoint="/v1/search/batch",
                status_code=422,
                total_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        has_frames = eng.frames_dir is not None
        metrics.record(
            endpoint="/v1/search/batch",
            status_code=200,
            total_ms=timings.total_ms,
            encode_ms=timings.encode_ms,
            query_count=len(req.items),
        )
        return BatchSearchResponse(
            request_id=f"req-{uuid.uuid4().hex[:12]}",
            backend=eng.encoder.backend,
            batch_size=len(req.items),
            cache_hits=hits,
            cache_misses=misses,
            timings_ms=TimingsDTO(**timings.__dict__),
            results=[
                [
                    MomentDTO(
                        rank=m.rank,
                        frame_id=m.frame_id,
                        shot_id=m.shot_id,
                        time_s=m.time_s,
                        timestamp=_fmt_time(m.time_s),
                        score=m.score,
                        ranks=m.ranks,
                        thumbnail_url=_thumb_url(m.path, has_frames),
                    )
                    for m in group
                ]
                for group in results
            ],
        )

    @application.post("/v1/search/sequence", response_model=SequenceSearchResponse)
    def search_sequence_endpoint(req: SequenceSearchRequest) -> SequenceSearchResponse:
        eng = _require_engine()
        t0 = time.perf_counter()
        try:
            out = eng.search_sequence(
                req.events,
                top_k=req.top_k,
                min_gap_s=req.min_gap_s,
                candidates_per_event=req.candidates_per_event,
            )
        except ValueError as exc:
            metrics.record(
                endpoint="/v1/search/sequence",
                status_code=422,
                total_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        has_frames = eng.frames_dir is not None
        metrics.record(
            endpoint="/v1/search/sequence",
            status_code=200,
            total_ms=out.timings.total_ms,
            encode_ms=out.timings.encode_ms,
            query_count=1,
        )
        return SequenceSearchResponse(
            request_id=f"req-{uuid.uuid4().hex[:12]}",
            backend=out.backend,
            cache_hits=out.cache_hits,
            cache_misses=out.cache_misses,
            timings_ms=TimingsDTO(**out.timings.__dict__),
            sequences=[
                SequenceMatchDTO(
                    rank=seq.rank,
                    total_score=seq.total_score,
                    min_step_score=seq.min_step_score,
                    span_s=seq.span_s,
                    steps=[
                        SequenceStepDTO(
                            event_index=st.event_index,
                            description=st.description,
                            frame_id=st.frame_id,
                            shot_id=st.shot_id,
                            time_s=st.time_s,
                            timestamp=_fmt_time(st.time_s),
                            score=st.score,
                            thumbnail_url=_thumb_url(st.path, has_frames),
                        )
                        for st in seq.steps
                    ],
                )
                for seq in out.sequences
            ],
        )

    return application


app = create_app()
