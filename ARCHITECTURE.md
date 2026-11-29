# Architecture

The system finds moments in a large video archive for three batch tasks:

- **KIS (known-item search):** return the `video_id` and `frame_id` matching a description.
- **Q&A:** find evidence and answer a question at the correct frame.
- **TRAKE:** pick one video and several frames in the order the events happen.

It is optimized for reproducible batch runs. Heavy models stay out of the online `/search` path.

```mermaid
flowchart LR
    A[Videos and contest metadata] --> B[Offline jobs<br/>shots, keyframes, OCR, ASR]
    B --> C[(Milvus<br/>CLIP, SigLIP2)]
    B --> D[(Elasticsearch<br/>metadata, objects, OCR, ASR)]
    Q[Vietnamese query] --> T[LLM adapter<br/>translation and validation]
    T --> S[Hybrid search<br/>weighted RRF]
    C --> S
    D --> S
    S --> R[Task runners<br/>KIS, Q&A, TRAKE]
    R --> V[Slot allocator<br/>and validator]
    V --> Z[Submission ZIP]
```

## Module boundaries

| Path | Responsibility |
|---|---|
| `preprocessing/` | Offline shot detection, keyframes, OCR, ASR and scene-graph jobs |
| `backend/indexing/` | The only connection point to Milvus and Elasticsearch; idempotent loaders |
| `backend/retrieval/` | Query understanding, independent search branches, weighted RRF |
| `backend/tasks/` | KIS, Q&A and TRAKE logic on top of retrieval, with replayable evidence |
| `backend/slot/`, `backend/export/` | Result-slot allocation, format validation, CSV and ZIP output |
| `backend/llm/adapter.py` | The only place that calls an LLM; the provider is chosen by environment |
| `data/config/` | Models, weights, paths and policies, so callers hold no hard-coded values |
| `dev_set/` | Scorer, tune and holdout tooling, and the promotion gate |
| `demo/` | A small end-to-end path that needs no contest data or services |
| `serving/` | Standalone FastAPI microservice (PyTorch/ONNX/OpenVINO, LRU cache, hybrid RRF, temporal sequence DP, Prometheus metrics, Web UI, HTTP load test) |
| `benchmarks/` | Encoder export/quantization comparison and live HTTP serving load benchmarks |
| `openvid/` | Bilingual InfoNCE query encoder, VLM query benchmark and reranking on OpenVid-1M |

## Search

`backend/retrieval/search.py` runs each branch independently, and a failing branch returns an
empty list instead of failing the query:

1. CLIP vectors in Milvus, with an optional second SigLIP2 branch
2. Metadata BM25 at video level
3. Object labels at keyframe level
4. OCR BM25 at keyframe level, plus a rare-token probe for on-screen text
5. ASR BM25 over time segments

Results merge through weighted reciprocal rank fusion with `k = 7`, and every branch's rank is
kept for debugging. CLIP and SigLIP2 scores are never added directly, because the two vector
spaces have different scales.

## Invariants

These mistakes produce wrong results without an exception, so each is enforced in code or tests.
The full list, in Vietnamese, is in [`docs/handbook.md`](docs/handbook.md) section 12.

- Every vector is L2-normalized before indexing and before querying.
- Each vector artifact carries a metadata file, and its model is asserted on load.
- `keyframe_id` is the only join key between vector, text and frame tables.
- Query expansion uses several short captions encoded separately, because CLIP silently
  truncates at 77 tokens.
- No hard-coded score thresholds: real CLIP cosine values sit around 0.2 to 0.3.
- The submitted frame always comes from the frame map, never from an image file name.
- VLM models never run on the online path, and the public `search()` has no parameter to reach them.
- Any change that affects the pipeline must re-measure latency.

Older design notes are in [`docs/architecture.vi.md`](docs/architecture.vi.md).
