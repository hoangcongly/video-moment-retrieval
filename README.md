# Video Moment Retrieval

[![tests](https://github.com/hoangcongly/video-moment-retrieval/actions/workflows/tests.yml/badge.svg)](https://github.com/hoangcongly/video-moment-retrieval/actions/workflows/tests.yml)

Multimodal search that finds a specific moment in a large video archive from a Vietnamese
description. It combines CLIP and SigLIP2 vectors with OCR, speech and metadata search.

Built as a team project for the **Ho Chi Minh City AI Challenge 2026**, over 873 videos,
100,810 shots and about 550,000 frame embeddings. This repository is a cleaned portfolio
version of the [team repository](https://github.com/Cts7426/AI-Challenge---AIC2026---475),
published with the team's agreement. Commit history and authorship are preserved.

![Search results for "a giant rabbit standing in a green meadow"](docs/assets/demo-rabbit.png)

*Top shots for "a giant rabbit standing in a green meadow", from the demo below.
Big Buck Bunny (c) 2008 Blender Foundation, CC BY 3.0, www.bigbuckbunny.org.*

## Results

**Holdout of 19 queries, not used for tuning.** Test arms were fixed before the comparison.

| Configuration | Video-level score | Recall@5 | Recall@20 | Correct video found |
|---|---:|---:|---:|---:|
| Round 2 pipeline | 0.390 | 0.210 | 0.368 | 15/19 |
| **Final pipeline** | **0.642** | **0.526** | **0.789** | **16/19** |

Finding the right video works much better than locating the exact frame: within ±5 frames the
score is only 0.032. In the contest, candidates therefore went through an LLM-assisted visual
review step, and the team scored 13.6/15 in round 2 with that step included. Full analysis is in
[`docs/evaluation/`](docs/evaluation/2026-09-03-holdout-ab-va-gop-nhanh.md) (Vietnamese).

**Recovering from a silent failure.** Re-scored on 17 verified first-round queries:

| State | Final score | Queries scoring |
|---|---:|---:|
| Submitted in round 1 | 0.039 | 2/17 |
| After fixing the translation fallback | 0.489 | 11/17 |
| After also fixing query routing | 0.539 | 15/17 |

An LLM outage made a `try/except` send Vietnamese text to an English-only CLIP encoder. Nothing
crashed, and every query still returned 100 valid-looking rows. The
[post-mortem](docs/postmortem-round1.md) covers how it was found and what changed.

## Try it

The contest data cannot be redistributed, so the demo indexes an openly licensed film. It needs
Python 3.12 and ffmpeg, but no Docker and no API keys.

```bash
make install
make demo
python -m demo.search_video "a butterfly flying near flowers" --sheet result.png
```

The demo covers shot cutting, frame sampling, CLIP encoding, fusion and shot grouping. The full
system also needs Milvus, Elasticsearch and the contest data; see
[`docs/deployment.md`](docs/deployment.md).

## Encoder runtime benchmark

How much can the CLIP encoders be shrunk before ranking quality moves? Each variant was measured
on 1,000 COCO val2017 images and 5,001 caption queries with 4 CPU threads, on two architectures.

**x86-64 (AMD EPYC 9V74, GitHub-hosted runner)**

| Variant | Size (MB) | Text p50 (ms) | Image p50 (ms) | Recall@5 | Cosine to PyTorch (text) |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 577 | 84.0 | 128.9 | 0.781 | 1.0000 |
| ONNX Runtime FP32 | 578 | 128.0 | 187.9 | 0.781 | 1.0000 |
| ONNX Runtime INT8 (dynamic) | 225 | 45.4 | 55.8 | 0.682 | 0.8298 |
| **OpenVINO FP32** | **578** | **32.0** | **45.5** | **0.780** | **1.0000** |
| OpenVINO INT8 (NNCF defaults) | 148 | 18.7 | 25.7 | 0.741 | 0.9430 |

**ARM64 (Apple M5)**

| Variant | Size (MB) | Text p50 (ms) | Image p50 (ms) | Recall@5 | Cosine to PyTorch (text) |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 577 | 10.7 | 15.9 | 0.781 | 1.0000 |
| ONNX Runtime FP32 | 578 | 7.8 | 11.7 | 0.781 | 1.0000 |
| ONNX Runtime INT8 (dynamic) | 225 | 7.6 | 11.1 | 0.772 | 0.9927 |
| OpenVINO FP32 | 578 | 13.1 | 19.6 | 0.782 | 0.9994 |
| OpenVINO INT8 (NNCF defaults) | 148 | 10.6 | 18.2 | 0.712 | 0.9374 |

The main finding is that a quantized model's quality depends on the CPU it runs on:

- On x86, OpenVINO FP32 is 2.6x faster than PyTorch on text with no meaningful Recall@5 change.
- OpenVINO INT8 is 4.5x faster on text and 74% smaller, but costs 4.0 points of Recall@5 on x86
  and 6.9 points on ARM with default NNCF settings.
- ONNX Runtime dynamic INT8 loses only 0.9 points on ARM and 9.9 points on x86. The same artifact
  cannot be validated on one architecture and deployed on another.

No INT8 variant is recommended on x86 yet. The CPU above is AMD, so the numbers say nothing
specific about Intel hardware. Latency on a shared CI runner is also noisier than on a dedicated
machine.

Query encoding can use an FP32 export through `CLIP_TEXT_ONNX=path/to/text.onnx`. Raw results are
in [`benchmarks/encoder_export/results/`](benchmarks/encoder_export/results/). To reproduce:

```bash
pip install -r benchmarks/requirements.txt
python -m benchmarks.encoder_export.run_benchmark --images 1000 --threads 4 --label my-machine
```

## Bilingual retrieval on OpenVid-1M (937,954 clips)

To evaluate Vietnamese and English retrieval beyond the small contest sets, [`openvid/`](openvid/README.md)
trains a lightweight query head over a frozen multilingual BGE-M3 encoder with InfoNCE and
cross-lingual consistency loss against all **937,954** embedded clips in
[OpenVid-1M](https://huggingface.co/datasets/lance-format/openvid-lance) (split by source video to
prevent clip leakage).

**Caption-derived queries** (20,000 held-out English rows; 5,000 Vietnamese rows translated by an
independent VinAI model never used during training):

| Experiment | Recall@1 | Recall@10 | Median rank | Notes |
|---|---:|---:|---:|---|
| English — Ridge baseline | 0.4% | 2.9% | 2,604 | Linear regression |
| English — Linear head, InfoNCE | 5.1% | 17.3% | 170 | Contrastive loss drives most gain |
| **English — MLP head, InfoNCE** | **6.5%** | **23.7%** | **80** | 25.0% after near-duplicate removal |
| Vietnamese — English-only head | — | 8.2% | 1,095 | 0.35 of English R@10 |
| **Vietnamese — Bilingual + consistency** | — | **17.6%** | **134** | **0.77** of English (0.9 goal not met) |

**Vision-written queries** (2,622 held-out queries written by Qwen2.5-VL-7B watching 4 frames per
clip, searching all 937,954 clips for the exact clip):

| Method | English R@1 | English R@10 | Vietnamese R@1 | Vietnamese R@10 | Median rank (en / vi) |
|---|---:|---:|---:|---:|---:|
| Video search, bilingual head | 8.9% | 27.8% | 5.3% | 19.0% | 56 / 177 |
| Caption text search | 12.7% | 29.4% | 6.3% | 15.1% | 87 / 589 |
| **Reciprocal rank fusion of both** | **14.9%** | **37.1%** | **8.1%** | **23.3%** | **31 / 124** |

Fusion improves over either branch alone with non-overlapping 95% confidence intervals in both
languages. `openvid/molab/stage3b_agent.py` adds query translation, BGE-reranker-v2-m3
cross-encoder reranking and uncertainty-gated VLM frame verification. Full protocol and negative
findings are in [`openvid/README.md`](openvid/README.md).

## Production serving & HTTP load benchmark

Beyond batch contest scripts, [`serving/`](serving/) packages the retrieval stack as a standalone
**FastAPI microservice** (`Dockerfile` included) over any indexed open video — with no Milvus,
Elasticsearch, or external API keys required:

- **Multi-backend text encoder** (`serving/encoder.py`): swap `SERVING_BACKEND=pytorch|onnx|openvino`
  without code changes, backed by a thread-safe **partial-batch LRU embedding cache** and strict
  vector-space provenance + L2-norm checks.
- **Hybrid retrieval & temporal DP** (`serving/engine.py`): multi-anchor Dense CLIP + optional
  Okapi BM25 Weighted RRF (`k = 7`) with per-branch rank breakdown, batched encoding
  (`POST /v1/search/batch`), and TRAKE-style **ordered multi-event sequence localization**
  (`POST /v1/search/sequence`).
- **Observability & live console** (`serving/app.py`, `serving/static/index.html`): deep `/ready`
  probe (HTTP 503 on missing index/encoder), Prometheus `/metrics` + `/metrics/json` rolling
  p50/p95/p99 latencies, and a zero-build interactive Web UI at `/`.

```bash
make demo                        # index open-license Big Buck Bunny (596 keyframes / 121 shots)
make export-onnx                 # export 242.6 MB FP32 CLIP text encoder (min cosine = 1.000000)
SERVING_BACKEND=onnx SERVING_MODEL_PATH=serving/.cache/clip_text.onnx make serve
# Open http://localhost:8000 (Web UI), /docs (OpenAPI), or /metrics (Prometheus)
```

Or run in Docker:

```bash
docker build -t video-moment-retrieval:latest .
docker run --rm -p 8000:8000 -v "$PWD/demo/.cache:/app/demo/.cache" video-moment-retrieval:latest
```

**Live HTTP load benchmark** (Apple Silicon ARM64, 4 CPU threads, real FastAPI/Uvicorn server over
the 596-keyframe / 121-shot Big Buck Bunny index; raw output in
[`benchmarks/serving/results/apple-m5.json`](benchmarks/serving/results/apple-m5.json)):

| Backend | Scenario | Queries/s (QPS) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|
| `pytorch` | Cold cache (c=1) | 81.3 | 12.23 | 12.48 | 12.59 |
| `pytorch` | Cold cache (c=4) | 133.8 | 29.14 | 35.31 | 36.26 |
| `pytorch` | Warm LRU cache (c=4) | **967.4** | **3.46** | **9.60** | 12.87 |
| `pytorch` | Cold batched (batch=16) | 67.0 | 266.02 | 297.65 | 300.44 |
| **`onnx` (FP32)** | **Cold cache (c=1)** | **107.5** | **9.10** | **9.63** | **11.60** |
| **`onnx` (FP32)** | **Cold cache (c=4)** | **187.5** | **19.98** | **25.40** | **28.89** |
| `onnx` (FP32) | Warm LRU cache (c=4) | 891.8 | 3.84 | 10.56 | 13.68 |
| `onnx` (FP32) | Cold batched (batch=16) | 69.2 | 232.88 | 290.24 | 305.70 |

Key serving observations:
- Exporting only the text encoder to ONNX FP32 cuts runtime artifact size from 577 MB to **242.6 MB**
  at `1.000000` cosine parity and raises cold HTTP throughput by **+32% at c=1** (`81.3 → 107.5 QPS`)
  and **+40% at c=4** (`133.8 → 187.5 QPS`).
- The bounded LRU embedding cache cuts p50 latency ~5× (`19.98 → 3.84 ms`) and sustains **892–967 QPS**.
- **Negative CPU batching finding:** large single-request batches (`batch=16`) serialize across 4 CPU
  threads and exceed L1/L2 cache working sets, delivering lower throughput (`67–69 QPS`) and 10× higher
  latency than concurrent `batch=1` requests (`187.5 QPS`). Re-run on any machine via `make load-test`.

## How it works

```mermaid
flowchart LR
    Q[Vietnamese query] --> T[Translate and validate]
    T --> V[CLIP / SigLIP2]
    T --> X[OCR, ASR, objects, metadata]
    V --> F[Weighted RRF]
    X --> F
    F --> S[Shot grouping and slot allocation]
    S --> O[Validated submission]
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for module boundaries and the invariants that guard
against silent errors. Some decisions that came from measurement:

- **Encoders are interleaved, not score-fused.** CLIP and SigLIP2 each won different queries, and
  their scores have different scales. Together they put the answer in the candidate set for 12/18
  queries, against 9/18 for either alone.
- **Anchors describing different moments are not fused.** Reciprocal rank fusion rewarded shots
  that vaguely matched everything, and Recall@1 fell from 6/17 to 1/17.
- **The head of the ranking is never reshuffled.** Under the contest scoring curve, moving one
  answer from rank 1 to rank 5 costs as much as rescuing a lost query gains.
- **The holdout has a usage budget.** Runs are logged in
  [`dev_set/holdout_log.md`](dev_set/holdout_log.md), and promotion goes through a gate that fails
  closed.

## Tests

```bash
make test
```

The suite has 1,005 tests: 962 pass and 43 skip because they need contest files. Tests run against
a generated catalog with the same schema as the contest tables
([`scripts/make_synthetic_catalog.py`](scripts/make_synthetic_catalog.py)), so CI needs no private
data. That catalog checks code behavior only; the scores above come from the real contest data,
OpenVid-1M, COCO val2017, and live HTTP serving benchmarks.

## Limitations

- Contest result tables rest on small query sets of 17 to 20, so small differences are not meaningful.
- Frame-level localization is the weakest stage without visual review.
- The OpenVid-1M Vietnamese retrieval target (0.9 of English R@10) was not reached (0.77 on
  caption queries, 0.63 on VLM-written queries).
- The full contest system cannot be run from this repository alone, because the contest data is excluded.
- Most code comments and detailed contest reports are in Vietnamese.

## Team

| Member | Main areas |
|---|---|
| [Hoàng Công Lý](https://github.com/hoangcongly) | KIS pipeline, evaluation tooling, SigLIP2 integration, post-mortem, ONNX/OpenVINO benchmark, OpenVid-1M bilingual retrieval, serving microservice & load benchmark, this portfolio version |
| [Cts7426](https://github.com/Cts7426) | Search and indexing, Q&A hypotheses, release workflow |
| Ngô Xuân Minh Hoàng | Slot allocator, debug UI and labeling, preflight checks |

No open-source license has been granted; all rights remain with the authors.
