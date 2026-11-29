# Multi-stage production container for the Video Moment Retrieval serving API.
#
# Build:
#   docker build -t video-moment-retrieval:latest .
#
# Run (mounts a pre-built index or builds the open-license demo index):
#   docker run --rm -p 8000:8000 -v "$PWD/demo/.cache:/app/demo/.cache" \
#     video-moment-retrieval:latest

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install fastapi "uvicorn[standard]" pydantic numpy pandas pyarrow pillow \
        open_clip_torch onnxruntime httpx

FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SERVING_INDEX_DIR=/app/demo/.cache/big_buck_bunny \
    SERVING_BACKEND=pytorch \
    SERVING_THREADS=4 \
    SERVING_CACHE_SIZE=2048

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg curl && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --uid 10001 appuser

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=appuser:appuser data/config ./data/config
COPY --chown=appuser:appuser demo ./demo
COPY --chown=appuser:appuser serving ./serving

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/ready || exit 1

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
