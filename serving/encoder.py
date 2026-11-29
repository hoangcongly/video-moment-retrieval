"""Multi-backend thread-safe CLIP text encoder with bounded LRU embedding cache.

Supports PyTorch (OpenCLIP FP32), ONNX Runtime (FP32/INT8), and OpenVINO IR
through one interface. For batched requests, only cache misses execute a single
batched forward pass; hits are returned immediately without invoking the model.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED

BatchEncodeFn = Callable[[list[str]], np.ndarray]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if not np.all(np.isfinite(arr)) or np.any(norms <= 1e-12):
        raise ValueError("Encoder returned non-finite or zero-norm vectors")
    return (arr / norms).astype(np.float32, copy=False)


def _normalize_cache_key(text: str) -> str:
    return " ".join(text.strip().split())


@dataclass(frozen=True)
class EncoderConfig:
    backend: str = "pytorch"  # "pytorch" | "onnx" | "openvino"
    model_path: Path | None = None
    threads: int = 4
    cache_size: int = 2048
    model_name: str = CLIP_MODEL_NAME
    pretrained: str = CLIP_PRETRAINED
    embedding_dim: int = CLIP_EMBEDDING_DIM


class CachedTextEncoder:
    """Thread-safe batched text encoder with partial-batch LRU cache and L2 guard."""

    def __init__(
        self,
        encode_fn: BatchEncodeFn,
        *,
        backend: str,
        embedding_dim: int = CLIP_EMBEDDING_DIM,
        cache_size: int = 2048,
        model_path: str | None = None,
    ) -> None:
        self._encode_fn = encode_fn
        self.backend = backend
        self.embedding_dim = embedding_dim
        self.cache_size = max(0, int(cache_size))
        self.model_path = model_path

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def encode_batch(self, texts: list[str]) -> tuple[np.ndarray, int, int]:
        """Encode texts into L2-normalized float32 embeddings.

        Returns ``(embeddings[N, D], cache_hits, cache_misses)``.
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32), 0, 0

        keys = [_normalize_cache_key(t) for t in texts]
        results: list[np.ndarray | None] = [None] * len(texts)
        missing_positions: dict[str, list[int]] = {}
        hits = 0

        if self.cache_size > 0:
            with self._lock:
                for idx, key in enumerate(keys):
                    cached = self._cache.get(key)
                    if cached is not None:
                        self._cache.move_to_end(key)
                        results[idx] = cached
                        hits += 1
                    else:
                        missing_positions.setdefault(key, []).append(idx)
                self._hits += hits
        else:
            for idx, key in enumerate(keys):
                missing_positions.setdefault(key, []).append(idx)

        misses = len(texts) - hits
        if missing_positions:
            unique_missing = list(missing_positions.keys())
            raw = self._encode_fn(unique_missing)
            normalized = _l2_normalize(raw)
            if normalized.shape != (len(unique_missing), self.embedding_dim):
                raise ValueError(
                    f"Expected shape {(len(unique_missing), self.embedding_dim)}, "
                    f"got {normalized.shape}"
                )

            with self._lock:
                self._misses += misses
                for row_idx, key in enumerate(unique_missing):
                    vec = normalized[row_idx].copy()
                    for pos in missing_positions[key]:
                        results[pos] = vec
                    if self.cache_size > 0:
                        self._cache[key] = vec
                        self._cache.move_to_end(key)
                        while len(self._cache) > self.cache_size:
                            self._cache.popitem(last=False)

        stacked = np.stack([vec for vec in results if vec is not None], axis=0)
        return stacked, hits, misses

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def cache_stats(self) -> dict[str, float | int]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "size": len(self._cache),
                "max_size": self.cache_size,
            }


def _pytorch_encode_fn(config: EncoderConfig) -> BatchEncodeFn:
    import open_clip
    import torch

    torch.set_num_threads(max(1, config.threads))
    model, _, _ = open_clip.create_model_and_transforms(
        config.model_name, pretrained=config.pretrained
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(config.model_name)

    def encode(texts: list[str]) -> np.ndarray:
        tokens = tokenizer(texts)
        with torch.inference_mode():
            features = model.encode_text(tokens, normalize=True)
            return features.cpu().numpy().astype(np.float32)

    return encode


def _onnx_encode_fn(config: EncoderConfig) -> BatchEncodeFn:
    import onnxruntime as ort
    import open_clip

    if config.model_path is None or not Path(config.model_path).is_file():
        raise FileNotFoundError(
            f"ONNX model not found at {config.model_path!r}. "
            "Export it first via: python -m serving.export_onnx"
        )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, config.threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(config.model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    tokenizer = open_clip.get_tokenizer(config.model_name)

    def encode(texts: list[str]) -> np.ndarray:
        tokens = tokenizer(texts).numpy().astype(np.int64)
        out = session.run(None, {input_name: tokens})[0]
        return np.asarray(out, dtype=np.float32)

    return encode


def _openvino_encode_fn(config: EncoderConfig) -> BatchEncodeFn:
    import open_clip
    import openvino as ov

    if config.model_path is None or not Path(config.model_path).exists():
        raise FileNotFoundError(f"OpenVINO model not found at {config.model_path!r}")

    core = ov.Core()
    compiled = core.compile_model(
        str(config.model_path),
        "CPU",
        {"INFERENCE_NUM_THREADS": max(1, config.threads), "NUM_STREAMS": "1"},
    )
    tokenizer = open_clip.get_tokenizer(config.model_name)
    # Lock single compiled request or create per-call infer request for thread safety
    def encode(texts: list[str]) -> np.ndarray:
        tokens = tokenizer(texts).numpy().astype(np.int64)
        request = compiled.create_infer_request()
        out = request.infer({0: tokens})[compiled.output(0)]
        return np.asarray(out, dtype=np.float32)

    return encode


def build_encoder(config: EncoderConfig) -> CachedTextEncoder:
    """Instantiate a thread-safe cached encoder for the configured runtime backend."""
    backend = config.backend.strip().lower()
    if backend == "pytorch":
        fn = _pytorch_encode_fn(config)
    elif backend == "onnx":
        fn = _onnx_encode_fn(config)
    elif backend == "openvino":
        fn = _openvino_encode_fn(config)
    else:
        raise ValueError(f"Unsupported backend {config.backend!r}; expected pytorch|onnx|openvino")

    return CachedTextEncoder(
        fn,
        backend=backend,
        embedding_dim=config.embedding_dim,
        cache_size=config.cache_size,
        model_path=str(config.model_path) if config.model_path else None,
    )
