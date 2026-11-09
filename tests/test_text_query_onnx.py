"""The optional ONNX path must honor the same contract as the PyTorch path."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from backend.retrieval import text_query
from data.config.clip_model import CLIP_EMBEDDING_DIM


class _Input:
    name = "tokens"


class _FakeSession:
    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.received: dict | None = None

    def get_inputs(self) -> list[_Input]:
        return [_Input()]

    def run(self, _outputs, feed: dict) -> list[np.ndarray]:
        self.received = feed
        return [self.output]


@pytest.fixture
def onnx_stack(monkeypatch):
    def install(dimension: int) -> _FakeSession:
        session = _FakeSession(np.full((1, dimension), 3.0, dtype=np.float32))
        tokenizer = lambda texts: np.zeros((len(texts), 77), dtype=np.int32)  # noqa: E731
        open_clip = types.SimpleNamespace(get_tokenizer=lambda _name: _Tokens(tokenizer))
        runtime = types.SimpleNamespace(InferenceSession=lambda *_a, **_k: session)
        monkeypatch.setitem(sys.modules, "open_clip", open_clip)
        monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
        monkeypatch.setattr(text_query, "_onnx_session", None)
        monkeypatch.setattr(text_query, "_onnx_session_path", None)
        monkeypatch.setenv("CLIP_TEXT_ONNX", "text.onnx")
        return session

    return install


class _Tokens:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, texts):
        return types.SimpleNamespace(numpy=lambda: self.tokenizer(texts))


def test_onnx_vector_is_normalized_and_int64_tokens_are_fed(onnx_stack):
    session = onnx_stack(CLIP_EMBEDDING_DIM)
    vector = text_query.encode_text("a man in a conical hat")
    assert vector.shape == (CLIP_EMBEDDING_DIM,)
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert session.received["tokens"].dtype == np.int64


def test_onnx_model_with_wrong_dimension_is_rejected(onnx_stack):
    onnx_stack(CLIP_EMBEDDING_DIM + 1)
    with pytest.raises(AssertionError):
        text_query.encode_text("a man in a conical hat")
