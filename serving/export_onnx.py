"""Export the CLIP text encoder to ONNX with provenance metadata and parity check.

Usage:
    python -m serving.export_onnx --out serving/.cache/clip_text.onnx
    python -m serving.export_onnx --out serving/.cache/clip_text.onnx --int8
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED

DEFAULT_ONNX_PATH = Path("serving/.cache/clip_text.onnx")
PARITY_PROBES = [
    "a giant rabbit standing in a green meadow",
    "a butterfly flying near yellow flowers",
    "a squirrel holding an acorn on a tree branch",
    "two birds chirping in the forest at sunrise",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_text_onnx(
    out_path: Path = DEFAULT_ONNX_PATH,
    *,
    quantize_int8: bool = False,
    verify_parity: bool = True,
) -> Path:
    """Export OpenCLIP text encoder (opset 17, dynamic batch) and verify cosine parity."""
    import onnxruntime as ort
    import open_clip
    import torch

    class _TextWrapper(torch.nn.Module):
        def __init__(self, clip_model) -> None:
            super().__init__()
            self.clip_model = clip_model

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            return self.clip_model.encode_text(tokens, normalize=True)

    model, _, _ = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path if not quantize_int8 else out_path.with_suffix(".fp32.onnx")

    if not fp32_path.exists():
        example = torch.zeros((1, 77), dtype=torch.long)
        torch.onnx.export(
            _TextWrapper(model).eval(),
            (example,),
            str(fp32_path),
            input_names=["tokens"],
            output_names=["embedding"],
            dynamic_axes={"tokens": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    final_path = fp32_path
    variant = "onnx-fp32"
    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        if not out_path.exists():
            quantize_dynamic(
                str(fp32_path),
                str(out_path),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
        final_path = out_path
        variant = "onnx-int8-dynamic"

    min_cosine = 1.0
    if verify_parity:
        tokens = tokenizer(PARITY_PROBES)
        with torch.inference_mode():
            ref = model.encode_text(tokens, normalize=True).numpy().astype(np.float32)

        sess = ort.InferenceSession(str(final_path), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        got = sess.run(None, {inp_name: tokens.numpy().astype(np.int64)})[0].astype(np.float32)
        got = got / np.clip(np.linalg.norm(got, axis=-1, keepdims=True), 1e-12, None)
        cosines = np.sum(ref * got, axis=-1)
        min_cosine = float(np.min(cosines))
        if not quantize_int8 and min_cosine < 0.999:
            raise RuntimeError(
                f"FP32 ONNX parity failed: min cosine={min_cosine:.6f} < 0.999"
            )

    meta = {
        "model": CLIP_MODEL_NAME,
        "pretrained": CLIP_PRETRAINED,
        "dimension": CLIP_EMBEDDING_DIM,
        "variant": variant,
        "opset": 17,
        "size_mb": round(final_path.stat().st_size / (1024 * 1024), 2),
        "sha256": _sha256(final_path),
        "min_cosine_to_pytorch": round(min_cosine, 6),
    }
    meta_path = final_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CLIP text encoder to ONNX")
    parser.add_argument("--out", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--int8", action="store_true", help="also apply dynamic INT8 quantization")
    args = parser.parse_args()

    path = export_text_onnx(args.out, quantize_int8=args.int8)
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    print(f"Exported {path} ({meta['size_mb']} MB, min_cosine={meta['min_cosine_to_pytorch']})")


if __name__ == "__main__":
    main()
