"""Export the CLIP query/image encoders and measure what each runtime costs.

The retrieval stack spends most of its online budget in the text encoder, so the
useful question is not "which runtime is fastest" but "how much latency can be
removed before ranking quality moves". Every variant is therefore scored on the
same three axes: artifact size, single-item CPU latency, and text-to-image
retrieval quality on COCO val2017 captions.

Run from the repository root:

    python -m benchmarks.encoder_export.run_benchmark --images 1000 --threads 4

Downloads go to ``benchmarks/.cache`` and are never committed. COCO images keep
their original licenses; only the aggregate numbers are stored in this repo.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from benchmarks.encoder_export.metrics import latency_summary, mean_cosine, retrieval_metrics
from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED

REPO_ROOT = Path(__file__).resolve().parents[2]
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_MEMBER = "annotations/captions_val2017.json"
SEED = 20260903
LATENCY_WARMUP = 10
LATENCY_SAMPLES = 200
CALIBRATION_IMAGES = 300

Array = np.ndarray
EncodeFn = Callable[[Array], Array]


@dataclass(frozen=True)
class Sample:
    image_ids: list[int]
    image_paths: list[Path]
    captions: list[str]
    caption_targets: Array
    calibration_paths: list[Path]
    calibration_captions: list[str]


@dataclass
class VariantResult:
    variant: str
    size_mb: float
    text_p50_ms: float
    text_p95_ms: float
    image_p50_ms: float
    image_p95_ms: float
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    text_cosine_to_reference: float
    image_cosine_to_reference: float


def _download(url: str, target: Path) -> Path:
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as sink:
        while chunk := response.read(1 << 20):
            sink.write(chunk)
    temporary.rename(target)
    return target


def load_annotations(cache: Path, explicit: Path | None) -> dict:
    if explicit is not None:
        return json.loads(explicit.read_text(encoding="utf-8"))
    archive = _download(ANNOTATIONS_URL, cache / "annotations_trainval2017.zip")
    with zipfile.ZipFile(archive) as bundle, bundle.open(ANNOTATIONS_MEMBER) as handle:
        return json.load(handle)


def prepare_sample(cache: Path, n_images: int, annotations: Path | None) -> Sample:
    """Pick a seeded, disjoint evaluation and calibration split of COCO val2017."""
    data = load_annotations(cache, annotations)
    captions_by_image: dict[int, list[str]] = {}
    for row in data["annotations"]:
        captions_by_image.setdefault(row["image_id"], []).append(row["caption"].strip())

    images = sorted(data["images"], key=lambda row: row["id"])
    random.Random(SEED).shuffle(images)
    needed = n_images + CALIBRATION_IMAGES
    chosen = images[:needed]

    image_dir = cache / "val2017"
    with ThreadPoolExecutor(max_workers=16) as pool:
        paths = list(
            pool.map(lambda row: _download(row["coco_url"], image_dir / row["file_name"]), chosen)
        )

    evaluation, calibration = chosen[:n_images], chosen[n_images:]
    captions: list[str] = []
    targets: list[int] = []
    for position, row in enumerate(evaluation):
        for caption in captions_by_image[row["id"]]:
            captions.append(caption)
            targets.append(position)

    return Sample(
        image_ids=[row["id"] for row in evaluation],
        image_paths=paths[:n_images],
        captions=captions,
        caption_targets=np.asarray(targets, dtype=np.int64),
        calibration_paths=paths[n_images:],
        calibration_captions=[captions_by_image[row["id"]][0] for row in calibration],
    )


def _load_clip():
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(CLIP_MODEL_NAME)


def preprocess_images(paths: list[Path], preprocess) -> Array:
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(preprocess(image.convert("RGB")).numpy())
    return np.stack(arrays)


def tokenize(captions: list[str], tokenizer) -> Array:
    return tokenizer(captions).numpy().astype(np.int64)


def _normalize(vectors: Array) -> Array:
    return vectors / np.clip(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12, None)


def export_onnx(model, directory: Path) -> tuple[Path, Path]:
    import torch

    class TextEncoder(torch.nn.Module):
        def __init__(self, clip) -> None:
            super().__init__()
            self.clip = clip

        def forward(self, tokens):
            return self.clip.encode_text(tokens, normalize=True)

    class ImageEncoder(torch.nn.Module):
        def __init__(self, clip) -> None:
            super().__init__()
            self.clip = clip

        def forward(self, pixels):
            return self.clip.encode_image(pixels, normalize=True)

    directory.mkdir(parents=True, exist_ok=True)
    text_path, image_path = directory / "text.onnx", directory / "image.onnx"
    specs = [
        (TextEncoder(model), torch.zeros((1, 77), dtype=torch.long), "tokens", text_path),
        (ImageEncoder(model), torch.zeros((1, 3, 224, 224)), "pixels", image_path),
    ]
    for module, example, input_name, path in specs:
        if path.exists():
            continue
        torch.onnx.export(
            module.eval(),
            (example,),
            str(path),
            input_names=[input_name],
            output_names=["embedding"],
            dynamic_axes={input_name: {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    return text_path, image_path


def quantize_onnx_dynamic(source: Path, target: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(
            str(source),
            str(target),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
    return target


def convert_openvino(source: Path, target: Path) -> Path:
    import openvino as ov

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(ov.convert_model(str(source)), str(target), compress_to_fp16=False)
    return target


def quantize_openvino(source: Path, target: Path, calibration: list[Array]) -> Path:
    import nncf
    import openvino as ov

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        quantized = nncf.quantize(
            ov.Core().read_model(str(source)),
            nncf.Dataset(calibration),
            model_type=nncf.ModelType.TRANSFORMER,
            subset_size=len(calibration),
        )
        ov.save_model(quantized, str(target), compress_to_fp16=False)
    return target


def torch_encoders(model, threads: int) -> tuple[EncodeFn, EncodeFn]:
    import torch

    torch.set_num_threads(threads)

    def encode_text(tokens: Array) -> Array:
        with torch.inference_mode():
            return model.encode_text(torch.from_numpy(tokens), normalize=True).numpy()

    def encode_image(pixels: Array) -> Array:
        with torch.inference_mode():
            return model.encode_image(torch.from_numpy(pixels), normalize=True).numpy()

    return encode_text, encode_image


def onnx_encoder(path: Path, threads: int) -> EncodeFn:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    return lambda batch: _normalize(session.run(None, {input_name: batch})[0])


def openvino_encoder(path: Path, threads: int) -> EncodeFn:
    import openvino as ov

    compiled = ov.Core().compile_model(
        str(path),
        "CPU",
        {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"},
    )
    return lambda batch: _normalize(np.asarray(compiled(batch)[0]))


def measure_latency(encode: EncodeFn, samples: Array) -> tuple[float, float]:
    for index in range(LATENCY_WARMUP):
        encode(samples[index : index + 1])
    durations = []
    for index in range(min(LATENCY_SAMPLES, len(samples))):
        started = time.perf_counter()
        encode(samples[index : index + 1])
        durations.append((time.perf_counter() - started) * 1000)
    return latency_summary(durations)


def embed_all(encode: EncodeFn, inputs: Array) -> Array:
    """Encode one item at a time so that a fixed-batch export would fail loudly here."""
    vectors = np.concatenate([encode(inputs[i : i + 1]) for i in range(len(inputs))])
    if vectors.shape[-1] != CLIP_EMBEDDING_DIM:
        raise ValueError(f"unexpected embedding size {vectors.shape[-1]}")
    return vectors


def directory_size_mb(paths: list[Path]) -> float:
    total = 0
    for path in paths:
        total += path.stat().st_size
        for companion in (path.with_suffix(".bin"), Path(f"{path}.data")):
            if companion.exists():
                total += companion.stat().st_size
    return round(total / (1 << 20), 1)


def cpu_name() -> str:
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def evaluate_variant(
    name: str,
    encode_text: EncodeFn,
    encode_image: EncodeFn,
    artifacts: list[Path],
    tokens: Array,
    pixels: Array,
    sample: Sample,
    reference: tuple[Array, Array] | None,
    size_mb: float | None = None,
) -> tuple[VariantResult, tuple[Array, Array]]:
    print(f"[{name}] measuring", flush=True)
    text_p50, text_p95 = measure_latency(encode_text, tokens)
    image_p50, image_p95 = measure_latency(encode_image, pixels)
    text_vectors = embed_all(encode_text, tokens)
    image_vectors = embed_all(encode_image, pixels)
    scores = retrieval_metrics(text_vectors, image_vectors, sample.caption_targets)
    text_reference, image_reference = reference or (text_vectors, image_vectors)
    result = VariantResult(
        variant=name,
        size_mb=size_mb if size_mb is not None else directory_size_mb(artifacts),
        text_p50_ms=round(text_p50, 2),
        text_p95_ms=round(text_p95, 2),
        image_p50_ms=round(image_p50, 2),
        image_p95_ms=round(image_p95, 2),
        recall_at_1=round(scores["recall_at_1"], 4),
        recall_at_5=round(scores["recall_at_5"], 4),
        recall_at_10=round(scores["recall_at_10"], 4),
        mrr=round(scores["mrr"], 4),
        text_cosine_to_reference=round(mean_cosine(text_vectors, text_reference), 5),
        image_cosine_to_reference=round(mean_cosine(image_vectors, image_reference), 5),
    )
    print(json.dumps(asdict(result)), flush=True)
    return result, (text_vectors, image_vectors)


def render_markdown(payload: dict) -> str:
    environment = payload["environment"]
    lines = [
        f"# CLIP encoder runtimes on {environment['cpu']}",
        "",
        f"`{environment['model']}` / `{environment['pretrained']}`, "
        f"{environment['threads']} CPU threads, {environment['images']} COCO val2017 images, "
        f"{environment['queries']} caption queries. Latency covers one forward pass and "
        "excludes tokenization and image decoding.",
        "",
        "| Variant | Size (MB) | Text p50 (ms) | Text p95 (ms) | Image p50 (ms) | Image p95 (ms) "
        "| R@1 | R@5 | R@10 | MRR | Text cos | Image cos |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["results"]:
        lines.append(
            f"| {row['variant']} | {row['size_mb']} | {row['text_p50_ms']} | {row['text_p95_ms']} "
            f"| {row['image_p50_ms']} | {row['image_p95_ms']} | {row['recall_at_1']:.4f} "
            f"| {row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} | {row['mrr']:.4f} "
            f"| {row['text_cosine_to_reference']:.5f} | {row['image_cosine_to_reference']:.5f} |"
        )
    versions = ", ".join(f"{key} {value}" for key, value in environment["versions"].items())
    lines += ["", f"Library versions: {versions}.", ""]
    return "\n".join(lines)


def versions() -> dict[str, str]:
    import nncf
    import onnx
    import onnxruntime
    import open_clip
    import openvino
    import torch

    return {
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "openvino": openvino.__version__.split("-")[0],
        "nncf": nncf.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "benchmarks" / ".cache")
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--label", required=True, help="result file stem, e.g. apple-m5")
    arguments = parser.parse_args()

    sample = prepare_sample(arguments.cache, arguments.images, arguments.annotations)
    model, preprocess, tokenizer = _load_clip()
    tokens = tokenize(sample.captions, tokenizer)
    pixels = preprocess_images(sample.image_paths, preprocess)
    calibration_tokens = tokenize(sample.calibration_captions, tokenizer)
    calibration_pixels = preprocess_images(sample.calibration_paths, preprocess)

    models = arguments.cache / "models"
    text_onnx, image_onnx = export_onnx(model, models / "onnx-fp32")
    text_dynamic = quantize_onnx_dynamic(text_onnx, models / "onnx-int8" / "text.onnx")
    image_dynamic = quantize_onnx_dynamic(image_onnx, models / "onnx-int8" / "image.onnx")
    text_ov = convert_openvino(text_onnx, models / "openvino-fp32" / "text.xml")
    image_ov = convert_openvino(image_onnx, models / "openvino-fp32" / "image.xml")
    text_int8 = quantize_openvino(
        text_ov,
        models / "openvino-int8" / "text.xml",
        [calibration_tokens[i : i + 1] for i in range(len(calibration_tokens))],
    )
    image_int8 = quantize_openvino(
        image_ov,
        models / "openvino-int8" / "image.xml",
        [calibration_pixels[i : i + 1] for i in range(len(calibration_pixels))],
    )

    threads = arguments.threads
    torch_size = round(sum(p.numel() for p in model.parameters()) * 4 / (1 << 20), 1)
    results: list[VariantResult] = []
    reference = None
    variants: list[tuple[str, EncodeFn, EncodeFn, list[Path], float | None]] = [
        ("PyTorch FP32 (reference)", *torch_encoders(model, threads), [], torch_size),
        (
            "ONNX Runtime FP32",
            onnx_encoder(text_onnx, threads),
            onnx_encoder(image_onnx, threads),
            [text_onnx, image_onnx],
            None,
        ),
        (
            "ONNX Runtime INT8 (dynamic)",
            onnx_encoder(text_dynamic, threads),
            onnx_encoder(image_dynamic, threads),
            [text_dynamic, image_dynamic],
            None,
        ),
        (
            "OpenVINO FP32",
            openvino_encoder(text_ov, threads),
            openvino_encoder(image_ov, threads),
            [text_ov, image_ov],
            None,
        ),
        (
            "OpenVINO INT8 (NNCF)",
            openvino_encoder(text_int8, threads),
            openvino_encoder(image_int8, threads),
            [text_int8, image_int8],
            None,
        ),
    ]
    for name, encode_text, encode_image, artifacts, size_mb in variants:
        result, vectors = evaluate_variant(
            name, encode_text, encode_image, artifacts, tokens, pixels, sample, reference, size_mb
        )
        reference = reference or vectors
        results.append(result)

    payload = {
        "environment": {
            "cpu": cpu_name(),
            "machine": platform.machine(),
            "system": platform.system(),
            "threads": threads,
            "images": len(sample.image_paths),
            "queries": len(sample.captions),
            "calibration_images": len(sample.calibration_paths),
            "seed": SEED,
            "model": CLIP_MODEL_NAME,
            "pretrained": CLIP_PRETRAINED,
            "versions": versions(),
        },
        "results": [asdict(result) for result in results],
    }
    output = REPO_ROOT / "benchmarks" / "encoder_export" / "results"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{arguments.label}.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (output / f"{arguments.label}.md").write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))


if __name__ == "__main__":
    main()
