"""Stage 1 on molab: copy text and vector columns of OpenVid-1M, then identify the vector space.

The source is 7.5 TB because every row stores its MP4 inline. This reads only the small columns
through Lance, writes parquet shards to a private Hugging Face dataset and can be re-run after a
session ends: finished shards are skipped. Row totals are checked at the end, so a partial copy
fails loudly instead of quietly training on less data.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SOURCE_URI = "hf://datasets/lance-format/openvid-lance/data/train.lance"
TARGET_REPO = "hoangcongly/openvid-features"
COLUMNS = [
    "video_path", "caption", "embedding", "seconds", "fps", "frame", "aesthetic_score",
    "motion_score", "temporal_consistency_score", "camera_motion",
]
FRAGMENTS_PER_SHARD = 25
PACKAGES = {
    "lance": "pylance", "pyarrow": "pyarrow", "huggingface_hub": "huggingface_hub", "av": "av",
    "torch": "torch", "open_clip": "open_clip_torch", "sentence_transformers": "sentence-transformers",
}
SHARD_NAME = re.compile(r"features/shard-(\d{5})-rows-(\d+)\.parquet$")


def ensure_packages() -> None:
    missing = [pip for module, pip in PACKAGES.items() if importlib.util.find_spec(module) is None]
    if not missing:
        return
    print("installing", missing, flush=True)
    commands = (["uv", "pip", "install", "--python", sys.executable], [sys.executable, "-m", "pip", "install"])
    for command in commands:
        try:
            if subprocess.run(command + missing, capture_output=True, text=True).returncode == 0:
                return
        except FileNotFoundError:
            continue
    raise RuntimeError(f"could not install {missing}")


class RetryStats:
    def __init__(self) -> None:
        self.retries = 0
        self.rate_limited = 0


def with_retry(call, label, stats, attempts=8, sleep=time.sleep):
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:
            text = str(error)
            if "401" in text or "403" in text or attempt == attempts - 1:
                raise
            stats.retries += 1
            stats.rate_limited += "429" in text or "RateLimited" in text
            delay = min(600, 15 * 2**attempt)
            print(f"retry {label} in {delay}s: {type(error).__name__}", flush=True)
            sleep(delay)


class HubStore:
    """Shards in a private Hugging Face dataset."""

    def __init__(self, repo: str, token: str) -> None:
        from huggingface_hub import HfApi

        self.api, self.repo = HfApi(token=token), repo
        self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)

    def names(self) -> list[str]:
        return self.api.list_repo_files(self.repo, repo_type="dataset")

    def put(self, local: Path, name: str) -> None:
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=name, repo_id=self.repo, repo_type="dataset")

    def get_text(self, name: str) -> str:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.repo, name, repo_type="dataset", token=self.api.token)
        return Path(path).read_text(encoding="utf-8")


def plan_shards(fragment_ids: list[int], size: int = FRAGMENTS_PER_SHARD) -> list[list[int]]:
    ordered = sorted(fragment_ids)
    return [ordered[start:start + size] for start in range(0, len(ordered), size)]


def finished_shards(names: list[str]) -> dict[int, int]:
    found = {}
    for name in names:
        match = SHARD_NAME.search(name)
        if match:
            found[int(match.group(1))] = int(match.group(2))
    return found


def read_fragments(dataset, fragment_ids, label, stats):
    import pyarrow as pa

    tables = []
    for fragment_id in fragment_ids:
        fragment = dataset.get_fragment(fragment_id)
        tables.append(with_retry(lambda: fragment.to_table(columns=COLUMNS, with_row_id=True), f"{label}/f{fragment_id}", stats))
    return pa.concat_tables(tables)


def copy_shard(dataset, store, index, fragment_ids, stats) -> int:
    import pyarrow.parquet as pq

    table = read_fragments(dataset, fragment_ids, f"shard{index}", stats)
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / "shard.parquet"
        pq.write_table(table, local, compression="zstd")
        name = f"features/shard-{index:05d}-rows-{table.num_rows}.parquet"
        with_retry(lambda: store.put(local, name), f"upload{index}", stats)
    return table.num_rows


def extract(dataset, store, version, workers=4, stats=None) -> int:
    stats = stats or RetryStats()
    names = store.names()
    if "run.json" in names:
        pinned = json.loads(store.get_text("run.json"))["source_version"]
        if pinned != version:
            raise RuntimeError(f"existing shards use version {pinned}, opened version {version}")
    else:
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run.json"
            run.write_text(json.dumps({"source_uri": SOURCE_URI, "source_version": version, "columns": COLUMNS}), encoding="utf-8")
            store.put(run, "run.json")
    shards = plan_shards([fragment.fragment_id for fragment in dataset.get_fragments()])
    done = finished_shards(names)
    todo = [index for index in range(len(shards)) if index not in done]
    print(f"{len(shards)} shards, {len(done)} already done", flush=True)
    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(copy_shard, dataset, store, index, shards[index], stats): index for index in todo}
        for finished, future in enumerate(as_completed(futures), 1):
            done[futures[future]] = future.result()
            print(f"{finished}/{len(todo)} shard {futures[future]} {done[futures[future]]} rows {time.time() - started:.0f}s", flush=True)
    total, expected = sum(done.values()), dataset.count_rows()
    if total != expected:
        raise RuntimeError(f"copied {total} rows but the source has {expected}")
    print(f"copied {total} rows; retries={stats.retries} rate_limited={stats.rate_limited}", flush=True)
    return total


def representational_similarity(first, second) -> float:
    """Correlation of pairwise similarities; high only when two encoders see the data alike."""
    import numpy as np

    def upper(vectors):
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return (unit @ unit.T)[np.triu_indices(len(unit), 1)]

    return float(np.corrcoef(upper(first), upper(second))[0, 1])


def middle_frame(blob, frame_count):
    import av

    with av.open(blob) as container:
        latest = None
        for position, frame in enumerate(container.decode(video=0)):
            latest = frame
            if position >= frame_count // 2:
                break
    if latest is None:
        raise ValueError("no decodable frame")
    return latest.to_image().convert("RGB")


def load_probe_sample(dataset, count, seed=7):
    import numpy as np

    indices = np.random.default_rng(seed).choice(dataset.count_rows(), count, replace=False)
    indices = sorted(int(value) for value in indices)
    table = dataset.take(indices, columns=["embedding", "caption", "frame"])
    blobs = dataset.take_blobs("video_blob", indices=indices)
    vectors, captions, images, failures = [], [], [], 0
    for row, blob in enumerate(blobs):
        try:
            images.append(middle_frame(blob, int(table["frame"][row].as_py())))
        except Exception:
            failures += 1
            continue
        vectors.append(table["embedding"][row].values.to_numpy())
        captions.append(table["caption"][row].as_py())
    return np.stack(vectors).astype("float32"), captions, images, failures


def encode_images(name, pretrained, images, device):
    import numpy as np
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=device)
    output = []
    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch = torch.stack([preprocess(image) for image in images[start:start + 32]]).to(device)
            output.append(model.encode_image(batch).float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(output)


def encode_captions(name, captions, device):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device).encode(captions, batch_size=32, normalize_embeddings=True)


def probe_embedding_space(dataset, store, count=300):
    import numpy as np
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vectors, captions, images, failures = load_probe_sample(dataset, count)
    if len(images) < 200:
        raise RuntimeError(f"only {len(images)} clips decoded; the probe would be unreliable")
    candidates = {
        "image: ViT-H-14 laion2b": lambda: encode_images("ViT-H-14", "laion2b_s32b_b79k", images, device),
        "image: RN50 openai": lambda: encode_images("RN50", "openai", images, device),
        "image: PE-Core-L-14-336": lambda: encode_images("hf-hub:timm/PE-Core-L-14-336", None, images, device),
        "image: ViT-B-32 openai (control)": lambda: encode_images("ViT-B-32-quickgelu", "openai", images, device),
        "caption: BAAI/bge-m3": lambda: encode_captions("BAAI/bge-m3", captions, device),
    }
    report = {"clips": len(images), "decode_failures": failures, "candidates": {}}
    for name, encode in candidates.items():
        try:
            encoded = encode()
            entry = {"dimension": int(encoded.shape[1]), "rsa": round(representational_similarity(vectors, encoded), 4)}
            if encoded.shape[1] == vectors.shape[1]:
                unit = encoded / np.linalg.norm(encoded, axis=1, keepdims=True)
                entry["mean_cosine"] = round(float((unit * vectors).sum(1).mean()), 4)
        except Exception as error:
            entry = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        report["candidates"][name] = entry
        print(name, entry, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "embedding_probe.json"
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        store.put(path, "reports/embedding_probe.json")
    return report


def run_stage1(token: str) -> None:
    if not token.startswith("hf_"):
        print("Paste a Hugging Face token into the box above.")
        return
    ensure_packages()
    import lance
    import torch

    os.environ["HF_TOKEN"] = token
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT AVAILABLE", flush=True)
    options = {"hf_token": token}
    dataset = with_retry(lambda: lance.dataset(SOURCE_URI, storage_options=options), "open", RetryStats())
    store = HubStore(TARGET_REPO, token)
    extract(dataset, store, dataset.version)
    print("IDENTIFYING THE VECTOR SPACE", flush=True)
    print(json.dumps(probe_embedding_space(dataset, store), indent=1), flush=True)
    print("STAGE 1 DONE", flush=True)
