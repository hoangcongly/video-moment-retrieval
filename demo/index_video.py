"""Build a searchable keyframe index from any local video.

This is the smallest end-to-end path through the retrieval design: cut the video into
shots, sample frames, encode them with the same CLIP checkpoint as production, and
store vectors next to a metadata file that is asserted when the index is opened. It
needs ffmpeg and PyTorch, but no Milvus or Elasticsearch.

    python -m demo.index_video --download
    python -m demo.index_video --video path/to/video.mp4 --out demo/.cache/my_video
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED

DEMO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = DEMO_ROOT / ".cache" / "big_buck_bunny"
# Big Buck Bunny, (c) 2008 Blender Foundation, CC BY 3.0, www.bigbuckbunny.org
SAMPLE_VIDEO_URL = "https://archive.org/download/BigBuckBunny_328/BigBuckBunny_512kb.mp4"
SCENE_THRESHOLD = 0.3
SAMPLE_FPS = 1.0
BATCH_SIZE = 32
_PTS_PATTERN = re.compile(r"pts_time:([0-9.]+)")


def parse_showinfo_times(ffmpeg_log: str) -> list[float]:
    return [float(match) for match in _PTS_PATTERN.findall(ffmpeg_log)]


def assign_shots(frame_times: list[float], cut_times: list[float]) -> list[int]:
    """Map each frame time to the shot it falls in; a cut starts a new shot."""
    ordered_cuts = sorted(cut_times)
    return [bisect.bisect_right(ordered_cuts, time) for time in frame_times]


def _run_ffmpeg(arguments: list[str]) -> str:
    completed = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", *arguments],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{completed.stderr[-2000:]}")
    return completed.stderr


def detect_cuts(video: Path) -> list[float]:
    log = _run_ffmpeg(
        ["-i", str(video), "-vf", f"select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-f", "null", "-"]
    )
    return parse_showinfo_times(log)


def extract_frames(video: Path, directory: Path) -> list[float]:
    directory.mkdir(parents=True, exist_ok=True)
    log = _run_ffmpeg(
        [
            "-i",
            str(video),
            "-vf",
            f"fps={SAMPLE_FPS},showinfo",
            "-q:v",
            "3",
            str(directory / "frame_%06d.jpg"),
        ]
    )
    return parse_showinfo_times(log)


def encode_frames(paths: list[Path]) -> np.ndarray:
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )
    model.eval()
    batches = []
    for start in range(0, len(paths), BATCH_SIZE):
        pixels = []
        for path in paths[start : start + BATCH_SIZE]:
            with Image.open(path) as image:
                pixels.append(preprocess(image.convert("RGB")))
        with torch.inference_mode():
            batches.append(model.encode_image(torch.stack(pixels), normalize=True).numpy())
    return np.concatenate(batches).astype(np.float32)


def build_index(video: Path, output: Path) -> Path:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required: https://ffmpeg.org/download.html")
    frames_dir = output / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    output.mkdir(parents=True, exist_ok=True)

    cut_times = detect_cuts(video)
    frame_times = extract_frames(video, frames_dir)
    paths = sorted(frames_dir.glob("frame_*.jpg"))
    if len(paths) != len(frame_times):
        raise RuntimeError(f"{len(paths)} images but {len(frame_times)} timestamps")

    vectors = encode_frames(paths)
    table = pd.DataFrame(
        {
            "frame_id": range(len(paths)),
            "shot_id": assign_shots(frame_times, cut_times),
            "time_s": frame_times,
            "path": [path.name for path in paths],
        }
    )
    np.save(output / "embeddings.npy", vectors)
    table.to_parquet(output / "frames.parquet", index=False)
    meta = {
        "model": CLIP_MODEL_NAME,
        "pretrained": CLIP_PRETRAINED,
        "dimension": CLIP_EMBEDDING_DIM,
        "normalized": True,
        "rows": len(table),
        "shots": int(table.shot_id.nunique()),
        "source": video.name,
    }
    (output / "index.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return output


def download_sample(target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading sample video to {target}")
        urllib.request.urlretrieve(SAMPLE_VIDEO_URL, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--download", action="store_true", help="use the CC BY sample film")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    video = arguments.video or download_sample(DEMO_ROOT / ".cache" / "big_buck_bunny.mp4")
    output = build_index(video, arguments.out)
    meta = json.loads((output / "index.meta.json").read_text(encoding="utf-8"))
    print(f"Indexed {meta['rows']} frames across {meta['shots']} shots into {output}")


if __name__ == "__main__":
    main()
