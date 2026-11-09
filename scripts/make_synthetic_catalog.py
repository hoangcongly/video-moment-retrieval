"""Generate a small synthetic catalog with the same schema as the contest data.

The contest videos and their derived tables cannot be redistributed. The code that
validates, allocates and exports submissions still has to be tested, so this script
writes schema-faithful parquet files containing invented videos. No value in them
comes from the contest dataset.

    python -m scripts.make_synthetic_catalog
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data" / "derived"
VIDEO_GROUPS = ("L21", "L22")
VIDEO_COUNT = 12
FPS = 30
FRAMES_PER_VIDEO = 6000
KEYFRAME_STEP = 30
SHOT_LENGTH = 240
CONFIG_HASH = "synthetic000"


def video_ids() -> list[str]:
    return [
        f"{group}_V{index:03d}" for group in VIDEO_GROUPS for index in range(1, VIDEO_COUNT + 1)
    ]


def video_info() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "video_id": video,
            "fps_num": FPS,
            "fps_den": 1,
            "nb_frames_decoded": FRAMES_PER_VIDEO,
            "path": f"data/raw/videos/synthetic/{video}.mp4",
            "duration_sec": FRAMES_PER_VIDEO / FPS,
            "has_audio": True,
            "is_vfr": False,
            "n_frames": FRAMES_PER_VIDEO,
        }
        for video in video_ids()
    )


def frame_map() -> pd.DataFrame:
    rows = []
    for video in video_ids():
        for ordinal, frame in enumerate(range(0, FRAMES_PER_VIDEO, KEYFRAME_STEP), start=1):
            rows.append(
                {
                    "video_id": video,
                    "btc_ordinal": ordinal,
                    "frame_idx": frame,
                    "pts_time": frame / FPS,
                    "fps": float(FPS),
                    "kf_id": f"{video}#k{ordinal:04d}",
                    "btc_kf_ordinal": ordinal,
                    "frame_idx_corrected": frame,
                }
            )
    return pd.DataFrame(rows)


def shots() -> pd.DataFrame:
    rows = []
    for video in video_ids():
        for sequence, start in enumerate(range(0, FRAMES_PER_VIDEO, SHOT_LENGTH)):
            end = min(start + SHOT_LENGTH, FRAMES_PER_VIDEO) - 1
            ordinal = start // KEYFRAME_STEP + 1
            rows.append(
                {
                    "shot_id": f"{video}#s{sequence:04d}",
                    "video_id": video,
                    "shot_seq": sequence,
                    "start_frame": start,
                    "end_frame": end,
                    "n_frames": end - start + 1,
                    "duration_s": (end - start + 1) / FPS,
                    "is_force_split": False,
                    "n_raw_shots_merged": 1,
                    "detector_confidence": 40.0,
                    "detector": "synthetic",
                    "config_hash": CONFIG_HASH,
                    "split_reason": "detector",
                    "rep_kf_id": f"{video}#k{ordinal:04d}",
                    "rep_source": "synthetic",
                    "rep_offset": 0.0,
                    "keyframes_config_hash": CONFIG_HASH,
                }
            )
    table = pd.DataFrame(rows)
    return table.astype({"shot_seq": "int32", "n_frames": "int32", "n_raw_shots_merged": "int32"})


def keyframes() -> pd.DataFrame:
    rows = []
    for video in video_ids():
        for frame in range(0, FRAMES_PER_VIDEO, KEYFRAME_STEP):
            sequence = frame // SHOT_LENGTH
            rows.append(
                {
                    "kf_id": f"{video}_{frame:07d}",
                    "video_id": video,
                    "shot_id": f"{video}#s{sequence:04d}",
                    "frame_idx": frame,
                    "path": f"keyframes/{video}/f{frame:07d}.jpg",
                    "row_id": len(rows),
                }
            )
    return pd.DataFrame(rows)


def write_table(table: pd.DataFrame, directory: Path, stem: str) -> None:
    path = directory / f"{stem}.parquet"
    table.to_parquet(path, index=False)
    meta = {
        "file_name": path.name,
        "row_count": int(len(table)),
        "columns": list(table.columns),
        "dtypes": {column: str(dtype) for column, dtype in table.dtypes.items()},
        "synthetic": True,
    }
    Path(f"{path}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def build(directory: Path = DEFAULT_OUTPUT) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    builders = {
        "video_info": video_info,
        "frame_map": frame_map,
        "shots": shots,
        "keyframes": keyframes,
    }
    for stem, builder in builders.items():
        write_table(builder(), directory, stem)
    return directory


if __name__ == "__main__":
    print(f"Synthetic catalog written to {build()}")
