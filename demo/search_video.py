"""Search an index built by ``demo.index_video`` and render the moments it finds.

Each description is one anchor. Pass several paraphrases of the same moment: they are
encoded separately, which keeps each one under CLIP's 77-token limit, then merged with
reciprocal rank fusion. Do not pass different moments, because fusion would reward
shots that vaguely match all of them (see docs/postmortem-round1.md). Frames collapse
into shots so that one long scene cannot fill the whole result list.

    python -m demo.search_video "a giant rabbit in a meadow" "a big bunny standing on grass"
    python -m demo.search_video "a squirrel holding a nut" --sheet result.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from data.config.clip_model import CLIP_EMBEDDING_DIM, CLIP_MODEL_NAME, CLIP_PRETRAINED
from data.config.search_weights import RRF_K
from demo.index_video import DEFAULT_OUTPUT

CANDIDATES_PER_ANCHOR = 200
THUMB_WIDTH = 256
THUMB_HEIGHT = 144
LABEL_HEIGHT = 22
SHEET_COLUMNS = 5


@dataclass(frozen=True)
class Moment:
    rank: int
    frame_id: int
    shot_id: int
    time_s: float
    score: float
    path: str


def load_index(directory: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Open an index, refusing one that was built for a different vector space."""
    meta_path = directory / "index.meta.json"
    if not meta_path.exists():
        raise SystemExit(f"No index at {directory}. Run: python -m demo.index_video --download")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = {
        "model": CLIP_MODEL_NAME,
        "pretrained": CLIP_PRETRAINED,
        "dimension": CLIP_EMBEDDING_DIM,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"index {key}={meta.get(key)!r}, this build expects {value!r}")
    vectors = np.load(directory / "embeddings.npy")
    table = pd.read_parquet(directory / "frames.parquet")
    if len(vectors) != len(table) or len(table) != meta["rows"]:
        raise ValueError("index files disagree on row count")
    return vectors, table


def fuse_anchors(anchors: np.ndarray, vectors: np.ndarray, limit: int) -> dict[int, float]:
    """Weighted-free reciprocal rank fusion across one ranked list per anchor."""
    fused: dict[int, float] = {}
    for scores in anchors @ vectors.T:
        depth = min(limit, len(scores))
        for position, frame in enumerate(np.argsort(-scores, kind="stable")[:depth], start=1):
            fused[int(frame)] = fused.get(int(frame), 0.0) + 1.0 / (RRF_K + position)
    return fused


def collapse_to_shots(fused: dict[int, float], table: pd.DataFrame, top_k: int) -> list[Moment]:
    best_in_shot: dict[int, tuple[float, int]] = {}
    shots = table.shot_id.to_numpy()
    for frame, score in fused.items():
        shot = int(shots[frame])
        if shot not in best_in_shot or score > best_in_shot[shot][0]:
            best_in_shot[shot] = (score, frame)
    ordered = sorted(best_in_shot.values(), key=lambda item: (-item[0], item[1]))[:top_k]
    moments = []
    for rank, (score, frame) in enumerate(ordered, start=1):
        row = table.iloc[frame]
        moments.append(
            Moment(rank, frame, int(row.shot_id), float(row.time_s), round(score, 4), str(row.path))
        )
    return moments


def encode_anchors(descriptions: list[str]) -> np.ndarray:
    import open_clip
    import torch

    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    with torch.inference_mode():
        return model.encode_text(tokenizer(descriptions), normalize=True).numpy()


def format_time(seconds: float) -> str:
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes:02d}:{remainder:02d}"


def render_sheet(moments: list[Moment], frames_dir: Path, target: Path) -> Path:
    rows = (len(moments) + SHEET_COLUMNS - 1) // SHEET_COLUMNS
    cell_height = THUMB_HEIGHT + LABEL_HEIGHT
    sheet = Image.new("RGB", (THUMB_WIDTH * SHEET_COLUMNS, cell_height * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for index, moment in enumerate(moments):
        x = (index % SHEET_COLUMNS) * THUMB_WIDTH
        y = (index // SHEET_COLUMNS) * cell_height
        with Image.open(frames_dir / moment.path) as frame:
            sheet.paste(frame.convert("RGB").resize((THUMB_WIDTH, THUMB_HEIGHT)), (x, y))
        draw.text(
            (x + 6, y + THUMB_HEIGHT + 5),
            f"#{moment.rank}  {format_time(moment.time_s)}  shot {moment.shot_id}",
            fill="black",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("descriptions", nargs="+", help="one or more English paraphrases of the moment")
    parser.add_argument("--index", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--sheet", type=Path, help="write a contact sheet of the results")
    arguments = parser.parse_args()

    vectors, table = load_index(arguments.index)
    fused = fuse_anchors(encode_anchors(arguments.descriptions), vectors, CANDIDATES_PER_ANCHOR)
    moments = collapse_to_shots(fused, table, arguments.top)
    for moment in moments:
        print(
            f"{moment.rank:>2}. {format_time(moment.time_s)}  "
            f"shot {moment.shot_id:<4} score {moment.score:.4f}  {moment.path}"
        )
    if arguments.sheet:
        print(f"Contact sheet: {render_sheet(moments, arguments.index / 'frames', arguments.sheet)}")


if __name__ == "__main__":
    main()
