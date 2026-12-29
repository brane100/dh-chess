"""Build the training set: uv run python -m dhchess.dataset.build"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow as pa

SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("ply", pa.int16()),
        ("fen", pa.string()),
        ("label", pa.float32()),
        ("white_elo", pa.int16()),
        ("black_elo", pa.int16()),
        ("eval_cp", pa.int32()),
        ("split", pa.string()),
    ]
)


def split_for(game_id: str, val_fraction: float = 0.1) -> str:
    digest = hashlib.sha256(game_id.encode()).hexdigest()
    number = int(digest, 16)
    return "val" if (number % 10_000) < val_fraction * 10_000 else "train"


def output_path(pgn_path: Path, out_dir: Path) -> Path:
    path_name = pgn_path.name.removesuffix(".zst").removesuffix(".pgn")
    return out_dir / f"{path_name}.parquet"
