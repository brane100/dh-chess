"""Commit 3.4a acceptance tests: the small helpers in dhchess/dataset/build.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa

from dhchess.dataset.build import SCHEMA, output_path, split_for

EXPECTED_SCHEMA = pa.schema(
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


def test_split_values_and_determinism() -> None:
    assert split_for("abc123") in {"train", "val"}
    assert split_for("abc123") == split_for("abc123")
    assert all(split_for(f"g{i}", val_fraction=0.0) == "train" for i in range(500))
    assert all(split_for(f"g{i}", val_fraction=1.0) == "val" for i in range(500))


def test_split_fraction_is_roughly_right() -> None:
    share = sum(split_for(f"game{i:06d}") == "val" for i in range(20_000)) / 20_000
    assert 0.09 <= share <= 0.11


def test_split_is_stable_across_processes() -> None:
    """Python's built-in hash() of a str changes per process: don't use it."""
    code = (
        "from dhchess.dataset.build import split_for;"
        "print(''.join(split_for(f'g{i}')[0] for i in range(200)))"
    )
    outputs = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                text=True, check=True)
        outputs.add(result.stdout.strip())
    assert len(outputs) == 1


def test_schema_constant() -> None:
    assert SCHEMA == EXPECTED_SCHEMA


def test_output_path_naming(tmp_path: Path) -> None:
    source = Path("datasets/lichess_db_atomic_rated_2026-11.pgn.zst")
    assert output_path(source, tmp_path) == tmp_path / "lichess_db_atomic_rated_2026-11.parquet"
    assert output_path(Path("x/sample.pgn"), tmp_path) == tmp_path / "sample.parquet"
