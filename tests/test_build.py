"""Commit 3.4b acceptance tests: build_file in dhchess/dataset/build.py."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import zstandard

from dhchess.dataset.build import SCHEMA, build_file, output_path, split_for
from dhchess.dataset.filters import FilterConfig
from dhchess.dataset.pgn_reader import open_pgn
from dhchess.dataset.positions import SamplingConfig, iter_game_positions

FIXTURE = Path(__file__).parent / "fixtures" / "atomic_sample.pgn"
STRICT = FilterConfig(
    min_elo=1800, min_base_seconds=180, allowed_terminations=frozenset({"Normal"})
)
DEFAULT = SamplingConfig(skip_plies=8, positions_per_game=8, skip_king_danger=True)


def zst_fixture(tmp_path: Path) -> Path:
    target = tmp_path / "lichess_db_atomic_rated_2099-01.pgn.zst"
    target.write_bytes(zstandard.ZstdCompressor().compress(FIXTURE.read_bytes()))
    return target


def test_build_file_writes_every_record(tmp_path: Path) -> None:
    source = zst_fixture(tmp_path)
    stats = build_file(source, tmp_path / "out", STRICT, DEFAULT)

    with open_pgn(FIXTURE) as handle:
        games = iter_game_positions(handle, STRICT, DEFAULT)
        expected = [r for game in games if game for r in game]

    table = pq.read_table(output_path(source, tmp_path / "out"))
    assert table.schema.equals(SCHEMA, check_metadata=False)
    assert table.num_rows == len(expected) == stats.positions
    assert stats.games_total == 9
    assert stats.games_kept == 4
    rows = table.to_pylist()
    assert [(r["game_id"], r["ply"], r["fen"]) for r in rows] == [
        (r.game_id, r.ply, r.fen) for r in expected
    ]
    assert all(r["split"] == split_for(r["game_id"]) for r in rows)


def test_no_game_is_in_both_splits(tmp_path: Path) -> None:
    source = zst_fixture(tmp_path)
    build_file(source, tmp_path, STRICT, DEFAULT)
    rows = pq.read_table(output_path(source, tmp_path)).to_pylist()
    splits_per_game: dict[str, set[str]] = {}
    for row in rows:
        splits_per_game.setdefault(row["game_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in splits_per_game.values())


def test_limit_games(tmp_path: Path) -> None:
    stats = build_file(zst_fixture(tmp_path), tmp_path, STRICT, DEFAULT, limit_games=3)
    assert stats.games_total == 3
    assert stats.games_kept == 1


def test_eval_column_keeps_missing_values_as_null(tmp_path: Path) -> None:
    source = zst_fixture(tmp_path)
    build_file(source, tmp_path, STRICT, DEFAULT)
    table = pq.read_table(output_path(source, tmp_path))
    evals = table.column("eval_cp").to_pylist()
    assert None in evals  # the drawn game has no [%eval] comments
    assert any(v is not None for v in evals)
