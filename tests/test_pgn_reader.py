"""Commit 1 acceptance tests: dhchess/dataset/pgn_reader.py."""
from __future__ import annotations

from pathlib import Path

import zstandard

from dhchess.dataset.pgn_reader import game_id_from_site, iter_headers, open_pgn

FIXTURE = Path(__file__).parent / "fixtures" / "atomic_sample.pgn"
EXPECTED_IDS = [f"game{letter}00{n}" for n, letter in enumerate("ABCDEFGHI", start=1)]


def _write_zst(source: Path, target: Path) -> Path:
    target.write_bytes(zstandard.ZstdCompressor(level=3).compress(source.read_bytes()))
    return target


def test_open_pgn_reads_plain_text() -> None:
    with open_pgn(FIXTURE) as handle:
        first_line = handle.readline()
    assert first_line.startswith('[Event "Rated Atomic game"]')


def test_open_pgn_zst_matches_plain(tmp_path: Path) -> None:
    compressed = _write_zst(FIXTURE, tmp_path / "sample.pgn.zst")
    with open_pgn(FIXTURE) as plain, open_pgn(compressed) as zst:
        assert zst.read() == plain.read()


def test_open_pgn_accepts_str_paths() -> None:
    with open_pgn(str(FIXTURE)) as handle:
        assert handle.read(6) == "[Event"


def test_iter_headers_yields_every_game_in_order() -> None:
    with open_pgn(FIXTURE) as handle:
        headers = list(iter_headers(handle))
    assert [game_id_from_site(h["Site"]) for h in headers] == EXPECTED_IDS
    assert all(h["Variant"] == "Atomic" for h in headers)


def test_iter_headers_works_on_compressed_files(tmp_path: Path) -> None:
    compressed = _write_zst(FIXTURE, tmp_path / "sample.pgn.zst")
    with open_pgn(compressed) as handle:
        assert sum(1 for _ in iter_headers(handle)) == 9


def test_game_id_from_site_handles_both_lichess_url_forms() -> None:
    assert game_id_from_site("https://lichess.org/6Ujxsp87") == "6Ujxsp87"
    assert game_id_from_site("https://lichess.org/game/6Ujxsp87") == "6Ujxsp87"
    assert game_id_from_site("https://lichess.org/6Ujxsp87/") == "6Ujxsp87"
