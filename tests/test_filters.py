"""Commit 2 acceptance tests: dhchess/dataset/filters.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from dhchess.dataset.filters import FilterConfig, parse_base_seconds, parse_elo, passes_filter
from dhchess.dataset.pgn_reader import game_id_from_site, iter_headers, open_pgn

FIXTURE = Path(__file__).parent / "fixtures" / "atomic_sample.pgn"
STRICT = FilterConfig(
    min_elo=1800, min_base_seconds=180, allowed_terminations=frozenset({"Normal"})
)

GOOD = {
    "Variant": "Atomic",
    "Result": "1-0",
    "Termination": "Normal",
    "TimeControl": "180+0",
    "WhiteElo": "1900",
    "BlackElo": "1850",
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [("180+0", 180), ("600+5", 600), ("60+1", 60), ("-", None), ("", None), (None, None),
     ("abc+1", None)],
)
def test_parse_base_seconds(value: str | None, expected: int | None) -> None:
    assert parse_base_seconds(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"), [("1703", 1703), ("?", None), ("", None), (None, None)]
)
def test_parse_elo(value: str | None, expected: int | None) -> None:
    assert parse_elo(value) == expected


def test_good_game_passes() -> None:
    assert passes_filter(GOOD, STRICT)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Variant", "Antichess"),         # wrong game
        ("Result", "*"),                  # unfinished: no label
        ("Termination", "Time forfeit"),  # final position says little about the result
        ("Termination", "Abandoned"),
        ("TimeControl", "60+0"),          # bullet: too noisy
        ("TimeControl", "-"),             # correspondence / unknown
        ("WhiteElo", "1500"),             # the weaker player decides
        ("BlackElo", "?"),                # unrated / missing
    ],
)
def test_each_rule_rejects(field: str, value: str) -> None:
    assert not passes_filter({**GOOD, field: value}, STRICT)


def test_missing_header_rejects() -> None:
    incomplete = dict(GOOD)
    del incomplete["WhiteElo"]
    assert not passes_filter(incomplete, STRICT)


def test_thresholds_are_inclusive_and_configurable() -> None:
    edge = {**GOOD, "WhiteElo": "1800", "BlackElo": "1800", "TimeControl": "180+0"}
    assert passes_filter(edge, STRICT)
    assert not passes_filter(edge, FilterConfig(min_elo=1801))
    loose = FilterConfig(min_elo=1400, min_base_seconds=60,
                         allowed_terminations=frozenset({"Normal", "Time forfeit"}))
    assert passes_filter({**GOOD, "WhiteElo": "1500", "Termination": "Time forfeit"}, loose)


def test_fixture_games_kept_by_strict_filter() -> None:
    with open_pgn(FIXTURE) as handle:
        headers = list(iter_headers(handle))
    kept = [game_id_from_site(h["Site"]) for h in headers if passes_filter(h, STRICT)]
    assert kept == ["gameA001", "gameE005", "gameG007", "gameH008"]
