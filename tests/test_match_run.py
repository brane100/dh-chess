"""Phase 2.3 acceptance tests: scoring a match, paired openings and the CLI."""

from __future__ import annotations

import io
from pathlib import Path

import chess
import chess.pgn
import pytest

from dhchess.engine import Engine, SearchLimits
from dhchess.eval.material import MaterialEvaluator
from dhchess.match import (
    EnginePlayer,
    GameRecord,
    MatchResult,
    RandomPlayer,
    main,
    run_match,
    tally,
)
from dhchess.stats import match_stats


def rec(white: str, black: str, result: str) -> GameRecord:
    return GameRecord(white, black, result, "test", [], [])


def uci(moves: list[chess.Move]) -> list[str]:
    return [m.uci() for m in moves]


# ---------------------------------------------------------------- tally


def test_tally_counts_from_the_named_players_view() -> None:
    records = [
        rec("a", "b", "1-0"),  # a wins as White
        rec("b", "a", "0-1"),  # a wins as Black
        rec("a", "b", "0-1"),  # a loses as White
        rec("b", "a", "1-0"),  # a loses as Black
        rec("b", "a", "1/2-1/2"),
        rec("a", "b", "1-0"),
    ]
    assert tally(records, "a") == (3, 1, 2)
    assert tally(records, "b") == (2, 1, 3)
    assert tally([], "a") == (0, 0, 0)


def test_tally_rejects_a_stranger() -> None:
    with pytest.raises(ValueError):
        tally([rec("a", "b", "1-0")], "c")


def test_match_result_stats() -> None:
    result = MatchResult("a", "b", [rec("a", "b", "1-0"), rec("b", "a", "1/2-1/2")])
    assert (result.player_a, result.player_b) == ("a", "b")
    assert result.stats() == match_stats(1, 1, 0)
    assert MatchResult("a", "b").records == []


# ---------------------------------------------------------------- run_match


def randoms() -> tuple[RandomPlayer, RandomPlayer]:
    return RandomPlayer(seed=1, name="a"), RandomPlayer(seed=2, name="b")


@pytest.mark.parametrize("games", [0, 1, 3, 7])
def test_run_match_needs_an_even_number_of_games(games: int) -> None:
    with pytest.raises(ValueError):
        run_match(*randoms(), games=games)


def test_run_match_needs_distinct_names() -> None:
    with pytest.raises(ValueError):
        run_match(RandomPlayer(1, "x"), RandomPlayer(2, "x"), games=2)


def test_run_match_pairs_openings_and_alternates_colors() -> None:
    a, b = randoms()
    result = run_match(a, b, games=8, seed=11, max_plies=30)
    records = result.records
    assert isinstance(result, MatchResult)
    assert (result.player_a, result.player_b) == ("a", "b")
    assert len(records) == 8
    for i, record in enumerate(records):
        expected = ("a", "b") if i % 2 == 0 else ("b", "a")
        assert (record.white, record.black) == expected
        assert len(record.opening) == 4
        assert uci(record.moves[:4]) == uci(record.opening)
    for pair in range(4):
        assert uci(records[2 * pair].opening) == uci(records[2 * pair + 1].opening)
    openings = {tuple(uci(r.opening)) for r in records}
    assert len(openings) == 4  # a new opening for every pair


def test_run_match_openings_depend_only_on_seed() -> None:
    first = run_match(*randoms(), games=6, seed=5, max_plies=20)
    second = run_match(*randoms(), games=6, seed=5, max_plies=20)
    other = run_match(*randoms(), games=6, seed=6, max_plies=20)
    assert [uci(r.opening) for r in first.records] == [uci(r.opening) for r in second.records]
    assert [uci(r.opening) for r in first.records] != [uci(r.opening) for r in other.records]


def test_run_match_opening_plies_and_max_plies() -> None:
    result = run_match(*randoms(), games=4, seed=1, opening_plies=2, max_plies=12)
    for record in result.records:
        assert len(record.opening) == 2
        assert record.plies <= 12


def test_run_match_reports_every_game_in_order() -> None:
    seen: list[tuple[int, GameRecord]] = []
    result = run_match(
        *randoms(), games=4, seed=3, max_plies=20, on_game=lambda i, r: seen.append((i, r))
    )
    assert [i for i, _ in seen] == [1, 2, 3, 4]
    assert [r for _, r in seen] == result.records


def test_engine_beats_random_mover() -> None:
    """Sanity check: a depth-2 search must never lose or draw against random moves."""
    engine = EnginePlayer(Engine(MaterialEvaluator()), SearchLimits(depth=2))
    result = run_match(engine, RandomPlayer(seed=9), games=4, seed=2)
    assert result.stats().wins == 4, [(r.result, r.termination, r.plies) for r in result.records]


# ---------------------------------------------------------------- CLI


def test_cli_runs_a_match_and_writes_pgn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pgn_path = tmp_path / "out" / "match.pgn"  # parent folder doesn't exist yet
    main(
        ["--a", "material", "--b", "random", "--games", "2", "--depth", "2", "--pgn", str(pgn_path)]
    )
    out = capsys.readouterr().out
    assert "+2 =0 -0" in out
    assert "Elo" in out
    text = pgn_path.read_text(encoding="utf-8")
    handle = io.StringIO(text)
    games = []
    while (game := chess.pgn.read_game(handle)) is not None:
        games.append(game)
    assert len(games) == 2
    assert {g.headers["White"] for g in games} == {"material", "random"}
    assert all(g.headers["Variant"] == "Atomic" for g in games)


def test_cli_same_evaluator_on_both_sides(capsys: pytest.CaptureFixture[str]) -> None:
    main(
        ["--a", "material", "--b", "material", "--games", "2", "--depth", "1", "--max-plies", "20"]
    )
    assert "games" in capsys.readouterr().out


def test_cli_rejects_unknown_player() -> None:
    with pytest.raises(SystemExit):
        main(["--a", "stockfish", "--b", "random", "--games", "2", "--depth", "1"])
