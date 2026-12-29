"""Commit 3.3b acceptance tests: dhchess/dataset/positions.py.

Expected values are computed independently with python-chess's own GameNode API,
so these tests don't care how you implement the visitor.
"""

from __future__ import annotations

import io
from pathlib import Path

import chess
import chess.pgn
import chess.variant

from dhchess.board import king_in_danger
from dhchess.dataset.filters import FilterConfig
from dhchess.dataset.pgn_reader import game_id_from_site, open_pgn
from dhchess.dataset.positions import (
    MATE_EVAL_CP,
    PositionRecord,
    SamplingConfig,
    iter_game_positions,
    label_for,
)

FIXTURE = Path(__file__).parent / "fixtures" / "atomic_sample.pgn"
STRICT = FilterConfig(
    min_elo=1800, min_base_seconds=180, allowed_terminations=frozenset({"Normal"})
)
DEFAULT = SamplingConfig(skip_plies=8, positions_per_game=8, skip_king_danger=True)
KEPT = ["gameA001", "gameE005", "gameG007", "gameH008"]


def run(filters: FilterConfig = STRICT, sampling: SamplingConfig = DEFAULT):
    with open_pgn(FIXTURE) as handle:
        return list(iter_game_positions(handle, filters, sampling))


def kept_records(sampling: SamplingConfig = DEFAULT) -> list[PositionRecord]:
    return [r for game in run(sampling=sampling) if game for r in game]


def reference_games() -> dict[str, chess.pgn.Game]:
    games, text = {}, io.StringIO(FIXTURE.read_text(encoding="utf-8"))
    while (game := chess.pgn.read_game(text)) is not None:
        games[game_id_from_site(game.headers["Site"])] = game
    return games


def test_one_item_per_game_and_none_for_filtered_games() -> None:
    games = run()
    assert len(games) == 9
    kept_ids = [game[0].game_id if game else None for game in games if game is not None]
    assert [g is None for g in games] == [False, True, True, True, False, True, False, False, True]
    assert games[6] == []  # gameG007 is only 5 plies long: nothing to sample
    assert [gid for gid in kept_ids if gid] == ["gameA001", "gameE005", "gameH008"]


def test_sampling_limits() -> None:
    by_game: dict[str, list[PositionRecord]] = {}
    for record in kept_records():
        by_game.setdefault(record.game_id, []).append(record)
    for records in by_game.values():
        plies = [r.ply for r in records]
        assert len(records) <= DEFAULT.positions_per_game
        assert min(plies) >= DEFAULT.skip_plies
        assert len(set(plies)) == len(plies)
        assert plies == sorted(plies)


def test_records_match_the_real_game() -> None:
    games = reference_games()
    for record in kept_records():
        game = games[record.game_id]
        board = game.board()
        for move in list(game.mainline_moves())[: record.ply]:
            board.push(move)
        assert record.fen == board.fen()
        assert isinstance(board, chess.variant.AtomicBoard)
        assert not king_in_danger(board)  # skip_king_danger=True
        assert record.label == label_for(game.headers["Result"], board.turn)
        assert record.white_elo == int(game.headers["WhiteElo"])
        assert record.black_elo == int(game.headers["BlackElo"])


def test_eval_belongs_to_the_recorded_position_from_side_to_move() -> None:
    games = reference_games()
    checked = 0
    for record in kept_records():
        node = games[record.game_id]
        for _ in range(record.ply):
            node = node.next()
        # node = position after `ply` moves; its comment holds the eval of this position.
        score = node.eval()
        if score is None:
            assert record.eval_cp is None
            continue
        turn = chess.WHITE if record.fen.split()[1] == "w" else chess.BLACK
        expected = score.pov(turn).score(mate_score=MATE_EVAL_CP)
        if score.is_mate():
            expected = MATE_EVAL_CP if expected > 0 else -MATE_EVAL_CP
        assert record.eval_cp == expected
        checked += 1
    assert checked >= 10


def test_draw_labels_are_half() -> None:
    draw = [r for r in kept_records() if r.game_id == "gameE005"]
    assert draw and all(r.label == 0.5 for r in draw)


def test_sampling_is_deterministic() -> None:
    assert kept_records() == kept_records()


def test_sampling_config_is_respected() -> None:
    few = SamplingConfig(skip_plies=8, positions_per_game=3, skip_king_danger=True)
    early = SamplingConfig(skip_plies=0, positions_per_game=200, skip_king_danger=False)
    assert all(
        sum(1 for r in kept_records(few) if r.game_id == gid) <= 3 for gid in KEPT
    )
    everything = kept_records(early)
    assert min(r.ply for r in everything) == 0
    # With no limits, every position before every move of the kept games is used.
    games = reference_games()
    expected = sum(len(list(games[gid].mainline_moves())) for gid in KEPT)
    assert len(everything) == expected
