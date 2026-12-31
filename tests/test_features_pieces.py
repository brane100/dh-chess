"""Commit 4.1 acceptance tests: piece_counts and king_features."""

from __future__ import annotations

import chess
import pytest

from dhchess.board import new_board
from dhchess.features import king_features, piece_counts

DEMO = "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 4"
ENDGAME = "8/2k5/8/3q4/8/8/PP4R1/K7 b - - 3 40"


@pytest.mark.parametrize(
    ("fen", "color", "expected"),
    [
        (chess.STARTING_FEN, chess.WHITE, [8, 2, 2, 2, 1]),
        (chess.STARTING_FEN, chess.BLACK, [8, 2, 2, 2, 1]),
        (ENDGAME, chess.WHITE, [2, 0, 0, 1, 0]),
        (ENDGAME, chess.BLACK, [0, 0, 0, 0, 1]),
    ],
)
def test_piece_counts(fen: str, color: bool, expected: list[int]) -> None:
    assert piece_counts(new_board(fen), color) == expected


@pytest.mark.parametrize(
    ("fen", "color", "expected"),
    [
        (chess.STARTING_FEN, chess.WHITE, [5, 0, 1, 1, 0, 4]),
        (chess.STARTING_FEN, chess.BLACK, [5, 0, 1, 1, 0, 4]),
        (ENDGAME, chess.WHITE, [2, 1, 0, 0, 0, 0]),
        (ENDGAME, chess.BLACK, [0, 0, 0, 0, 1, 2]),
    ],
)
def test_king_features(fen: str, color: bool, expected: list[int]) -> None:
    assert king_features(new_board(fen), color) == expected


def test_exposed_piece_is_counted() -> None:
    # The black queen on h4 attacks the pawn on f2, which stands next to the white king.
    board = new_board("rnb1kbnr/pppp1ppp/8/4p3/4P2q/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3")
    assert king_features(board, chess.WHITE)[:2] == [4, 1]
