"""Commit 4.2 acceptance tests: attack_map and space_features."""

from __future__ import annotations

import chess
import pytest

from dhchess.board import new_board
from dhchess.features import attack_map, space_features

ROOK = "7k/8/8/8/8/8/8/R3K3 w - - 0 1"


def test_attack_map_of_one_rook() -> None:
    attacked, mobility = attack_map(new_board(ROOK), chess.WHITE)
    assert attacked == (chess.BB_FILE_A & ~chess.BB_A1) | chess.BB_B1 | chess.BB_C1 | (
        chess.BB_D1 | chess.BB_E1
    )
    assert mobility == 10  # e1 is attacked, but our own king stands there


def test_king_does_not_attack() -> None:
    assert attack_map(new_board(ROOK), chess.BLACK) == (0, 0)


def test_pawns_attack_but_do_not_count_for_mobility() -> None:
    board = new_board("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1")
    assert attack_map(board, chess.WHITE) == (chess.BB_C3 | chess.BB_E3, 0)


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_start_position(color: bool) -> None:
    board = new_board()
    attacked, mobility = attack_map(board, color)
    assert mobility == 4
    assert space_features(board, color, attacked) == [19, 0, 0, 0]


def test_space_features_count_each_area() -> None:
    board = new_board("4k3/8/8/8/8/8/8/K2Q4 w - - 0 1")
    attacked, mobility = attack_map(board, chess.WHITE)
    assert mobility == attacked.bit_count() - 1
    assert space_features(board, chess.WHITE, attacked) == [21, 2, 5, 2]
