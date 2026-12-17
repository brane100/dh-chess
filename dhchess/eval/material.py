"""Hand-crafted baseline evaluator: material balance only.

This is the opponent the learned evaluator must beat. It is deliberately simple
on Day 2; Day 4 adds Atomic king-zone terms ("baseline v2").

Cost: 10 popcounts on python-chess bitboards, O(1), roughly 1-2 microseconds.
"""

from __future__ import annotations

import chess.variant

from dhchess.board import PIECE_VALUES

_PAWN, _KNIGHT, _BISHOP, _ROOK, _QUEEN = PIECE_VALUES[1:6]


class MaterialEvaluator:
    """Sum of piece values for the side to move minus the opponent's."""

    name = "material"

    def evaluate(self, board: chess.variant.AtomicBoard) -> int:
        us = board.occupied_co[board.turn]
        them = board.occupied_co[not board.turn]
        score = 0
        for value, mask in (
            (_PAWN, board.pawns),
            (_KNIGHT, board.knights),
            (_BISHOP, board.bishops),
            (_ROOK, board.rooks),
            (_QUEEN, board.queens),
        ):
            score += value * ((mask & us).bit_count() - (mask & them).bit_count())
        return score
