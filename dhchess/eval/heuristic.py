"""Baseline v2 evaluator: material + mobility + Atomic king safety.

This is the hand-written opponent the ML evaluator is compared against. Every term
is from the side to move's point of view, so negamax can use the score directly.

Cost per call: O(P) for P pieces (one attacks_mask per knight, bishop, rook and
queen) plus O(8) per king for the king zone. About 10-15 microseconds in Python,
vs ~1 microsecond for MaterialEvaluator: the search sees fewer nodes, and the
match decides whether the extra knowledge is worth it.
"""

from __future__ import annotations

import chess
import chess.variant

from dhchess.board import PIECE_VALUES

# Evaluator contract (eval/base.py): never return more than this, so a score can't
# be mistaken for a mate score.
EVAL_LIMIT = 20_000


def king_zone(board: chess.variant.AtomicBoard, color: chess.Color) -> tuple[int, int]:
    """(liabilities, exposed) for `color`'s king. Also usable as a learned feature.

    liabilities: `color`'s own pieces on the 8 squares around its king. In Atomic,
        capturing any of them explodes the king as well.
    exposed: how many of those pieces an enemy piece (not the king) attacks, on a
        square that is not also next to the enemy king. A capture there would explode
        both kings, which is illegal, so it isn't a threat.
    """
    king = board.king(color)
    enemy_king = board.king(not color)
    if king is None or enemy_king is None:
        return 0, 0

    neighbours = chess.BB_KING_ATTACKS[king] & board.occupied_co[color]
    liabilities = neighbours.bit_count()

    capturers = board.occupied_co[not color] & ~board.kings
    threatened = neighbours & ~chess.BB_KING_ATTACKS[enemy_king]
    exposed = 0
    for square in chess.scan_forward(threatened):
        if board.attackers_mask(not color, square) & capturers:
            exposed += 1
    return liabilities, exposed


class HeuristicEvaluator:
    """Material + mobility + king zone. Weights are guesses, not tuned."""

    name = "heuristic"

    def __init__(
        self,
        mobility_weight: int = 4,
        liability_penalty: int = 10,
        exposed_penalty: int = 80,
        exposed_bonus: int = 400,
    ) -> None:
        self.mobility_weight = mobility_weight
        self.liability_penalty = liability_penalty
        self.exposed_penalty = exposed_penalty
        self.exposed_bonus = exposed_bonus

    def evaluate(self, board: chess.variant.AtomicBoard) -> int:
        us = board.turn
        them = not us
        ours = board.occupied_co[us]
        theirs = board.occupied_co[them]

        # Material: the same sum as MaterialEvaluator.
        score = 0
        for piece_type, mask in (
            (chess.PAWN, board.pawns),
            (chess.KNIGHT, board.knights),
            (chess.BISHOP, board.bishops),
            (chess.ROOK, board.rooks),
            (chess.QUEEN, board.queens),
        ):
            count_diff = (mask & ours).bit_count() - (mask & theirs).bit_count()
            score += PIECE_VALUES[piece_type] * count_diff

        # Mobility: squares each piece attacks that aren't occupied by its own side.
        movers = board.knights | board.bishops | board.rooks | board.queens
        mobility = 0
        for square in chess.scan_forward(movers & ours):
            mobility += (board.attacks_mask(square) & ~ours).bit_count()
        for square in chess.scan_forward(movers & theirs):
            mobility -= (board.attacks_mask(square) & ~theirs).bit_count()
        score += self.mobility_weight * mobility

        # King zone: a threat is worth more to the side that can carry it out now.
        our_liabilities, our_exposed = king_zone(board, us)
        their_liabilities, their_exposed = king_zone(board, them)
        score -= self.liability_penalty * (our_liabilities - their_liabilities)
        score -= self.exposed_penalty * (our_exposed)
        score += self.exposed_bonus * (their_exposed)

        return max(-EVAL_LIMIT, min(EVAL_LIMIT, score))
