"""Turn an Atomic board into the numbers the model learns from."""

from __future__ import annotations

import chess
from chess.variant import AtomicBoard

from dhchess.eval.heuristic import king_zone


def piece_counts(board: AtomicBoard, color: chess.Color) -> list[int]:

    mine = board.occupied_co[color]

    pawns = (board.pawns & mine).bit_count()
    knights = (board.knights & mine).bit_count()
    bishops = (board.bishops & mine).bit_count()
    rooks = (board.rooks & mine).bit_count()
    queens = (board.queens & mine).bit_count()

    return [pawns, knights, bishops, rooks, queens]


def king_features(board: AtomicBoard, color: chess.Color) -> list[int]:
    king = board.king(color)  # the square of the king, a number from 0 to 63
    assert king is not None

    liabilities, exposed = king_zone(board, color)
    can_castle_queenside = int(board.has_queenside_castling_rights(color))
    can_castle_kingside = int(board.has_kingside_castling_rights(color))
    rank = chess.square_rank(king) if color == chess.WHITE else 7 - chess.square_rank(king)
    column = chess.square_file(king)

    return [liabilities, exposed, can_castle_kingside, can_castle_queenside, rank, column]
