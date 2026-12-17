"""Atomic board helpers shared by search, evaluation and tests.

Everything here works on python-chess bitboards (Python ints), so most helpers
are O(1) popcounts and masks. The two loops (`capture_blast`, `king_in_danger`)
visit at most the 8 squares around a target square.

Atomic rules that matter for search:
* A capture explodes the target square: the captured piece, the capturing piece
  and every non-pawn piece on the 8 surrounding squares are removed.
* Exploding the enemy king wins immediately. A capture that would explode your
  own king is illegal, and kings can never capture.
* Adjacent ("connected") kings cannot give each other check.
"""

from __future__ import annotations

from collections.abc import Hashable

import chess
import chess.variant

AtomicBoard = chess.variant.AtomicBoard

# Scores are centipawn-like integers from the side to move's point of view.
MATE_SCORE = 30_000
# Any |score| above this is a forced win/loss; evaluators must stay well below it.
MATE_BOUND = MATE_SCORE - 1_000
DRAW_SCORE = 0
INFINITY = MATE_SCORE + 1

# Returned by capture_blast() when the explosion destroys the enemy king.
KING_BLAST = 100_000

# Baseline piece values, indexed by python-chess piece type (1 = PAWN ... 6 = KING).
# Standard-chess values as a starting point; Atomic-specific tuning is a Day 4 task.
PIECE_VALUES: tuple[int, ...] = (0, 100, 300, 300, 500, 900, 0)


def new_board(fen: str | None = None) -> AtomicBoard:
    """Create an Atomic board from a FEN, or the starting position."""
    return AtomicBoard() if fen is None else AtomicBoard(fen)


def position_key(board: AtomicBoard) -> Hashable:
    """Hashable identity of a position for the transposition table and repetition checks.

    Wraps python-chess's private `_transposition_key()`: a tuple of the piece
    bitboards, side to move, castling rights and en passant square. Hashing a tuple
    of ints is cheaper in Python than maintaining an incremental Zobrist hash.
    Kept in one place so a future python-chess change needs one fix.
    """
    return board._transposition_key()


def king_exploded_score(board: AtomicBoard, ply: int) -> int | None:
    """Mate-style score if a king is gone (Atomic win/loss), else None. O(1)."""
    if not board.kings & board.occupied_co[board.turn]:
        return -(MATE_SCORE - ply)
    if not board.kings & board.occupied_co[not board.turn]:
        # Unreachable through legal moves (you can't explode your own king),
        # but handles hand-written FENs consistently.
        return MATE_SCORE - ply
    return None


def no_legal_moves_score(board: AtomicBoard, ply: int) -> int:
    """Score when the side to move has no legal moves: checkmate or stalemate (draw)."""
    return -(MATE_SCORE - ply) if board.is_check() else DRAW_SCORE


def is_fifty_move_draw(board: AtomicBoard) -> bool:
    return board.halfmove_clock >= 100


def is_mate_score(score: int) -> bool:
    return abs(score) > MATE_BOUND


def format_score(score: int) -> str:
    """'cp 35', 'mate 2' (side to move wins in 2 moves) or 'mate -1' (loses)."""
    if score > MATE_BOUND:
        return f"mate {(MATE_SCORE - score + 1) // 2}"
    if score < -MATE_BOUND:
        return f"mate -{(MATE_SCORE + score) // 2}"
    return f"cp {score}"


def capture_blast(board: AtomicBoard, move: chess.Move) -> int:
    """Material swing of a capture for the side making it, or KING_BLAST.

    Counts: + value of the captured piece, - value of the capturing piece (it
    always explodes), and +/- every non-pawn piece in the 3x3 blast radius.
    Must be called before the move is pushed. O(8).
    """
    to_square = move.to_square
    them = not board.turn

    if board.is_en_passant(move):
        captured_value = PIECE_VALUES[chess.PAWN]
    else:
        captured_value = PIECE_VALUES[board.piece_type_at(to_square) or 0]
    gain = captured_value - PIECE_VALUES[board.piece_type_at(move.from_square) or 0]

    radius = (
        chess.BB_KING_ATTACKS[to_square]
        & board.occupied
        & ~board.pawns
        & ~chess.BB_SQUARES[move.from_square]
    )
    if radius & board.kings & board.occupied_co[them]:
        return KING_BLAST

    their_pieces = board.occupied_co[them]
    for square in chess.scan_forward(radius):
        value = PIECE_VALUES[board.piece_type_at(square) or 0]
        gain += value if their_pieces & chess.BB_SQUARES[square] else -value
    return gain


def king_in_danger(board: AtomicBoard) -> bool:
    """True if the side to move is in check or the opponent can explode its king.

    The explosion threat: an enemy piece (not the king) attacks one of our
    pieces standing next to our king, and the enemy king is not next to that
    square (otherwise the capture would also explode the enemy king and be
    illegal). Used by quiescence search to forbid "standing pat" in such
    positions. Pseudo-legal, so it can report a threat that a pin prevents:
    a safe over-estimate. O(8 attackers_mask calls).
    """
    us = board.turn
    them = not us
    our_king = board.king(us)
    their_king = board.king(them)
    if our_king is None or their_king is None:
        return False
    if board.is_check():
        return True

    candidates = (
        chess.BB_KING_ATTACKS[our_king] & board.occupied_co[us] & ~chess.BB_KING_ATTACKS[their_king]
    )
    enemy_capturers = board.occupied_co[them] & ~board.kings
    for square in chess.scan_forward(candidates):
        if board.attackers_mask(them, square) & enemy_capturers:
            return True
    return False
