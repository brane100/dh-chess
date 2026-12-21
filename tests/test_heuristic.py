"""Phase 2.4 acceptance tests: baseline v2 evaluator (material + mobility + Atomic king zone).

The weights are yours to choose. These tests pin down:
* the exact meaning of `king_zone()` (it becomes a Phase 4 feature),
* the Evaluator contract (int, side-to-move view, bounded, board untouched),
* color symmetry, and the *direction* of each term, not its size.
"""

from __future__ import annotations

import random
import statistics
import time

import chess
import chess.variant
import pytest

from dhchess.board import MATE_BOUND, new_board
from dhchess.engine import Engine, SearchLimits
from dhchess.eval.base import Evaluator
from dhchess.eval.heuristic import HeuristicEvaluator, king_zone

H = HeuristicEvaluator()

START = None
# After 1.Nf3 e6 2.Ne5 a6: the knight attacks d7 and f7, both next to the black king.
TRAP_W = "rnbqkbnr/1ppp1ppp/p3p3/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 3"
TRAP_B = "rnbqkbnr/1ppp1ppp/p3p3/4N3/8/8/PPPPPPPP/RNBQKB1R b KQkq - 0 3"
# Rook e8 attacks the e2 pawn next to White's king. With the black king on d3 the pawn
# is also next to the black king, so Rxe2 would explode both kings: illegal, not a threat.
KINGS_CONNECTED = "4r3/8/8/8/8/3k4/4P3/4K3 w - - 0 1"
KINGS_APART = "4r3/8/8/8/8/k7/4P3/4K3 w - - 0 1"
PAWN_ATTACKS = "4k3/8/8/8/8/5p2/4P3/4K3 w - - 0 1"
NO_WHITE_KING = "4r3/8/8/8/8/k7/4P3/8 w - - 0 1"

WIN_IN_TWO = [
    "rnbqk2r/pp1pbp1p/2p3pn/4p3/1P4P1/4P3/P1PP1P1P/RNBQKBNR b KQkq - 0 6",
    "rnbkN1nr/pp1p1p2/4p2p/2p3p1/8/2N1P1P1/PP1P1P1P/R1B1K2R w KQ - 0 12",
    "6kr/1p4p1/7p/5p2/8/2P5/3PP1PP/Q3KBR1 w - - 4 21",
]


def random_positions(count: int, seed: int = 0) -> list[chess.variant.AtomicBoard]:
    """Positions from random games: plenty of odd king zones, captures and explosions."""
    rng = random.Random(seed)
    out: list[chess.variant.AtomicBoard] = []
    while len(out) < count:
        board = new_board()
        for _ in range(rng.randrange(4, 80)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            out.append(board)
    return out


# ---------------------------------------------------------------- king_zone (exact)


@pytest.mark.parametrize(
    ("fen", "white", "black"),
    [
        (START, (5, 0), (5, 0)),  # Qd1, Bf1, d2/e2/f2 pawns; nothing attacked
        (TRAP_W, (5, 0), (4, 2)),  # black: Qd8, Bf8, d7, f7; d7 and f7 hit by Ne5
        (KINGS_CONNECTED, (1, 0), (0, 0)),
        (KINGS_APART, (1, 1), (0, 0)),
        (PAWN_ATTACKS, (1, 1), (0, 0)),  # a pawn's capture counts as an attack
        (NO_WHITE_KING, (0, 0), (0, 0)),  # a king is missing: nothing to measure
    ],
)
def test_king_zone_counts(fen: str | None, white: tuple[int, int], black: tuple[int, int]) -> None:
    board = new_board(fen)
    assert king_zone(board, chess.WHITE) == white
    assert king_zone(board, chess.BLACK) == black


def test_king_zone_does_not_depend_on_side_to_move() -> None:
    w, b = new_board(TRAP_W), new_board(TRAP_B)
    for color in chess.COLORS:
        assert king_zone(w, color) == king_zone(b, color)


def test_king_zone_is_color_symmetric() -> None:
    for board in random_positions(150, seed=1):
        mirrored = board.mirror()
        assert king_zone(board, chess.WHITE) == king_zone(mirrored, chess.BLACK), board.fen()
        assert king_zone(board, chess.BLACK) == king_zone(mirrored, chess.WHITE), board.fen()


# ---------------------------------------------------------------- Evaluator contract


def test_is_an_evaluator() -> None:
    assert isinstance(H, Evaluator)
    assert H.name == "heuristic"


def test_returns_bounded_int_and_leaves_board_alone() -> None:
    for board in random_positions(200, seed=2):
        fen, stack = board.fen(), list(board.move_stack)
        value = H.evaluate(board)
        assert type(value) is int, f"{type(value)} for {fen}"
        assert abs(value) <= 20_000
        assert board.fen() == fen and board.move_stack == stack


def test_start_position_is_zero() -> None:
    assert H.evaluate(new_board()) == 0


def test_color_symmetry() -> None:
    """Mirroring swaps colors and the side to move, so the score must not change.

    Fails if any term is computed from White's view instead of the side to move's.
    """
    for board in random_positions(300, seed=3):
        assert H.evaluate(board) == H.evaluate(board.mirror()), board.fen()


# ---------------------------------------------------------------- direction of each term


def test_material_dominates() -> None:
    no_white_queen = new_board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")
    assert H.evaluate(no_white_queen) < -500
    no_white_queen.turn = chess.BLACK
    assert H.evaluate(no_white_queen) > 500


def test_mobility_prefers_an_active_knight() -> None:
    centre = new_board("4k3/pppppppp/8/8/3N4/8/PPPPPPPP/4K3 w - - 0 1")
    corner = new_board("4k3/pppppppp/8/8/8/8/PPPPPPPP/N3K3 w - - 0 1")
    assert H.evaluate(centre) > H.evaluate(corner)


def test_exposed_enemy_king_is_good_for_side_to_move() -> None:
    # White to move can explode the black king (Nxd7/Nxf7): clearly winning for White.
    assert H.evaluate(new_board(TRAP_W)) >= 300


def test_own_exposed_king_is_bad_for_side_to_move() -> None:
    # Same position, Black to move: Black can defend, but the exposure must still cost.
    assert H.evaluate(new_board(TRAP_B)) < 0


def test_threat_is_worth_more_to_the_side_that_can_execute_it() -> None:
    white_to_move = H.evaluate(new_board(TRAP_W))
    black_to_move = H.evaluate(new_board(TRAP_B))
    assert white_to_move > -black_to_move


def test_connected_kings_remove_the_threat() -> None:
    # Identical material and the same rook; only the black king's square differs.
    assert H.evaluate(new_board(KINGS_CONNECTED)) > H.evaluate(new_board(KINGS_APART))


# ---------------------------------------------------------------- with the search


@pytest.mark.parametrize("fen", WIN_IN_TWO)
def test_engine_with_heuristic_still_finds_forced_wins(fen: str) -> None:
    result = Engine(HeuristicEvaluator()).best_move(new_board(fen), SearchLimits(depth=3))
    assert result.score > MATE_BOUND


def test_speed() -> None:
    """Called at every leaf; the material eval takes ~1 us. Budget here: 100 us median."""
    boards = random_positions(50, seed=4)
    timings = []
    for board in boards:
        start = time.perf_counter()
        for _ in range(200):
            H.evaluate(board)
        timings.append((time.perf_counter() - start) / 200 * 1e6)
    assert statistics.median(timings) < 100, f"median {statistics.median(timings):.1f} us"
