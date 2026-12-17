"""Search correctness tests (Phase 1 gate).

The strongest check here is `test_alphabeta_matches_plain_minimax`: alpha-beta,
the transposition table and move ordering are all pure speed-ups, so with
quiescence off they must return exactly the same root score as a brute-force
minimax that visits every node.
"""

from __future__ import annotations

import time

import chess
import chess.variant
import pytest

from dhchess.board import (
    KING_BLAST,
    MATE_SCORE,
    capture_blast,
    format_score,
    king_exploded_score,
    king_in_danger,
    new_board,
    no_legal_moves_score,
)
from dhchess.engine import Engine, SearchLimits
from dhchess.eval.material import MaterialEvaluator
from dhchess.search import SearchConfig, Searcher

EVALUATOR = MaterialEvaluator()

# Positions from self-play where the side to move wins in exactly 2 moves
# (3 plies), verified by plain minimax: no win in 1, forced win in 2.
WIN_IN_TWO = [
    "rnbqk2r/pp1pbp1p/2p3pn/4p3/1P4P1/4P3/P1PP1P1P/RNBQKBNR b KQkq - 0 6",
    "r1b2k2/pp1p2bp/2p2p2/8/q5P1/4PP2/PP1P4/6KR b - - 1 17",
    "rnb1k1n1/pppp1ppr/4p2p/5q2/1b6/2N1PP2/PPPPN1PP/R1BQKB1R b KQq - 0 8",
    "rnbkN1nr/pp1p1p2/4p2p/2p3p1/8/2N1P1P1/PP1P1P1P/R1B1K2R w KQ - 0 12",
    "r1bqkbnr/ppppp1p1/2n2p2/6Np/8/P5P1/1PPPPP1P/RNBQKB1R w KQq - 0 7",
    "rnbqkbnr/1pppp1p1/5p1p/p7/5N2/3P4/PPP1PPPP/RNBQKB1R w KQkq - 0 4",
    "rnbqkbnr/pppp2p1/4pp1p/8/4P1Q1/7N/PPPP1PPP/RNB1KB1R w KQkq - 0 4",
    "rnb1kbr1/1pqppppp/8/p1p5/2P3PK/3P1P2/PP1BP3/RN1Q1B2 b q - 0 8",
    "rnb1kbr1/1p1ppppp/8/p1p3K1/2P3P1/3P1P2/PP1BP2q/RN1Q1B2 b q - 2 9",
    "6kr/1p4p1/7p/5p2/8/2P5/3PP1PP/Q3KBR1 w - - 4 21",
]

# Balanced middlegame positions from self-play (no forced result at depth 4).
QUIET = [
    "r1bqkb1r/p1p1pppp/2np3n/1p4Q1/1P1PP3/7P/P1P2PPR/RNB1KBN1 b Qkq - 3 7",
    "rnb1k2r/pp1p1p1p/2p2qpn/2b1p3/1P4PP/4P3/P1PP1P2/RNBQKBNR w KQkq - 1 8",
    "rnbk2nr/pppp1pN1/4p2p/6p1/1bB4q/2P1P1P1/PP1P1P1P/RNBQK2R b KQ - 3 8",
]

# After 1.Nf3 e6 2.Ne5 a6: Nxd7 and Nxf7 both explode the king on e8.
OPENING_TRAP = "rnbqkbnr/1ppp1ppp/p3p3/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 3"


def plain_minimax(board: chess.variant.AtomicBoard, depth: int, ply: int = 0) -> int:
    """Reference negamax with no pruning, using the same terminal rules as Searcher."""
    exploded = king_exploded_score(board, ply)
    if exploded is not None:
        return exploded
    if depth == 0:
        return EVALUATOR.evaluate(board)
    moves = list(board.legal_moves)
    if not moves:
        return no_legal_moves_score(board, ply)
    best = -MATE_SCORE - 1
    for move in moves:
        board.push(move)
        best = max(best, -plain_minimax(board, depth - 1, ply + 1))
        board.pop()
    return best


# ---------------------------------------------------------------- board helpers


def test_capture_blast_detects_king_explosion() -> None:
    board = new_board(OPENING_TRAP)
    captures = [m for m in board.legal_moves if board.is_capture(m)]
    blasts = {board.san(m): capture_blast(board, m) for m in captures}
    assert blasts == {"Nxd7#": KING_BLAST, "Nxf7#": KING_BLAST}


def test_capture_blast_counts_radius() -> None:
    # Nxf6: +300 knight, -300 own knight, +500 rook g7, -300 own bishop e5.
    board = new_board("k7/6r1/5n2/4B3/4N3/8/8/K7 w - - 0 1")
    assert capture_blast(board, chess.Move.from_uci("e4f6")) == 200


def test_king_in_danger_explosion_threat_with_connected_kings() -> None:
    # Kings touch, so no check is possible, but Rxd3 would explode the white king.
    assert king_in_danger(new_board("3r4/8/8/4k3/4K3/3N4/8/8 w - - 0 1"))
    # Rxd4 would also explode the black king on e5, so it is illegal: no danger.
    assert not king_in_danger(new_board("3r4/8/8/4k3/3NK3/8/8/8 w - - 0 1"))
    assert not king_in_danger(new_board())


def test_format_score() -> None:
    assert format_score(MATE_SCORE - 1) == "mate 1"
    assert format_score(MATE_SCORE - 3) == "mate 2"
    assert format_score(-(MATE_SCORE - 2)) == "mate -1"
    assert format_score(35) == "cp 35"


def test_material_evaluator_is_color_symmetric() -> None:
    for fen in [chess.variant.AtomicBoard.starting_fen, *QUIET]:
        board = new_board(fen)
        assert EVALUATOR.evaluate(board) == EVALUATOR.evaluate(board.mirror())


# ---------------------------------------------------------------- forced results


def test_finds_king_explosion_in_one() -> None:
    board = new_board(OPENING_TRAP)
    result = Searcher(EVALUATOR).search(board, depth=3)
    assert result.score == MATE_SCORE - 1
    assert board.san(result.best_move) in {"Nxd7#", "Nxf7#"}


def test_finds_quiet_checkmate_with_unprotected_queen() -> None:
    # Atomic: a queen next to the enemy king needs no protection, because
    # kings can't capture and any capture on g7 would explode the black king.
    board = new_board("7k/8/6Q1/8/8/8/8/K7 w - - 0 1")
    result = Searcher(EVALUATOR).search(board, depth=2)
    assert result.score == MATE_SCORE - 1
    board.push(result.best_move)
    assert board.is_checkmate()


@pytest.mark.parametrize("fen", WIN_IN_TWO)
def test_finds_win_in_two(fen: str) -> None:
    board = new_board(fen)
    result = Searcher(EVALUATOR).search(board, depth=4)
    assert result.score == MATE_SCORE - 3, format_score(result.score)
    assert len(result.pv) >= 1 and result.pv[0] == result.best_move


def test_stalemate_is_a_draw() -> None:
    board = new_board("k7/8/1Q6/8/8/8/8/7K b - - 0 1")
    assert board.is_stalemate()
    result = Searcher(EVALUATOR).search(board, depth=3)
    assert result.best_move is None and result.score == 0


# ---------------------------------------------------------------- search soundness


@pytest.mark.parametrize("use_tt", [False, True])
@pytest.mark.parametrize("use_ordering", [False, True])
@pytest.mark.parametrize(
    ("fen", "depth"),
    # Depth-3 minimax values: +200, +100, mate in 2 (non-trivial on purpose).
    [(QUIET[1], 3), (QUIET[2], 3), (WIN_IN_TWO[3], 3)],
)
def test_alphabeta_matches_plain_minimax(
    fen: str, depth: int, use_tt: bool, use_ordering: bool
) -> None:
    expected = plain_minimax(new_board(fen), depth)
    config = SearchConfig(use_tt=use_tt, use_ordering=use_ordering, use_qsearch=False)
    result = Searcher(EVALUATOR, config).search(new_board(fen), depth=depth)
    assert result.score == expected


@pytest.mark.parametrize("fen", QUIET)
def test_transposition_table_does_not_change_score(fen: str) -> None:
    with_tt = Searcher(EVALUATOR, SearchConfig(use_tt=True)).search(new_board(fen), depth=3)
    without_tt = Searcher(EVALUATOR, SearchConfig(use_tt=False)).search(new_board(fen), depth=3)
    assert with_tt.score == without_tt.score


def test_search_does_not_modify_the_board() -> None:
    board = new_board()
    for san in ("e4", "e5", "Nf3"):
        board.push_san(san)
    fen, stack = board.fen(), list(board.move_stack)
    result = Searcher(EVALUATOR).search(board, depth=3)
    assert board.fen() == fen and board.move_stack == stack
    assert result.best_move in board.legal_moves


def test_returning_to_a_game_position_is_scored_as_a_draw() -> None:
    # Black is a queen down. After these moves, Ka7-a8 recreates the starting
    # position of this game, which the search must score as a draw (0) instead of
    # the static -900, so the losing side picks it.
    board = new_board("k7/8/8/8/8/8/8/KQ6 w - - 0 1")
    for uci in ("b1b2", "a8a7", "b2b1", "a7a8", "b1b2", "a8a7", "b2b1"):
        board.push_uci(uci)
    searcher = Searcher(EVALUATOR, SearchConfig(use_qsearch=False))
    result = searcher.search(board, depth=1)
    assert result.best_move == chess.Move.from_uci("a7a8")
    assert result.score == 0


def test_engine_respects_movetime() -> None:
    engine = Engine(EVALUATOR)
    start = time.perf_counter()
    result = engine.best_move(new_board(QUIET[1]), SearchLimits(movetime_ms=300))
    elapsed = time.perf_counter() - start
    assert result.best_move in new_board(QUIET[1]).legal_moves
    assert result.depth >= 1
    assert elapsed < 0.3 + 0.7  # generous slack for slow machines
