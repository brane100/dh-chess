"""Negamax alpha-beta search for Atomic chess.

Features:
* Negamax with fail-soft alpha-beta: every score is from the side to move's view,
  so one function serves both players (score_parent = -score_child).
* Iterative deepening (depth 1, 2, 3, ...) with a time limit; the result of the
  last fully completed depth is used.
* Transposition table (dict keyed on the position) storing depth, bound type,
  score and best move. Mate scores are stored relative to the node.
* Move ordering: TT move > captures that explode the enemy king > winning or
  even captures by blast value > promotions > two killer moves per ply >
  quiet moves by history score > losing captures.
* Quiescence search over non-losing captures, with an Atomic rule: if our king is
  in check or can be exploded by an enemy capture, we may not "stand pat" and
  every legal move is searched (for the first `qsearch_danger_plies` plies).
* Mate-distance scoring (faster wins score higher), stalemate = draw,
  fifty-move rule, and two-fold repetition along the search path = draw.

Complexity: alpha-beta visits O(b^d) nodes in the worst case and about
O(b^(d/2)) with perfect move ordering (b ~ 30-40 legal moves in Atomic). That
gap is why ordering and the TT matter far more than micro-optimisations.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from operator import itemgetter

import chess
import chess.variant

from dhchess.board import (
    DRAW_SCORE,
    INFINITY,
    KING_BLAST,
    MATE_BOUND,
    MATE_SCORE,
    PIECE_VALUES,
    capture_blast,
    is_fifty_move_draw,
    king_exploded_score,
    king_in_danger,
    no_legal_moves_score,
    position_key,
)
from dhchess.eval.base import Evaluator

MAX_PLY = 128

# Transposition-table bound types.
EXACT, LOWER, UPPER = 0, 1, 2

# Move-ordering buckets (higher is searched first).
_ORDER_TT = 10_000_000
_ORDER_KING_BLAST = 9_000_000
_ORDER_GOOD_CAPTURE = 1_000_000
_ORDER_PROMOTION = 900_000
_ORDER_KILLER_1 = 800_000
_ORDER_KILLER_2 = 700_000
_HISTORY_CAP = 600_000
_ORDER_BAD_CAPTURE = -1_000_000


class SearchTimeout(Exception):
    """Raised inside the tree when the deadline passes; caught by iterative deepening."""


@dataclass(frozen=True, slots=True)
class SearchConfig:
    use_tt: bool = True
    use_ordering: bool = True
    use_qsearch: bool = True
    qsearch_max_plies: int = 6
    qsearch_danger_plies: int = 2
    tt_max_entries: int = 1_000_000
    time_check_interval: int = 1024  # must be a power of two


@dataclass(slots=True)
class SearchInfo:
    """Snapshot after one completed iterative-deepening depth."""

    depth: int
    score: int
    pv: list[chess.Move]
    nodes: int
    elapsed: float

    @property
    def nps(self) -> int:
        return int(self.nodes / self.elapsed) if self.elapsed > 0 else 0


@dataclass(slots=True)
class SearchResult:
    best_move: chess.Move | None
    score: int
    depth: int
    pv: list[chess.Move] = field(default_factory=list)
    nodes: int = 0
    elapsed: float = 0.0

    @property
    def nps(self) -> int:
        return int(self.nodes / self.elapsed) if self.elapsed > 0 else 0


def _score_to_tt(score: int, ply: int) -> int:
    """Store mate scores as 'mate in N from this node', not from the root."""
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def _score_from_tt(score: int, ply: int) -> int:
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


class Searcher:
    """Reusable searcher. Keep one per game so the TT and history carry over."""

    def __init__(self, evaluator: Evaluator, config: SearchConfig | None = None) -> None:
        self.evaluator = evaluator
        self.config = config or SearchConfig()
        self.tt: dict[Hashable, tuple[int, int, int, chess.Move | None]] = {}
        self._history = [0] * 4096
        self._killers: list[list[chess.Move | None]] = [[None, None] for _ in range(MAX_PLY)]
        self._repetitions: dict[Hashable, int] = {}
        self.nodes = 0
        self._deadline = float("inf")
        self._timed = False
        self._check_mask = self.config.time_check_interval - 1

    # ------------------------------------------------------------------ public API

    def clear(self) -> None:
        """Forget everything (call between games)."""
        self.tt.clear()
        self._history = [0] * 4096
        self._killers = [[None, None] for _ in range(MAX_PLY)]

    def search(
        self,
        board: chess.variant.AtomicBoard,
        *,
        depth: int | None = None,
        movetime: float | None = None,
        on_iteration: Callable[[SearchInfo], None] | None = None,
    ) -> SearchResult:
        """Search `board` to a fixed depth and/or for `movetime` seconds.

        The caller's board is never modified: the search runs on a stack-less copy.
        """
        if depth is None and movetime is None:
            raise ValueError("give a depth, a movetime, or both")
        max_depth = depth if depth is not None else MAX_PLY - 1
        start = time.perf_counter()
        self._deadline = start + movetime if movetime is not None else float("inf")
        self.nodes = 0
        self._killers = [[None, None] for _ in range(MAX_PLY)]
        self._history = [h >> 1 for h in self._history]  # age old history
        self._repetitions = self._game_history_counts(board)

        root = board.copy(stack=False)
        moves = list(root.legal_moves)
        exploded = king_exploded_score(root, 0)
        if exploded is not None or not moves:
            score = exploded if exploded is not None else no_legal_moves_score(root, 0)
            return SearchResult(None, score, 0, [], self.nodes, time.perf_counter() - start)

        result = SearchResult(moves[0], 0, 0, [moves[0]])
        for current_depth in range(1, max_depth + 1):
            # Depth 1 always completes, so there is always a searched move to return.
            self._timed = current_depth > 1 and movetime is not None
            try:
                score, best_move = self._search_root(root, current_depth, moves, result.best_move)
            except SearchTimeout:
                break
            elapsed = time.perf_counter() - start
            pv = self._principal_variation(root, best_move, current_depth)
            result = SearchResult(best_move, score, current_depth, pv, self.nodes, elapsed)
            if on_iteration is not None:
                on_iteration(SearchInfo(current_depth, score, pv, self.nodes, elapsed))
            if abs(score) > MATE_BOUND:
                break  # forced result found; deeper search can't improve it
            if movetime is not None and elapsed > 0.4 * movetime:
                break  # the next depth would almost certainly not finish
        result.nodes = self.nodes
        result.elapsed = time.perf_counter() - start
        return result

    # ------------------------------------------------------------------ root

    def _search_root(
        self,
        board: chess.variant.AtomicBoard,
        depth: int,
        moves: list[chess.Move],
        previous_best: chess.Move | None,
    ) -> tuple[int, chess.Move]:
        if self.config.use_ordering:
            ordered = self._order_moves(board, moves, previous_best, 0)
        else:
            ordered = moves
        alpha, beta = -INFINITY, INFINITY
        best_score, best_move = -INFINITY, ordered[0]
        key = position_key(board)
        self._repetitions[key] = self._repetitions.get(key, 0) + 1
        for move in ordered:
            board.push(move)
            score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
            board.pop()
            if score > best_score:
                best_score, best_move = score, move
                if score > alpha:
                    alpha = score
        self._repetitions[key] -= 1
        if self.config.use_tt:
            self._store(key, depth, EXACT, best_score, best_move, 0)
        return best_score, best_move

    # ------------------------------------------------------------------ main search

    def _negamax(
        self, board: chess.variant.AtomicBoard, depth: int, alpha: int, beta: int, ply: int
    ) -> int:
        self.nodes += 1
        # Short-circuit order keeps the clock read to one call per 1024 nodes.
        if (
            self._timed
            and not self.nodes & self._check_mask
            and time.perf_counter() > self._deadline
        ):
            raise SearchTimeout

        exploded = king_exploded_score(board, ply)
        if exploded is not None:
            return exploded
        if is_fifty_move_draw(board):
            return DRAW_SCORE
        key = position_key(board)
        if self._repetitions.get(key):
            return DRAW_SCORE
        if ply >= MAX_PLY - 1:
            return self.evaluator.evaluate(board)
        if depth <= 0:
            if self.config.use_qsearch:
                return self._quiescence(board, alpha, beta, ply, 0)
            return self.evaluator.evaluate(board)

        # Mate-distance pruning: the worst case here is being mated right now,
        # the best case is mating on the next ply.
        alpha = max(alpha, -(MATE_SCORE - ply))
        beta = min(beta, MATE_SCORE - ply - 1)
        if alpha >= beta:
            return alpha

        tt_move = None
        if self.config.use_tt:
            entry = self.tt.get(key)
            if entry is not None:
                entry_depth, flag, entry_score, tt_move = entry
                if entry_depth >= depth:
                    score = _score_from_tt(entry_score, ply)
                    if (
                        flag == EXACT
                        or (flag == LOWER and score >= beta)
                        or (flag == UPPER and score <= alpha)
                    ):
                        return score

        moves = list(board.legal_moves)
        if not moves:
            return no_legal_moves_score(board, ply)
        if self.config.use_ordering:
            moves = self._order_moves(board, moves, tt_move, ply)

        original_alpha = alpha
        best_score, best_move = -INFINITY, None
        self._repetitions[key] = self._repetitions.get(key, 0) + 1
        for move in moves:
            is_capture = board.is_capture(move)
            board.push(move)
            score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best_score:
                best_score, best_move = score, move
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if not is_capture:
                            self._record_cutoff(move, depth, ply)
                        break
        self._repetitions[key] -= 1

        if self.config.use_tt:
            if best_score <= original_alpha:
                flag = UPPER
            elif best_score >= beta:
                flag = LOWER
            else:
                flag = EXACT
            self._store(key, depth, flag, best_score, best_move, ply)
        return best_score

    # ------------------------------------------------------------------ quiescence

    def _quiescence(
        self, board: chess.variant.AtomicBoard, alpha: int, beta: int, ply: int, qply: int
    ) -> int:
        self.nodes += 1
        # Short-circuit order keeps the clock read to one call per 1024 nodes.
        if (
            self._timed
            and not self.nodes & self._check_mask
            and time.perf_counter() > self._deadline
        ):
            raise SearchTimeout

        exploded = king_exploded_score(board, ply)
        if exploded is not None:
            return exploded

        if qply < self.config.qsearch_danger_plies and king_in_danger(board):
            # Standing pat is not allowed: the opponent's next capture could end the game.
            moves = list(board.legal_moves)
            if not moves:
                return no_legal_moves_score(board, ply)
            if qply >= self.config.qsearch_max_plies or ply >= MAX_PLY - 1:
                return self.evaluator.evaluate(board)
            best_score = -INFINITY
            scored = [(capture_blast(board, m) if board.is_capture(m) else 0, m) for m in moves]
        else:
            stand_pat = self.evaluator.evaluate(board)
            if stand_pat >= beta or qply >= self.config.qsearch_max_plies or ply >= MAX_PLY - 1:
                return stand_pat
            best_score = stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
            scored = []
            for move in board.generate_legal_captures():
                blast = capture_blast(board, move)
                if blast >= 0:  # losing captures are pruned (Atomic analogue of SEE pruning)
                    scored.append((blast, move))
        scored.sort(key=itemgetter(0), reverse=True)

        for _, move in scored:
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, ply + 1, qply + 1)
            board.pop()
            if score > best_score:
                best_score = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best_score

    # ------------------------------------------------------------------ helpers

    def _order_moves(
        self,
        board: chess.variant.AtomicBoard,
        moves: list[chess.Move],
        tt_move: chess.Move | None,
        ply: int,
    ) -> list[chess.Move]:
        """Sort moves by expected strength. O(m log m), m = number of legal moves."""
        killer_1, killer_2 = self._killers[ply] if ply < MAX_PLY else (None, None)
        history = self._history
        scored: list[tuple[int, chess.Move]] = []
        for move in moves:
            if move == tt_move:
                order = _ORDER_TT
            elif board.is_capture(move):
                blast = capture_blast(board, move)
                if blast >= KING_BLAST:
                    order = _ORDER_KING_BLAST
                elif blast >= 0:
                    order = _ORDER_GOOD_CAPTURE + blast
                else:
                    order = _ORDER_BAD_CAPTURE + blast
            elif move.promotion:
                order = _ORDER_PROMOTION + PIECE_VALUES[move.promotion]
            elif move == killer_1:
                order = _ORDER_KILLER_1
            elif move == killer_2:
                order = _ORDER_KILLER_2
            else:
                order = history[move.from_square * 64 + move.to_square]
            scored.append((order, move))
        scored.sort(key=itemgetter(0), reverse=True)
        return [move for _, move in scored]

    def _record_cutoff(self, move: chess.Move, depth: int, ply: int) -> None:
        """A quiet move caused a beta cutoff: remember it as a killer and in history."""
        if ply < MAX_PLY:
            killers = self._killers[ply]
            if move != killers[0]:
                killers[1] = killers[0]
                killers[0] = move
        index = move.from_square * 64 + move.to_square
        self._history[index] += depth * depth
        if self._history[index] > _HISTORY_CAP:
            self._history = [h >> 1 for h in self._history]

    def _store(
        self,
        key: Hashable,
        depth: int,
        flag: int,
        score: int,
        move: chess.Move | None,
        ply: int,
    ) -> None:
        if len(self.tt) >= self.config.tt_max_entries:
            self.tt.clear()
        self.tt[key] = (depth, flag, _score_to_tt(score, ply), move)

    def _principal_variation(
        self, board: chess.variant.AtomicBoard, best_move: chess.Move, depth: int
    ) -> list[chess.Move]:
        """Follow best moves through the TT, starting with the root's best move."""
        pv = [best_move]
        if not self.config.use_tt:
            return pv
        seen = {position_key(board)}
        board.push(best_move)
        pushed = 1
        while len(pv) < depth:
            key = position_key(board)
            if key in seen:
                break
            seen.add(key)
            entry = self.tt.get(key)
            if entry is None or entry[3] is None or entry[3] not in board.legal_moves:
                break
            pv.append(entry[3])
            board.push(entry[3])
            pushed += 1
        for _ in range(pushed):
            board.pop()
        return pv

    @staticmethod
    def _game_history_counts(board: chess.variant.AtomicBoard) -> dict[Hashable, int]:
        """Positions since the last capture or pawn move: returning to one is a draw.

        O(h) for h = min(halfmove clock, moves played), once per search.
        """
        counts: dict[Hashable, int] = {}
        replay = board.copy()
        for _ in range(min(board.halfmove_clock, len(replay.move_stack))):
            replay.pop()
            key = position_key(replay)
            counts[key] = counts.get(key, 0) + 1
        return counts
