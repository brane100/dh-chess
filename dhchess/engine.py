"""Public engine API and a small analysis CLI.

uv run python -m dhchess.engine --movetime 2000
uv run python -m dhchess.engine --fen "<FEN>" --depth 5
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import chess.variant

from dhchess.board import format_score, new_board
from dhchess.eval.base import Evaluator
from dhchess.eval.material import MaterialEvaluator
from dhchess.search import SearchConfig, Searcher, SearchInfo, SearchResult


@dataclass(frozen=True, slots=True)
class SearchLimits:
    """Stop at `depth` plies, after `movetime_ms` milliseconds, or whichever comes first."""

    depth: int | None = None
    movetime_ms: int | None = None

    def __post_init__(self) -> None:
        if self.depth is None and self.movetime_ms is None:
            raise ValueError("set depth, movetime_ms, or both")
        if self.depth is not None and self.depth < 1:
            raise ValueError("depth must be >= 1")
        if self.movetime_ms is not None and self.movetime_ms < 1:
            raise ValueError("movetime_ms must be >= 1")


class Engine:
    """Evaluator + searcher. Create one per game; call new_game() to reuse it."""

    def __init__(self, evaluator: Evaluator | None = None, config: SearchConfig | None = None):
        self.evaluator = evaluator or MaterialEvaluator()
        self.searcher = Searcher(self.evaluator, config)

    def new_game(self) -> None:
        self.searcher.clear()

    def best_move(
        self,
        board: chess.variant.AtomicBoard,
        limits: SearchLimits,
        on_iteration: Callable[[SearchInfo], None] | None = None,
    ) -> SearchResult:
        movetime = limits.movetime_ms / 1000 if limits.movetime_ms is not None else None
        return self.searcher.search(
            board, depth=limits.depth, movetime=movetime, on_iteration=on_iteration
        )


def format_info(board: chess.variant.AtomicBoard, info: SearchInfo) -> str:
    """One UCI-style line: depth, score, nodes, nps, time and the PV in SAN."""
    san_pv = board.copy(stack=False).variation_san(info.pv) if info.pv else ""
    return (
        f"depth {info.depth:2d}  score {format_score(info.score):>9}  nodes {info.nodes:>9,}  "
        f"nps {info.nps:>7,}  time {info.elapsed:6.2f}s  pv {san_pv}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Analyse an Atomic position")
    parser.add_argument("--fen", default=None, help="position (default: starting position)")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--movetime", type=int, default=None, help="milliseconds")
    args = parser.parse_args(argv)
    if args.depth is None and args.movetime is None:
        args.movetime = 2000

    board = new_board(args.fen)
    print(board, "\n")
    engine = Engine()
    result = engine.best_move(
        board,
        SearchLimits(depth=args.depth, movetime_ms=args.movetime),
        on_iteration=lambda info: print(format_info(board, info)),
    )
    if result.best_move is None:
        print(f"\nNo legal moves: {format_score(result.score)}")
    else:
        print(f"\nbestmove {board.san(result.best_move)} ({result.best_move.uci()})")


if __name__ == "__main__":
    main()
