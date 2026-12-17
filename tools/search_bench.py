"""Search ablation benchmark: how much do the TT and move ordering save?

Runs a fixed-depth search on fixed positions with each feature switched on/off
and prints nodes, time and nodes/second. Alpha-beta is O(b^d) with random move
order and about O(b^(d/2)) with perfect order, so the node counts show directly
how good the ordering is. Scores must match across configs (quiescence on).

Usage:
    uv run python tools/search_bench.py --depth 4
    uv run python tools/search_bench.py --depth 3 --configs full no-tt no-ordering bare
"""

from __future__ import annotations

import argparse
import platform

import chess
import chess.variant

from dhchess.board import format_score, new_board
from dhchess.eval.material import MaterialEvaluator
from dhchess.search import SearchConfig, Searcher

POSITIONS: dict[str, str] = {
    "start": chess.variant.AtomicBoard.starting_fen,
    "mid-1": "r1bqkb1r/p1p1pppp/2np3n/1p4Q1/1P1PP3/7P/P1P2PPR/RNB1KBN1 b Qkq - 3 7",
    "mid-2": "rnb1k2r/pp1p1p1p/2p2qpn/2b1p3/1P4PP/4P3/P1PP1P2/RNBQKBNR w KQkq - 1 8",
    "mid-3": "rnbk2nr/pppp1pN1/4p2p/6p1/1bB4q/2P1P1P1/PP1P1P1P/RNBQK2R b KQ - 3 8",
    "mid-4": "rnb1kbr1/pp1p1p1p/2p2qpn/4p3/1P4PP/3BPP2/P1PP3R/RNBQK1N1 b Qq - 4 10",
}

CONFIGS: dict[str, SearchConfig] = {
    "full": SearchConfig(),
    "no-tt": SearchConfig(use_tt=False),
    "no-ordering": SearchConfig(use_ordering=False),
    "bare": SearchConfig(use_tt=False, use_ordering=False),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=["full", "no-tt"])
    args = parser.parse_args()

    evaluator = MaterialEvaluator()
    print(f"python {platform.python_version()} | depth {args.depth}\n")
    header = (
        f"{'position':8s} {'config':12s} {'nodes':>10s} {'time':>8s} {'nps':>8s}  score      best"
    )
    print(header)
    print("-" * len(header))
    totals = {name: [0, 0.0] for name in args.configs}
    for pos_name, fen in POSITIONS.items():
        for config_name in args.configs:
            board = new_board(fen)
            result = Searcher(evaluator, CONFIGS[config_name]).search(board, depth=args.depth)
            totals[config_name][0] += result.nodes
            totals[config_name][1] += result.elapsed
            best = board.san(result.best_move) if result.best_move else "-"
            print(
                f"{pos_name:8s} {config_name:12s} {result.nodes:>10,} {result.elapsed:>7.2f}s "
                f"{result.nps:>8,}  {format_score(result.score):9s}  {best}"
            )
        print()
    print("totals")
    for config_name, (nodes, seconds) in totals.items():
        print(f"  {config_name:12s} {nodes:>10,} nodes {seconds:8.2f}s")


if __name__ == "__main__":
    main()
