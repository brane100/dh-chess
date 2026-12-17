"""Raw Atomic move-generation throughput (perft).

Search can never run faster than python-chess can generate, push and pop moves,
so this number is the ceiling on nodes/second before any evaluation cost is added.
Complexity: O(b^d) leaves with b ~ 30-40 in Atomic middlegames; each leaf costs
one legal-move generation at the parent plus one push/pop pair.

Usage:
    python tools/perft_bench.py --depth 3
"""

from __future__ import annotations

import argparse
import platform
import time

import chess
import chess.variant

POSITIONS: dict[str, str] = {
    "startpos": chess.variant.AtomicBoard.starting_fen,
    "kiwipete": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
}


def perft(board: chess.variant.AtomicBoard, depth: int) -> int:
    """Count leaf nodes at `depth` plies using push/pop (no board copies)."""
    if depth == 0:
        return 1
    nodes = 0
    for move in board.legal_moves:
        board.push(move)
        nodes += perft(board, depth - 1)
        board.pop()
    return nodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Atomic perft throughput benchmark")
    parser.add_argument("--depth", type=int, default=3, help="maximum perft depth (default 3)")
    args = parser.parse_args()

    print(
        f"python {platform.python_version()} | python-chess {chess.__version__} | "
        f"{platform.system()} {platform.machine()}"
    )
    for name, fen in POSITIONS.items():
        board = chess.variant.AtomicBoard(fen)
        for depth in range(1, args.depth + 1):
            start = time.perf_counter()
            leaves = perft(board, depth)
            elapsed = time.perf_counter() - start
            rate = leaves / elapsed if elapsed > 0 else float("inf")
            print(
                f"{name:9s} d={depth}  leaves={leaves:>10,}  "
                f"time={elapsed:7.3f}s  rate={rate:>10,.0f} leaves/s"
            )


if __name__ == "__main__":
    main()
