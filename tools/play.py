"""Play Atomic against the engine in the terminal.

    uv run python tools/play.py                    # you play White, 2 s per engine move
    uv run python tools/play.py --color black --movetime 5000

Enter moves in SAN (Nf3, exd5, O-O) or UCI (g1f3). Commands: undo, fen, quit.
"""

from __future__ import annotations

import argparse

import chess
import chess.variant

from dhchess.board import format_score, new_board
from dhchess.engine import Engine, SearchLimits, format_info


def describe_outcome(board: chess.variant.AtomicBoard) -> str:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return ""
    winner = {chess.WHITE: "White wins", chess.BLACK: "Black wins", None: "Draw"}[outcome.winner]
    return f"{winner} ({outcome.termination.name.lower().replace('_', ' ')}) {outcome.result()}"


def read_move(board: chess.variant.AtomicBoard) -> chess.Move | str:
    while True:
        text = input("your move> ").strip()
        if text in {"quit", "undo", "fen"}:
            return text
        for parse in (board.parse_san, board.parse_uci):
            try:
                return parse(text)
            except ValueError:
                continue
        legal = " ".join(board.san(m) for m in board.legal_moves)
        print(f"  not a legal move. Legal: {legal}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Atomic against DH-Chess")
    parser.add_argument("--color", choices=["white", "black"], default="white")
    parser.add_argument("--movetime", type=int, default=2000, help="engine ms per move")
    parser.add_argument("--fen", default=None)
    args = parser.parse_args()

    board = new_board(args.fen)
    human = chess.WHITE if args.color == "white" else chess.BLACK
    engine = Engine()
    limits = SearchLimits(movetime_ms=args.movetime)

    while not board.is_game_over(claim_draw=True):
        print(f"\n{board}\n")
        if board.turn == human:
            move = read_move(board)
            if move == "quit":
                return
            if move == "fen":
                print(board.fen())
                continue
            if move == "undo":
                for _ in range(2 if len(board.move_stack) >= 2 else len(board.move_stack)):
                    board.pop()
                continue
            board.push(move)
        else:
            result = engine.best_move(
                board, limits, on_iteration=lambda info: print("  " + format_info(board, info))
            )
            print(f"engine plays {board.san(result.best_move)}  ({format_score(result.score)})")
            board.push(result.best_move)

    print(f"\n{board}\n\n{describe_outcome(board)}")


if __name__ == "__main__":
    main()
