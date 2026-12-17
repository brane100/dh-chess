"""Engine-vs-engine games: players, random openings and the single-game loop."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import chess
import chess.pgn
import chess.variant

from dhchess.board import KING_BLAST, capture_blast, new_board
from dhchess.engine import Engine, SearchLimits

DEFAULT_MAX_PLIES = 300


class IllegalMoveError(ValueError):
    """A player returned a move that isn't legal in the current position."""


# ============================================================ Commit 2: players


@runtime_checkable
class Player(Protocol):
    name: str

    def new_game(self) -> None: ...

    def choose_move(self, board: chess.variant.AtomicBoard) -> chess.Move: ...


class RandomPlayer:
    """Uniformly random legal moves. Seeded, so a match can be replayed exactly."""

    def __init__(self, seed: int | None = None, name: str = "random") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def new_game(self) -> None:
        pass

    def choose_move(self, board: chess.variant.AtomicBoard) -> chess.Move:
        return self._rng.choice(list(board.legal_moves))


class EnginePlayer:
    """Our search engine with a fixed depth and/or time per move."""

    def __init__(self, engine: Engine, limits: SearchLimits, name: str | None = None) -> None:
        self.engine = engine
        self.limits = limits
        self.name = name or engine.evaluator.name

    def new_game(self) -> None:
        self.engine.new_game()

    def choose_move(self, board: chess.variant.AtomicBoard) -> chess.Move:
        return self.engine.best_move(board, self.limits).best_move


# ============================================================ Commit 2: openings


def opening_is_playable(board: chess.variant.AtomicBoard) -> bool:
    """Not over, and the side to move can't explode the enemy king right away."""
    if board.is_game_over(claim_draw=True):
        return False
    return not any(
        capture_blast(board, move) >= KING_BLAST for move in board.generate_legal_captures()
    )


def random_opening(rng: random.Random, plies: int = 4, max_tries: int = 1000) -> list[chess.Move]:
    """`plies` random legal moves from the start position, retried until playable."""
    for _ in range(max_tries):
        board = new_board()
        moves: list[chess.Move] = []
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            board.push(move)
            moves.append(move)
            if board.is_game_over():
                break
        if len(moves) == plies and opening_is_playable(board):
            return moves
    raise RuntimeError(f"no playable {plies}-ply opening in {max_tries} tries")


# ============================================================ Commit 2: one game


@dataclass(slots=True)
class GameRecord:
    white: str
    black: str
    result: str  # "1-0", "0-1" or "1/2-1/2"
    termination: str  # e.g. "variant_loss", "checkmate", "threefold_repetition", "max_plies"
    opening: list[chess.Move]
    moves: list[chess.Move]  # the whole game from the start position, opening included
    seconds: float = 0.0

    @property
    def plies(self) -> int:
        return len(self.moves)

    def to_pgn(self, round_: int | str = "?") -> chess.pgn.Game:
        board = new_board()
        for move in self.moves:
            board.push(move)
        game = chess.pgn.Game.from_board(board)  # adds the moves, Variant and FEN headers
        game.headers["Event"] = "DH-Chess match"
        game.headers["Round"] = str(round_)
        game.headers["White"] = self.white
        game.headers["Black"] = self.black
        game.headers["Result"] = self.result
        game.headers["Termination"] = self.termination
        return game


def play_game(
    white: Player,
    black: Player,
    opening: Sequence[chess.Move] = (),
    max_plies: int = DEFAULT_MAX_PLIES,
) -> GameRecord:
    """Play one game. Cost: O(plies × search time per move)."""
    start = time.perf_counter()
    board = new_board()
    for move in opening:
        board.push(move)
    white.new_game()
    black.new_game()
    players = {chess.WHITE: white, chess.BLACK: black}

    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            termination = outcome.termination.name.lower()
            break
        if len(board.move_stack) >= max_plies:
            result, termination = "1/2-1/2", "max_plies"
            break
        player = players[board.turn]
        move = player.choose_move(board)
        if move is None or not board.is_legal(move):
            raise IllegalMoveError(f"{player.name} played {move} in {board.fen()}")
        board.push(move)

    return GameRecord(
        white=white.name,
        black=black.name,
        result=result,
        termination=termination,
        opening=list(opening),
        moves=list(board.move_stack),
        seconds=time.perf_counter() - start,
    )
