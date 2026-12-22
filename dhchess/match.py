"""Engine-vs-engine matches: players, random openings, games, paired matches, CLI.

uv run python -m dhchess.match --a material --b random --games 20 --movetime 100
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import chess
import chess.pgn
import chess.variant

from dhchess.board import KING_BLAST, capture_blast, new_board
from dhchess.engine import Engine, SearchLimits
from dhchess.stats import MatchStats, format_stats, match_stats

DEFAULT_MAX_PLIES = 300


class IllegalMoveError(ValueError):
    """A player returned a move that isn't legal in the current position."""


# ---------------------------------------------------------------- players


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
        move = self.engine.best_move(board, self.limits).best_move
        if move is None:
            raise RuntimeError(f"{self.name} found no move in {board.fen()}")
        return move


# ---------------------------------------------------------------- random openings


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


# ---------------------------------------------------------------- playing one game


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


# ---------------------------------------------------------------- scoring a match


def tally(records: Sequence[GameRecord], name: str) -> tuple[int, int, int]:
    """Wins, draws, losses from `name`'s point of view, whichever color it had."""
    wins = draws = losses = 0
    for record in records:
        if record.result == "1/2-1/2":
            if name not in (record.white, record.black):
                raise ValueError(f"{name!r} did not play {record.white} vs {record.black}")
            draws += 1
            continue
        if record.white == name:
            won = record.result == "1-0"
        elif record.black == name:
            won = record.result == "0-1"
        else:
            raise ValueError(f"{name!r} did not play {record.white} vs {record.black}")
        if won:
            wins += 1
        else:
            losses += 1
    return wins, draws, losses


@dataclass(slots=True)
class MatchResult:
    player_a: str
    player_b: str
    records: list[GameRecord] = field(default_factory=list)

    def stats(self) -> MatchStats:
        return match_stats(*tally(self.records, self.player_a))


# ---------------------------------------------------------------- running a match


def run_match(
    player_a: Player,
    player_b: Player,
    games: int,
    seed: int = 0,
    opening_plies: int = 4,
    max_plies: int = DEFAULT_MAX_PLIES,
    on_game: Callable[[int, GameRecord], None] | None = None,
) -> MatchResult:
    """Each random opening is played twice, once with each color, to cancel its bias."""
    if games < 2 or games % 2 != 0:
        raise ValueError("games must be even and >= 2")
    if player_a.name == player_b.name:
        raise ValueError("players need different names")

    rng = random.Random(seed)
    result = MatchResult(player_a.name, player_b.name)
    for _ in range(games // 2):
        opening = random_opening(rng, opening_plies)
        for white, black in ((player_a, player_b), (player_b, player_a)):
            record = play_game(white, black, opening, max_plies)
            result.records.append(record)
            if on_game is not None:
                on_game(len(result.records), record)
    return result


# ---------------------------------------------------------------- command line

PLAYER_KINDS = ("heuristic", "material", "random")


def make_player(kind: str, limits: SearchLimits, seed: int) -> Player:
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "material":
        from dhchess.eval.material import MaterialEvaluator

        return EnginePlayer(Engine(MaterialEvaluator()), limits)
    if kind == "heuristic":
        from dhchess.eval.heuristic import HeuristicEvaluator

        return EnginePlayer(Engine(HeuristicEvaluator()), limits)

    raise ValueError(f"unknown player kind {kind!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play an engine-vs-engine Atomic match")
    parser.add_argument("--a", required=True, choices=PLAYER_KINDS)
    parser.add_argument("--b", required=True, choices=PLAYER_KINDS)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--movetime", type=int, default=None, help="milliseconds per move")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--pgn", type=Path, default=None, help="write every game here")
    args = parser.parse_args(argv)
    if args.movetime is None and args.depth is None:
        args.movetime = 100

    limits = SearchLimits(depth=args.depth, movetime_ms=args.movetime)
    player_a = make_player(args.a, limits, args.seed + 1)
    player_b = make_player(args.b, limits, args.seed + 2)
    if player_a.name == player_b.name:
        player_b.name = player_b.name + "-b"

    pgn_file = None
    if args.pgn is not None:
        args.pgn.parent.mkdir(parents=True, exist_ok=True)
        pgn_file = args.pgn.open("w", encoding="utf-8")

    finished: list[GameRecord] = []

    def on_game(index: int, record: GameRecord) -> None:
        finished.append(record)
        wins, draws, losses = tally(finished, player_a.name)
        print(
            f"game {index:3d}  {record.white:>10} - {record.black:<10} {record.result:7} "
            f"{record.termination:22} {record.plies:3d} plies {record.seconds:6.1f}s   "
            f"{player_a.name}: +{wins} ={draws} -{losses}",
            flush=True,
        )
        if pgn_file is not None:
            print(record.to_pgn(index), file=pgn_file, end="\n\n", flush=True)

    start = time.perf_counter()
    try:
        result = run_match(
            player_a, player_b, args.games, args.seed, max_plies=args.max_plies, on_game=on_game
        )
    finally:
        if pgn_file is not None:
            pgn_file.close()
    print(
        f"\n{player_a.name} vs {player_b.name}: {format_stats(result.stats())}  "
        f"({time.perf_counter() - start:.0f} s)"
    )


if __name__ == "__main__":
    main()
