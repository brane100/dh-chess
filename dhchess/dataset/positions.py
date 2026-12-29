"""Turn games into labelled training positions."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TextIO

import chess
import chess.pgn
from chess.variant import AtomicBoard

from dhchess.board import king_in_danger
from dhchess.dataset.filters import FilterConfig, parse_elo, passes_filter
from dhchess.dataset.pgn_reader import game_id_from_site

MATE_EVAL_CP = 10_000

@dataclass(frozen=True)
class PositionRecord:
    game_id: str
    ply: int
    fen: str
    label: float
    white_elo: int
    black_elo: int
    eval_cp: int | None
@dataclass(frozen=True)
class SamplingConfig:
    skip_plies: int = 8
    positions_per_game: int = 8
    skip_king_danger: bool = True


def parse_eval_comment(comment: str) -> int | None:
    if "[%eval " in comment:
        if "#-" in comment:
            return -1 * MATE_EVAL_CP
        if "#" in comment:
            return MATE_EVAL_CP
        return round(float(comment.split("[%eval ")[1].split("]")[0]) * 100)
    return None

def label_for(result: str, turn: chess.Color) -> float | None:
    if result == "1-0":
        return 1.0 if turn == chess.WHITE else 0.0
    if result == "0-1":
        return 1.0 if turn == chess.BLACK else 0.0
    return 0.5 if result == "1/2-1/2" else None

def iter_game_positions(
    handle: TextIO, filters: FilterConfig, sampling: SamplingConfig
) -> Iterator[list[PositionRecord] | None]:
    def make_builder() -> FilteredGameBuilder:
        return FilteredGameBuilder(filters)

    while (game := chess.pgn.read_game(handle, Visitor=make_builder)) is not None:
        if passes_filter(game.headers, filters):
            yield positions_from_game(game, sampling)
        else:
            yield None
class FilteredGameBuilder(chess.pgn.GameBuilder):
    """Builds a game, but skips the moves if the headers don't pass the filter."""

    def __init__(self, filters: FilterConfig) -> None:
        super().__init__()
        self.filters = filters

    def end_headers(self):
        if not passes_filter(self.game.headers, self.filters):
            return chess.pgn.SKIP
        return None

def positions_from_game(game: chess.pgn.Game, sampling: SamplingConfig) -> list[PositionRecord]:
    board = game.board()
    assert isinstance(board, AtomicBoard)
    candidates = []
    game_id = game_id_from_site(game.headers["Site"])
    comments = game.comments
    white_elo = parse_elo(game.headers["WhiteElo"])
    black_elo = parse_elo(game.headers["BlackElo"])
    assert white_elo is not None and black_elo is not None
    for ply, node in enumerate(game.mainline()):
        quiet = not (sampling.skip_king_danger and king_in_danger(board))
        if ply >= sampling.skip_plies and quiet:
            eval_cp = parse_eval_comment(" ".join(comments))
            if eval_cp is not None and board.turn == chess.BLACK:
                eval_cp = -eval_cp
            label = label_for(game.headers["Result"], board.turn)
            assert label is not None
            candidate = PositionRecord(
                game_id=game_id,
                ply=ply,
                fen=board.fen(),
                label=label,
                white_elo=white_elo,
                black_elo=black_elo,
                eval_cp=eval_cp
            )
            candidates.append(candidate)
        board.push(node.move)
        comments = node.comments
    count = min(sampling.positions_per_game, len(candidates))
    chosen = random.Random(game_id).sample(candidates, count)
    return sorted(chosen, key=lambda record: record.ply)
