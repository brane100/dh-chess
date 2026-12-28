"""Turn games into labelled training positions."""

from __future__ import annotations

from dataclasses import dataclass

import chess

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
