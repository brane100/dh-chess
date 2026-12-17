from __future__ import annotations

import math
from dataclasses import dataclass

Z_95 = 1.96


def elo_from_score(score: float) -> float:
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be in [0, 1]")
    if score == 0.0:
        return -math.inf
    if score == 1.0:
        return math.inf
    return -400.0 * math.log10(1 / score - 1)


@dataclass(frozen=True, slots=True)
class MatchStats:
    wins: int
    draws: int
    losses: int
    games: int
    score: float
    elo: float
    elo_low: float
    elo_high: float
    los: float


def match_stats(wins: int, draws: int, losses: int) -> MatchStats:
    if wins < 0 or draws < 0 or losses < 0:
        raise ValueError("counts must be >= 0")
    n = wins + draws + losses
    if n == 0:
        raise ValueError("No games")

    score = (wins + 0.5 * draws) / n
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * (0 - score) ** 2) / n
    se = math.sqrt(var / n)

    low = min(max(score - Z_95 * se, 0.0), 1.0)
    high = max(min(score + Z_95 * se, 1.0), 0.0)

    decisive = wins + losses
    los = 0.5 if decisive == 0 else 0.5 * (1 + math.erf((wins - losses) / math.sqrt(2 * decisive)))

    return MatchStats(
        wins,
        draws,
        losses,
        n,
        score,
        elo_from_score(score),
        elo_from_score(low),
        elo_from_score(high),
        los,
    )


def _fmt_elo(x: float) -> str:
    if math.isfinite(x):
        return f"{x:+.0f}"  # signed whole number, e.g. +108
    return "+inf" if x > 0 else "-inf"


def format_stats(s: MatchStats) -> str:
    return (
        f"+{s.wins} ={s.draws} -{s.losses} ({s.games} games)  "
        f"score {100 * s.score:.1f}%  "
        f"Elo {_fmt_elo(s.elo)} [{_fmt_elo(s.elo_low)}, {_fmt_elo(s.elo_high)}] 95% CI  "
        f"LOS {100 * s.los:.1f}%"
    )
