"""Rules that decide which games are good enough to learn from."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class FilterConfig:
    min_elo: int = 1800
    min_base_seconds: int = 180
    allowed_terminations: frozenset[str] = frozenset({"Normal"})


def parse_elo(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError):
        return None


def parse_base_seconds(time_control: str | None) -> int | None:
    if time_control is None:
        return None
    return parse_elo(time_control.split("+")[0])


def passes_filter(headers: Mapping[str, str], config: FilterConfig) -> bool:
    if headers.get("Variant") != "Atomic":
        return False
    if headers.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return False
    if headers.get("Termination") not in config.allowed_terminations:
        return False
    time_control = parse_base_seconds(headers.get("TimeControl"))
    if time_control is None or time_control < config.min_base_seconds:
        return False
    white_elo = parse_elo(headers.get("WhiteElo"))
    black_elo = parse_elo(headers.get("BlackElo"))
    if white_elo is None or white_elo < config.min_elo:
        return False
    return black_elo is not None and black_elo >= config.min_elo # last check, return directly
