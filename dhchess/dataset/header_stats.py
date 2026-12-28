"""Header statistics: uv run python -m dhchess.dataset.header_stats <file>"""

from __future__ import annotations

import argparse
from collections import Counter

from dhchess.dataset.filters import FilterConfig, parse_base_seconds, parse_elo, passes_filter
from dhchess.dataset.pgn_reader import iter_headers, open_pgn

MIN_ELOS = (1400, 1500, 1600, 1700, 1800, 1900, 2000)
MIN_BASES = (60, 180)


def base_bucket(seconds: int | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return "<60"
    if seconds < 180:
        return "60-179"
    if seconds < 600:
        return "180-599"
    return ">=600"

def elo_bucket(elo: int | None) -> str:
    if elo is None:
        return "unknown"
    if elo < 1400:
        return "<1400"
    if elo < 1600:
        return "1400-1599"
    if elo < 1800:
        return "1600-1799"
    if elo < 2000:
        return "1800-1999"
    if elo < 2200:
        return "2000-2199"
    return ">=2200"

def make_configs() -> dict[tuple[int, int], FilterConfig]:
    config = {}
    for i in MIN_ELOS:
        for j in MIN_BASES:
            config[(i,j)] = FilterConfig(i,j)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Header statistics for one PGN file")
    parser.add_argument("path")
    args = parser.parse_args()      # args.path = file name in the command
    total = 0
    endings = Counter()
    times = Counter()
    ratings = Counter()
    grid = Counter()
    configs = make_configs()
    with open_pgn(args.path) as handle:
        for headers in iter_headers(handle):
            total += 1
            endings[headers.get("Termination")] += 1
            seconds = parse_base_seconds(headers.get("TimeControl"))
            times[base_bucket(seconds)] += 1
            white = parse_elo(headers.get("WhiteElo"))
            black = parse_elo(headers.get("BlackElo"))
            if white is None or black is None:
                ratings["unknown"] += 1
            else:
                ratings[elo_bucket(min(white, black))] += 1
            for key, config in configs.items():
                if passes_filter(headers, config):
                    grid[key] += 1
    print(total)
    for min_elo in MIN_ELOS:
        print(min_elo, grid[(min_elo, 60)], grid[(min_elo, 180)])
    print(endings.most_common())
    print(times.most_common())
    print(ratings.most_common())


if __name__ == "__main__":
    main()
