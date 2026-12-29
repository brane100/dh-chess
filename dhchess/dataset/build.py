"""Build the training set: uv run python -m dhchess.dataset.build"""

from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dhchess.dataset.filters import FilterConfig
from dhchess.dataset.pgn_reader import open_pgn
from dhchess.dataset.positions import SamplingConfig, iter_game_positions

SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("ply", pa.int16()),
        ("fen", pa.string()),
        ("label", pa.float32()),
        ("white_elo", pa.int16()),
        ("black_elo", pa.int16()),
        ("eval_cp", pa.int32()),
        ("split", pa.string()),
    ]
)

@dataclass(frozen=True)
class BuildStats:
    source: str
    games_total: int
    games_kept: int
    positions: int
    seconds: float


def split_for(game_id: str, val_fraction: float = 0.1) -> str:
    digest = hashlib.sha256(game_id.encode()).hexdigest()
    number = int(digest, 16)
    return "val" if (number % 10_000) < val_fraction * 10_000 else "train"


def output_path(pgn_path: Path, out_dir: Path) -> Path:
    path_name = pgn_path.name.removesuffix(".zst").removesuffix(".pgn")
    return out_dir / f"{path_name}.parquet"


def build_file(
    pgn_path: Path,
    out_dir: Path,
    filters: FilterConfig,
    sampling: SamplingConfig,
    limit_games: int | None = None,
) -> BuildStats:
    start = time.perf_counter()
    games_total = 0
    games_kept = 0
    rows = []
    with open_pgn(pgn_path) as handle:
        for records in iter_game_positions(handle, filters, sampling):
            if limit_games is not None and games_total >= limit_games:
                break
            games_total += 1
            if games_total % 50_000 == 0:
                print(f"  {games_total} games read, {games_kept} kept")
            if records is None:
                continue
            games_kept += 1
            for record in records:
                row = asdict(record)
                row["split"] = split_for(record.game_id)
                rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), output_path(pgn_path, out_dir))
    seconds = time.perf_counter() - start
    return BuildStats(pgn_path.name, games_total, games_kept, len(rows), seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the training positions")
    parser.add_argument("--data", default="datasets")
    parser.add_argument("--out", default="datasets/positions")
    parser.add_argument("--limit-games", type=int)
    args = parser.parse_args()
    for pgn_path in sorted(Path(args.data).glob("*.pgn.zst")):
        print(pgn_path.name)
        stats = build_file(
            pgn_path, Path(args.out), FilterConfig(), SamplingConfig(), limit_games=args.limit_games
        )
        print(stats)


if __name__ == "__main__":
    main()
