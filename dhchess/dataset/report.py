"""Describe the training set: uv run python -m dhchess.dataset.report"""

from __future__ import annotations

import argparse

import pandas as pd


def summarize(table: pd.DataFrame) -> dict:
    weaker = table[["white_elo", "black_elo"]].min(axis=1)
    splits_per_game = table.groupby("game_id")["split"].nunique()
    rows = len(table)
    games = len(splits_per_game)
    label_share = table["label"].value_counts(normalize=True).to_dict()
    eval_coverage = table["eval_cp"].notna().mean()
    ply_median = table["ply"].median()
    elo_median = weaker.median()
    split_rows = table["split"].value_counts().to_dict()

    return {"rows": rows,
            "games": games,
            "positions_per_game": rows / games,
            "label_share": label_share,
            "eval_coverage": eval_coverage,
            "ply_median": ply_median,
            "elo_median": elo_median,
            "split_rows": split_rows,
            "games_in_both_splits": int((splits_per_game > 1).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe the training positions")
    parser.add_argument("folder", nargs="?", default="datasets/positions")
    args = parser.parse_args()
    for name, value in summarize(pd.read_parquet(args.folder)).items():
        print(name, value)


if __name__ == "__main__":
    main()
