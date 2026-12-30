"""Tests for dhchess/dataset/report.py."""

import pandas as pd

from dhchess.dataset.report import summarize


def make_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1", "g2", "g2", "g3", "g3", "g4"],
            "ply": [8, 9, 10, 8, 12, 11, 14, 20],
            "label": [1.0, 0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 1.0],
            "white_elo": [1500, 1500, 1500, 1900, 1900, 1700, 1700, 1800],
            "black_elo": [1550, 1550, 1550, 1600, 1600, 1750, 1750, 1850],
            "eval_cp": [30, None, None, None, None, None, None, -120],
            "split": ["train"] * 7 + ["val"],
        }
    )


def test_summarize() -> None:
    result = summarize(make_table())
    assert result["rows"] == 8
    assert result["games"] == 4
    assert result["positions_per_game"] == 2
    assert result["label_share"] == {1.0: 0.5,  0.0:0.25, 0.5: 0.25}
    assert result["eval_coverage"] == 0.25
    assert result["ply_median"] == 10.5
    assert result["elo_median"] == 1600
    assert result["split_rows"] == {"train": 7, "val": 1}
    assert result["games_in_both_splits"] == 0


def test_finds_a_game_in_both_splits() -> None:
    table = make_table()
    table.loc[0, "split"] = "val"
    assert summarize(table)["games_in_both_splits"] == 1
