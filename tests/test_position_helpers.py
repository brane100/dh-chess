"""Commit 3.3a acceptance tests: the small helpers in dhchess/dataset/positions.py."""

from __future__ import annotations

import chess
import pytest

from dhchess.dataset.positions import MATE_EVAL_CP, label_for, parse_eval_comment


@pytest.mark.parametrize(
    ("result", "turn", "expected"),
    [
        ("1-0", chess.WHITE, 1.0), ("1-0", chess.BLACK, 0.0),
        ("0-1", chess.WHITE, 0.0), ("0-1", chess.BLACK, 1.0),
        ("1/2-1/2", chess.WHITE, 0.5), ("1/2-1/2", chess.BLACK, 0.5),
        ("*", chess.WHITE, None),
    ],
)
def test_label_for_is_from_side_to_move(result: str, turn: bool, expected: float | None) -> None:
    assert label_for(result, turn) == expected


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("[%eval 0.32] [%clk 0:02:59]", 32),
        ("[%eval -1.13] [%clk 0:02:59]", -113),
        ("[%eval 12.4]", 1240),
        ("[%clk 0:01:00] [%eval 0.0]", 0),
        ("[%eval #3]", MATE_EVAL_CP),
        ("[%eval #-2] [%clk 0:00:10]", -MATE_EVAL_CP),
        ("[%clk 0:01:00]", None),
        ("great move!", None),
    ],
)
def test_parse_eval_comment(comment: str, expected: int | None) -> None:
    assert parse_eval_comment(comment) == expected
