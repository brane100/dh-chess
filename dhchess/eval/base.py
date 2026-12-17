"""Evaluator contract shared by the hand-crafted baseline and the ML evaluator."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import chess.variant


@runtime_checkable
class Evaluator(Protocol):
    """Static evaluation of a quiet position.

    Contract:
    * Returns an int on a centipawn-like scale from the **side to move's** point
      of view (positive = good for the player about to move).
    * Never returns a value with |score| > 20_000, so it can't be confused with
      the search's mate scores (search.MATE_BOUND = 29_000).
    * Must not modify the board.
    * Is called at every leaf of the search, so it must be fast: the plan's
      budget is <= 100 microseconds per call for the ML evaluator.
    """

    name: str

    def evaluate(self, board: chess.variant.AtomicBoard) -> int: ...
