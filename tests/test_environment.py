"""Environment smoke tests.

They check the assumptions the plan rests on before any engine code exists:

* python-chess implements Atomic explosions and variant game end.
* LightGBM's cross_entropy objective accepts fractional labels (draw = 0.5),
  and its raw margin is the logit the search will use as the evaluation.
* lleaves compiles that model and reproduces LightGBM's predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import chess.variant
import numpy as np
import pytest


def test_python_version() -> None:
    assert sys.version_info >= (3, 11)


def test_atomic_capture_explodes_king() -> None:
    board = chess.variant.AtomicBoard()
    for san in ("Nf3", "e6", "Ne5", "a6", "Nxd7"):
        board.push_san(san)

    # The blast on d7 removes the captured pawn, the capturing knight and every
    # non-pawn piece in the 3x3 radius: bishop c8, queen d8, king e8.
    for square in (chess.D7, chess.E5, chess.C8, chess.D8, chess.E8):
        assert board.piece_at(square) is None, chess.square_name(square)

    # Pawns inside the radius survive unless they were the captured piece.
    assert board.piece_at(chess.C7) == chess.Piece(chess.PAWN, chess.BLACK)
    assert board.piece_at(chess.E6) == chess.Piece(chess.PAWN, chess.BLACK)

    assert board.king(chess.BLACK) is None
    assert board.is_variant_end()
    assert board.is_variant_loss()  # from the side to move (Black)
    outcome = board.outcome()
    assert outcome is not None and outcome.winner == chess.WHITE


def _train_tiny_model(lgb, tmp_path: Path) -> tuple[object, np.ndarray, Path]:
    """Train a small cross_entropy model on synthetic {0, 0.5, 1} labels."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(4000, 8)).astype(np.float32)
    logits = 1.5 * features[:, 0] - features[:, 1]
    labels = np.where(logits > 0.5, 1.0, np.where(logits < -0.5, 0.0, 0.5))

    booster = lgb.train(
        {"objective": "cross_entropy", "num_leaves": 15, "learning_rate": 0.1, "verbose": -1},
        lgb.Dataset(features, label=labels),
        num_boost_round=50,
    )
    model_path = tmp_path / "model.txt"
    booster.save_model(str(model_path))
    return booster, features, model_path


def test_lightgbm_cross_entropy_raw_margin(tmp_path: Path) -> None:
    lgb = pytest.importorskip("lightgbm")
    booster, features, _ = _train_tiny_model(lgb, tmp_path)

    sample = features[:256]
    prob = booster.predict(sample)
    raw = booster.predict(sample, raw_score=True)

    # predict() is sigmoid(raw margin); the search uses the raw margin directly.
    np.testing.assert_allclose(prob, 1.0 / (1.0 + np.exp(-raw)), rtol=1e-6)
    true_logits = 1.5 * sample[:, 0] - sample[:, 1]
    assert np.corrcoef(raw, true_logits)[0, 1] > 0.9


@pytest.mark.skipif(sys.platform == "win32", reason="lleaves supports Linux and macOS only")
def test_lleaves_matches_lightgbm(tmp_path: Path) -> None:
    lgb = pytest.importorskip("lightgbm")
    lleaves = pytest.importorskip("lleaves")
    booster, features, model_path = _train_tiny_model(lgb, tmp_path)

    compiled = lleaves.Model(model_file=str(model_path))
    compiled.compile(cache=str(tmp_path / "model.compiled"))

    sample = features[:256].astype(np.float64)
    np.testing.assert_allclose(
        compiled.predict(sample, n_jobs=1), booster.predict(sample), rtol=1e-5, atol=1e-8
    )
