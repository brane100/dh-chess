"""Phase 2.1 acceptance tests: score -> Elo difference with a 95% confidence interval.

Model: each game scores 1, 0.5 or 0 for player A. The match score s is the mean.
The 95% interval is s +/- 1.96 * sqrt(var / n), where var is the per-game variance
of the observed results, clamped to [0, 1], then mapped through elo_from_score.
"""

from __future__ import annotations

import math

import pytest  # pyright: ignore[reportMissingImports]

from dhchess.stats import MatchStats, elo_from_score, format_stats, match_stats

# ---------------------------------------------------------------- elo_from_score


@pytest.mark.parametrize(
    ("score", "elo"),
    [(0.5, 0.0), (0.75, 190.848), (0.64, 99.951), (0.25, -190.848), (0.9, 381.697)],
)
def test_elo_from_score_known_values(score: float, elo: float) -> None:
    assert elo_from_score(score) == pytest.approx(elo, abs=1e-3)


@pytest.mark.parametrize("score", [0.01, 0.1, 0.3, 0.45, 0.6, 0.99])
def test_elo_from_score_is_antisymmetric(score: float) -> None:
    assert elo_from_score(1 - score) == pytest.approx(-elo_from_score(score), abs=1e-9)


def test_elo_from_score_is_increasing() -> None:
    values = [elo_from_score(s / 100) for s in range(1, 100)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


def test_elo_from_score_extremes_are_infinite() -> None:
    assert elo_from_score(1.0) == math.inf
    assert elo_from_score(0.0) == -math.inf


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2.0])
def test_elo_from_score_rejects_out_of_range(bad: float) -> None:
    with pytest.raises(ValueError):
        elo_from_score(bad)


# ---------------------------------------------------------------- match_stats


def test_match_stats_counts_and_score() -> None:
    s = match_stats(30, 40, 30)
    assert isinstance(s, MatchStats)
    assert (s.wins, s.draws, s.losses, s.games) == (30, 40, 30, 100)
    assert s.score == pytest.approx(0.5)
    assert s.elo == pytest.approx(0.0, abs=1e-9)


def test_match_stats_interval_known_value() -> None:
    # 40 wins, 20 draws, 40 losses: var = (40*0.25 + 40*0.25) / 100 = 0.2,
    # se = sqrt(0.2 / 100) = 0.04472, interval = 0.5 +/- 0.08765.
    s = match_stats(40, 20, 40)
    assert s.elo_low == pytest.approx(-61.54, abs=0.05)
    assert s.elo_high == pytest.approx(61.54, abs=0.05)


def test_match_stats_interval_asymmetric_case() -> None:
    # 55 wins, 20 draws, 25 losses: s = 0.65,
    # var = (55*0.35^2 + 20*0.15^2 + 25*0.65^2) / 100 = 0.1775, interval = 0.65 +/- 0.08258.
    s = match_stats(55, 20, 25)
    assert s.score == pytest.approx(0.65)
    assert s.elo == pytest.approx(107.54, abs=0.05)
    assert s.elo_low == pytest.approx(47.14, abs=0.05)
    assert s.elo_high == pytest.approx(175.06, abs=0.05)


def test_draws_shrink_the_interval() -> None:
    # Same score (50%), same number of games, more draws -> less variance.
    decisive = match_stats(50, 0, 50)
    drawish = match_stats(10, 80, 10)
    assert (drawish.elo_high - drawish.elo_low) < (decisive.elo_high - decisive.elo_low)


def test_more_games_shrink_the_interval() -> None:
    small = match_stats(6, 2, 2)
    large = match_stats(60, 20, 20)
    assert large.elo == pytest.approx(small.elo)
    assert (large.elo_high - large.elo_low) < (small.elo_high - small.elo_low)


def test_interval_contains_estimate() -> None:
    for counts in [
        (1, 0, 0),
        (3, 1, 6),
        (12, 30, 8),
        (70, 10, 20),
        (0, 5, 0),
        (9, 0, 1),
        (1, 0, 9),
    ]:
        s = match_stats(*counts)
        assert s.elo_low <= s.elo <= s.elo_high


def test_all_wins_gives_infinite_elo_without_crashing() -> None:
    s = match_stats(10, 0, 0)
    assert s.score == 1.0
    assert s.elo == math.inf


def test_all_draws_gives_zero_width_interval() -> None:
    s = match_stats(0, 10, 0)
    assert s.elo == s.elo_low == s.elo_high == pytest.approx(0.0, abs=1e-9)


def test_likelihood_of_superiority() -> None:
    # LOS = 0.5 * (1 + erf((W - L) / sqrt(2 * (W + L)))); draws don't count.
    assert match_stats(10, 5, 10).los == pytest.approx(0.5)
    assert match_stats(30, 0, 20).los == pytest.approx(0.92135, abs=1e-4)
    assert match_stats(30, 20, 20).los == pytest.approx(0.92135, abs=1e-4)  # draws ignored
    assert match_stats(20, 0, 30).los == pytest.approx(1 - 0.92135, abs=1e-4)
    assert match_stats(0, 7, 0).los == pytest.approx(0.5)


@pytest.mark.parametrize("counts", [(0, 0, 0), (-1, 2, 3), (1, -2, 3), (1, 2, -3)])
def test_match_stats_rejects_bad_counts(counts: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        match_stats(*counts)


def test_format_stats_mentions_the_key_numbers() -> None:
    text = format_stats(match_stats(55, 20, 25))
    for part in ("55", "20", "25", "65.0%", "+108"):
        assert part in text, f"{part!r} missing from {text!r}"
    text = format_stats(match_stats(10, 0, 0))
    assert "inf" in text
