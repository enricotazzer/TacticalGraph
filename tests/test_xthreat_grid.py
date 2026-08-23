"""The xT surface accessor, whose only real risk is reading the grid with the axes swapped.

`socceraction` stores the surface as `grid[w - 1 - yj, xi]` -- row 0 is the *top* of the pitch.
An implementation that indexes `[xi, yj]` returns a plausible probability from the wrong cell for
every lookup, so no aggregate looks wrong and the error surfaces as a modelling result.
"""

from __future__ import annotations

import numpy as np
import pytest

from tacticalgraph.config import PITCH_LENGTH, PITCH_WIDTH
from tacticalgraph.features.xthreat import xt_at


def _ramp_grid(length: int = 16, width: int = 12) -> np.ndarray:
    """A surface that increases toward the opponent goal, like a real xT surface does."""
    return np.tile(np.arange(length, dtype=float), (width, 1))


def test_value_increases_toward_the_opponent_goal():
    grid = _ramp_grid()
    near, far = xt_at(grid, np.array([1.0, 100.0]), np.array([34.0, 34.0]))
    assert far > near


def test_row_order_matches_socceractions_own_convention():
    """Distinct value per y-band, so a swapped or unflipped axis returns a different number."""
    grid = np.zeros((12, 16))
    grid[0, :] = 99.0  # row 0 is the top of the pitch, i.e. the largest y
    assert xt_at(grid, np.array([50.0]), np.array([PITCH_WIDTH - 0.1]))[0] == pytest.approx(99.0)
    assert xt_at(grid, np.array([50.0]), np.array([0.1]))[0] == pytest.approx(0.0)


def test_off_pitch_coordinates_are_clamped_rather_than_dropped():
    """SPADL end locations sit fractionally outside the touchline; rejecting them would bias the
    sample toward the middle of the pitch."""
    grid = _ramp_grid()
    values = xt_at(
        grid,
        np.array([-5.0, PITCH_LENGTH + 5.0]),
        np.array([-2.0, PITCH_WIDTH + 2.0]),
    )
    assert np.isfinite(values).all()
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(15.0)


def test_a_location_and_the_cell_it_falls_in_agree():
    """Nearest-cell, not interpolated: two points in the same cell must get the same value, or a
    candidate's reward would not be comparable to `fit_xthreat`'s rating of the same pass."""
    grid = np.random.default_rng(0).uniform(size=(12, 16))
    cell_width = PITCH_LENGTH / 16
    left, right = xt_at(grid, np.array([cell_width * 3 + 0.1, cell_width * 4 - 0.1]), np.array([34.0, 34.0]))
    assert left == pytest.approx(right)
