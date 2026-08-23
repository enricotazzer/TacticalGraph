"""360 freeze frames: the coordinate path, and the check that guards it.

The coordinate transform is the highest-risk part of Module 5 -- a mirrored pitch produces
features that look entirely plausible (a covered team-mate simply reads as open) and no
downstream metric would reveal it. These tests pin the transform and, more importantly, prove
the guard can detect the failure it exists for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.config import PITCH_LENGTH, PITCH_WIDTH
from tacticalgraph.data.freeze_frames import (
    _cell_relative_center,
    actor_alignment_error,
    to_spadl_coordinates,
)


def test_statsbomb_corners_map_to_spadl_corners():
    """StatsBomb is 120x80 with the origin top-left; SPADL is 105x68 bottom-left."""
    x, y = to_spadl_coordinates(np.array([1.0, 120.0]), np.array([1.0, 80.0]), 0.5)
    # Top-left in StatsBomb is the LEFT touchline at HIGH y in SPADL, because y inverts.
    assert x[0] == pytest.approx(0.4375, abs=1e-3)
    assert y[0] == pytest.approx(PITCH_WIDTH - 0.425, abs=1e-3)
    assert x[1] == pytest.approx(PITCH_LENGTH, abs=0.5)
    assert y[1] == pytest.approx(0.0, abs=0.5)


def test_the_y_axis_inverts_rather_than_merely_rescaling():
    """The failure that would otherwise pass a length check: right scale, wrong direction."""
    # Symmetric about the cell-adjusted centre (40.5, not 40), because StatsBomb coordinates
    # name a cell and the conversion takes that cell's midpoint.
    _, y = to_spadl_coordinates(np.array([60.0, 60.0]), np.array([20.5, 60.5]), 0.5)
    assert y[0] > PITCH_WIDTH / 2, "StatsBomb y=20.5 is near the top touchline -> high SPADL y"
    assert y[1] < PITCH_WIDTH / 2, "StatsBomb y=60.5 is near the bottom -> low SPADL y"
    assert y[0] + y[1] == pytest.approx(PITCH_WIDTH, abs=1e-6)


def test_cell_centre_follows_the_feeds_fidelity():
    """Whole numbers mean yard cells; any fraction means tenth-of-a-yard cells."""
    assert _cell_relative_center(np.array([60.0, 40.0])) == pytest.approx(0.5)
    assert _cell_relative_center(np.array([60.5, 40.0])) == pytest.approx(0.05)


def _aligned_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One event whose actor sits exactly on the action's start point."""
    frames = pd.DataFrame([
        {"game_id": 1, "original_event_id": "e1", "object_index": 0,
         "teammate": True, "actor": True, "keeper": False, "x": 40.0, "y": 30.0},
        {"game_id": 1, "original_event_id": "e1", "object_index": 1,
         "teammate": True, "actor": False, "keeper": False, "x": 55.0, "y": 20.0},
    ])
    actions = pd.DataFrame([
        {"original_event_id": "e1", "start_x": 40.0, "start_y": 30.0,
         "end_x": 55.0, "end_y": 20.0},
    ])
    return frames, actions


def test_actor_alignment_is_zero_when_the_transform_is_right():
    frames, actions = _aligned_fixture()
    error = actor_alignment_error(frames, actions)
    assert len(error) == 1
    assert error.iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_actor_alignment_detects_a_mirrored_frame():
    """The negative control, and the reason this check exists.

    StatsBomb already stores freeze frames from the attacking team's perspective, so applying
    SPADL's `play_left_to_right` flip on top of that double-flips every away-team frame. The
    first implementation here did exactly that and scored 50.7% within a metre -- half the data
    perfect, half mirrored. This test is that bug, in miniature: if the guard cannot see it, the
    guard is worthless.
    """
    frames, actions = _aligned_fixture()
    mirrored = frames.copy()
    mirrored["x"] = PITCH_LENGTH - mirrored["x"]
    mirrored["y"] = PITCH_WIDTH - mirrored["y"]

    error = actor_alignment_error(mirrored, actions)
    assert error.iloc[0] > 10.0, "a mirrored pitch must not pass the alignment check"


def test_alignment_is_empty_rather_than_raising_when_nothing_joins():
    frames, actions = _aligned_fixture()
    assert actor_alignment_error(frames, actions.assign(original_event_id="other")).empty
