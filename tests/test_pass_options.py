"""Pass features derived from freeze frames.

The lane geometry is the part worth pinning: "is an opponent in the way" has to mean *between*
the two players, and the obvious implementation (perpendicular distance to the infinite line)
counts a defender standing behind the passer as blocking the pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.config import PITCH_LENGTH, PITCH_WIDTH
from tacticalgraph.features.pass_options import (
    EVENT_FEATURES,
    FEATURE_SETS,
    FRAME_FEATURES,
    PRE_PASS_FEATURE_SETS,
    _distance_to_segment,
    pass_candidates,
    pass_completion_features,
)


def test_distance_to_segment_measures_perpendicular_distance():
    points = np.array([[5.0, 3.0]])
    distance, along = _distance_to_segment(points, np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert distance[0] == pytest.approx(3.0)
    assert along[0] == pytest.approx(0.5)


def test_a_point_behind_the_passer_is_measured_from_the_passer():
    """The clamp is what makes 'in the lane' mean between the two players.

    Without it, an opponent 3 m behind the passer projects onto the extended line at distance 0
    and reads as standing in the passing lane.
    """
    points = np.array([[-3.0, 0.0]])
    distance, along = _distance_to_segment(points, np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert along[0] == pytest.approx(0.0)
    assert distance[0] == pytest.approx(3.0)


def test_zero_length_pass_does_not_divide_by_zero():
    points = np.array([[3.0, 5.0]])
    distance, along = _distance_to_segment(points, np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert distance[0] == pytest.approx(5.0), "falls back to the distance from the start point"
    assert along[0] == pytest.approx(0.0)


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One completed pass and one incomplete pass, each with a frame.

    Event 1: a defender stands directly between passer and target.
    Event 2: the same geometry with the defender behind the passer instead.
    """
    actions = pd.DataFrame([
        {"game_id": 1, "original_event_id": "e1", "team_id": 7, "player_id": 10,
         "type_name": "pass", "result_name": "success", "period_id": 1,
         "start_x": 40.0, "start_y": 34.0, "end_x": 60.0, "end_y": 34.0},
        {"game_id": 1, "original_event_id": "e2", "team_id": 7, "player_id": 11,
         "type_name": "pass", "result_name": "fail", "period_id": 1,
         "start_x": 40.0, "start_y": 34.0, "end_x": 60.0, "end_y": 34.0},
    ])
    rows = []
    for event, opponent_x in (("e1", 50.0), ("e2", 30.0)):
        rows += [
            {"game_id": 1, "original_event_id": event, "object_index": 0,
             "teammate": True, "actor": True, "keeper": False, "x": 40.0, "y": 34.0},
            {"game_id": 1, "original_event_id": event, "object_index": 1,
             "teammate": True, "actor": False, "keeper": False, "x": 60.0, "y": 34.0},
            {"game_id": 1, "original_event_id": event, "object_index": 2,
             "teammate": False, "actor": False, "keeper": False, "x": opponent_x, "y": 34.0},
        ]
    return actions, pd.DataFrame(rows)


def test_an_opponent_between_the_players_blocks_the_lane_and_one_behind_does_not():
    actions, frames = _fixture()
    out = pass_completion_features(actions, frames).set_index("original_event_id")
    assert out.loc["e1", "opponents_in_lane"] == 1.0
    assert out.loc["e2", "opponents_in_lane"] == 0.0


def test_incomplete_passes_are_kept_because_they_are_the_negative_class():
    """A completion model trained only on completions has nothing to learn from."""
    actions, frames = _fixture()
    out = pass_completion_features(actions, frames)
    assert len(out) == 2
    assert set(out["completed"]) == {0, 1}


def test_no_visible_opponent_gives_the_pitch_diagonal_not_zero():
    """Zero would read as 'an opponent is standing on top of the passer', which inverts it."""
    actions, frames = _fixture()
    mates_only = frames[frames["teammate"]]
    out = pass_completion_features(actions, mates_only).set_index("original_event_id")
    diagonal = float(np.hypot(PITCH_LENGTH, PITCH_WIDTH))
    assert out.loc["e1", "nearest_opponent_to_passer"] == pytest.approx(diagonal)
    assert out.loc["e1", "opponents_in_lane"] == 0.0


def test_feature_sets_are_disjoint_and_the_union_is_the_enriched_arm():
    """The ablation is only meaningful if `event+360` is exactly `event_only` plus the frame."""
    assert set(EVENT_FEATURES).isdisjoint(FRAME_FEATURES)
    assert FEATURE_SETS["event+360"] == EVENT_FEATURES + FRAME_FEATURES
    assert FEATURE_SETS["event_only"] == EVENT_FEATURES
    assert FEATURE_SETS["frame_only"] == FRAME_FEATURES


def test_every_declared_feature_is_actually_produced():
    actions, frames = _fixture()
    out = pass_completion_features(actions, frames)
    missing = [c for c in FEATURE_SETS["event+360"] if c not in out.columns]
    assert not missing, f"declared but not produced: {missing}"


def test_pre_pass_features_do_not_move_with_the_end_point():
    """For a failed pass the end point is where it was intercepted: nothing may depend on it."""
    actions, frames = _fixture()
    moved = actions.assign(end_x=50.0, end_y=20.0)
    before = pass_completion_features(actions, frames)
    after = pass_completion_features(moved, frames)
    for name in ("pre_pass_event", "pre_pass_event+360"):
        columns = list(PRE_PASS_FEATURE_SETS[name])
        pd.testing.assert_frame_equal(before[columns], after[columns])


def test_candidates_count_every_visible_teammate_as_training_does():
    """A team-mate beyond the candidate radius is still a visible team-mate."""
    actions, frames = _fixture()
    far = frames.iloc[[1]].assign(x=95.0, object_index=3)
    frames = pd.concat([frames, far], ignore_index=True)
    trained = pass_completion_features(actions, frames).set_index("original_event_id")
    out = pass_candidates(actions, frames, radius=25.0)
    assert len(out) == 1
    assert out["n_visible_teammates"].iloc[0] == trained.loc["e1", "n_visible_teammates"]
