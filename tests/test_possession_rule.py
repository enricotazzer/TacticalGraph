"""The tuned possession-segmentation rule, and the misdiagnosis it replaced.

`data/possession.py` was documented as over-segmenting because "chains restart on every set
piece". It measured 249.4 chains per match against StatsBomb's 187.2, so the defect was real --
but the cause was not. StatsBomb starts a new possession at 100% of set-piece restarts too, and
every one of the excess chain starts came from the team-change rule.

These tests pin both halves of that: the set-piece rule stays exactly as it is, and the
team-change rule absorbs short opponent touches without swallowing genuine possession changes.
A future reader working from the old docs would otherwise "fix" rule 2 and make things worse.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tacticalgraph.data.possession import (
    DEFAULT_MAX_CONTEST_RUN,
    DEFAULT_MIN_HOLD,
    SET_PIECE_TYPES,
    reconstruct_possessions,
)


def _frame(rows: list[tuple[int, str]]) -> pd.DataFrame:
    """`(team_id, type_name)` pairs into the minimal frame the reconstructor needs."""
    frame = pd.DataFrame(
        {"team_id": [t for t, _ in rows], "type_name": [n for _, n in rows]}
    )
    frame["player_id"] = range(10, 10 + len(frame))
    frame["action_id"] = range(len(frame))
    frame["period_id"] = 1
    frame["time_seconds"] = [float(i) for i in range(len(frame))]
    return frame


# --------------------------------------------------------------------------------------
# Rule 2 -- set pieces. Agrees with StatsBomb at 100%; do not "fix" it.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("set_piece", sorted(SET_PIECE_TYPES))
def test_every_set_piece_type_starts_a_new_chain(set_piece: str):
    """Measured on 40 Premier League matches, StatsBomb does exactly this for every type --
    including restarts taken by the team that already had the ball (corners are 97% of that
    kind). The rule is right; the documentation blaming it was wrong."""
    out = reconstruct_possessions(_frame([(1, "pass"), (1, set_piece), (1, "pass")]))
    assert out.loc[1, "possession_id"] != out.loc[0, "possession_id"]


def test_a_set_piece_splits_even_when_the_same_team_keeps_the_ball():
    """The case the old documentation claimed was the defect. It is not: a corner won and taken
    by the attacking team is a new possession in StatsBomb's counter too."""
    out = reconstruct_possessions(_frame([(1, "pass"), (1, "corner_crossed"), (1, "pass")]))
    assert out["possession_id"].nunique() == 2


# --------------------------------------------------------------------------------------
# Rule 3 -- the team-change rule, which is where the whole gap actually was.
# --------------------------------------------------------------------------------------


# The two absorption mechanisms overlap: at the tuned `min_hold=5`, the flicker guard alone
# absorbs any opponent run shorter than five actions, contest or not. Testing contest absorption
# at the default would therefore pass even if `_absorb_contest_runs` did nothing at all. These
# two tests pin `min_hold=1`, which disables the flicker guard entirely (every run is at least one
# action long), so what they measure is the contest rule and nothing else.
ONLY_CONTEST_RULE = {"min_hold": 1}


def test_a_run_of_contest_actions_is_absorbed_not_just_a_single_one():
    """The bug at the centre of this fix.

    The old guard tested one index at a time, so a clearance followed by a tackle -- two actions
    wide -- fell straight through and split one phase into three chains. Contest types accounted
    for 1,786 of the 3,613 excess chain starts.
    """
    out = reconstruct_possessions(
        _frame([(1, "pass"), (2, "clearance"), (2, "tackle"), (1, "pass")]),
        **ONLY_CONTEST_RULE,
    )
    assert out["possession_id"].nunique() == 1


def test_a_single_contest_touch_was_already_absorbed_before_this_change():
    """The narrow case the old rule did handle, kept so the fix is shown to be a widening
    rather than a replacement."""
    out = reconstruct_possessions(
        _frame([(1, "pass"), (2, "clearance"), (1, "pass")]), **ONLY_CONTEST_RULE
    )
    assert out["possession_id"].nunique() == 1


def test_a_contest_run_longer_than_the_bound_is_not_absorbed():
    """Unbounded absorption would swallow a genuine spell of defensive pressure."""
    contests = [(2, "clearance")] * (DEFAULT_MAX_CONTEST_RUN + 1)
    out = reconstruct_possessions(
        _frame([(1, "pass"), *contests, (1, "pass")]), **ONLY_CONTEST_RULE
    )
    assert out["possession_id"].nunique() > 1


def test_a_brief_opponent_touch_of_any_type_is_absorbed():
    """`min_hold` is what does the work, and it is deliberately type-agnostic.

    1,827 of the excess chain starts were on `dribble` and `pass` -- the opponent really did touch
    and move the ball, and StatsBomb still counted it as one possession. Widening contest
    absorption alone would never have reached those.
    """
    out = reconstruct_possessions(
        _frame([(1, "pass"), (1, "pass"), (2, "dribble"), (2, "pass"), (1, "pass"), (1, "pass")])
    )
    assert out["possession_id"].nunique() == 1


def test_a_genuine_possession_change_still_splits():
    """The other side of the trade-off. Absorbing harder fixes over-segmentation and causes
    under-segmentation, so a hold at or beyond `min_hold` must survive."""
    opponent = [(2, "pass")] * DEFAULT_MIN_HOLD
    out = reconstruct_possessions(_frame([(1, "pass"), *opponent, (1, "pass")]))
    assert out["possession_id"].nunique() == 3


def test_absorption_needs_the_same_controller_on_both_sides():
    """A touch that ends the sequence is a turnover, not a flicker: there is no 'before' to
    absorb it back into."""
    out = reconstruct_possessions(_frame([(1, "pass"), (2, "interception")]))
    assert out["possession_id"].nunique() == 2


def test_the_tuned_defaults_are_the_ones_that_were_reported():
    """The published held-out numbers (adjusted Rand 0.8054 -> 0.9006) belong to this pair.

    Changing a default without re-running `scripts/tune_possession.py` would leave every figure in
    the README describing a rule the code no longer implements.
    """
    assert (DEFAULT_MIN_HOLD, DEFAULT_MAX_CONTEST_RUN) == (5, 3)


def test_possession_team_id_follows_the_absorbed_controller():
    """The column exists so downstream work can split networks by phase; it must report the
    absorbed controller rather than the raw acting team, or a contest touch would look like the
    opponent owning the possession."""
    out = reconstruct_possessions(
        _frame([(1, "pass"), (2, "clearance"), (2, "tackle"), (1, "pass")])
    )
    assert set(out["possession_team_id"]) == {1}
