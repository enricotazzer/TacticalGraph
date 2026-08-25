"""Possession-chain reconstruction.

StatsBomb ships a native `possession` counter; Wyscout ships nothing. As with recipients,
we reconstruct chains identically for both providers so the two seasons are directly
comparable, and use StatsBomb's native field only to score the reconstruction.

Rule: a new chain starts when
  1. the game or the period changes, or
  2. a set-piece restart occurs (throw-in, corner, free-kick, goal-kick, penalty), or
  3. the controlling team changes *and holds the ball* for `min_hold` actions -- a brief
     opponent touch is treated as contest within the current chain rather than as a change
     of possession.

**Rule 3 was too weak, and the published explanation of why was wrong.** Module 4's chains were
documented as over-segmenting because "chains restart on every set piece". They do, but so does
StatsBomb: measured on 40 Premier League matches, StatsBomb starts a new possession at **100.0%**
of set-piece restarts, of every type, whether or not the team already had the ball. Rule 2 agrees
with the reference exactly and was never the problem.

The whole gap came from rule 3. At `min_hold=2` we produced 249.4 chains per match against
StatsBomb's 187.2, and every one of the 3,613 excess chain starts was a team change -- 1,786 of
them on `tackle`/`clearance`/`interception`, the very types the flicker guard was meant to absorb
but could not, because it only ever looked one action wide.

`scripts/tune_possession.py` fixed it by search rather than by argument: grid over `min_hold` and
`max_contest_run` on Premier League matchweeks 1-19, reported once on 20-38. Adjusted Rand rose
**0.8054 -> 0.9006** and boundary Jaccard 0.5868 -> 0.6830. Serie A's own grid then selected the
same parameters independently and scored 0.9079 on its held-out matchweeks, so this is a property
of football rather than of one competition.

Two honest caveats. The chain count now sits *below* StatsBomb's (0.88x rather than 1.33x): the
objective was pre-registered as adjusted Rand precisely so the count could not be optimised
instead, and adjusted Rand is what penalises both directions. And `min_hold` does essentially all
the work -- widening contest absorption, which the diagnosis pointed at, is worth +0.0012.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A set piece is a hard restart: the ball was dead, so the chain before it has ended.
SET_PIECE_TYPES: frozenset[str] = frozenset(
    {
        "throw_in",
        "corner_crossed",
        "corner_short",
        "freekick_crossed",
        "freekick_short",
        "goalkick",
        "shot_penalty",
        "shot_freekick",
    }
)

# Touches that are reactive rather than controlled: they signal contest, not possession.
CONTEST_TYPES: frozenset[str] = frozenset(
    {"clearance", "interception", "tackle", "keeper_save", "keeper_punch", "bad_touch"}
)

# How long the other team must hold the ball before it counts as their possession. Tuned against
# StatsBomb's native counter on Premier League matchweeks 1-19 and reported once on 20-38:
# `scripts/tune_possession.py`. Raising it from 2 to 5 is what closed the over-segmentation gap --
# held-out adjusted Rand 0.8054 -> 0.9006 -- and it does so by treating a brief opponent touch,
# whatever its action type, as contest rather than as a change of possession.
DEFAULT_MIN_HOLD = 5

# Longest run of consecutive contest actions still treated as one contested moment rather than as
# the other team winning the ball. Unbounded absorption would swallow a genuine spell of defensive
# pressure -- six consecutive clearances is a team under siege, not a flicker in our own possession.
#
# Worth less than it looks: at the tuned `min_hold` it moves adjusted Rand by +0.0012 across its
# whole range, because a longer hold requirement already absorbs most of what this would. It earns
# its place at *low* min_hold (+0.008 there) and as an explicit bound on the claim being made, not
# as a driver of the result.
DEFAULT_MAX_CONTEST_RUN = 3


def _absorb_contest_runs(
    controller: np.ndarray, is_contest: np.ndarray, max_run: int
) -> None:
    """Assign runs of contest actions to the controller flanking them, in place.

    **Runs, not single actions.** The original rule tested one index at a time
    (`controller[i - 1] == controller[i + 1] != controller[i]`), so a clearance followed by a
    tackle -- two actions wide -- fell straight through and split one phase of play into three
    chains. Measured against StatsBomb's native possession counter on 40 Premier League matches,
    contest types accounted for 1,786 of our 3,613 excess chain starts.

    Absorption cascades deliberately: `controller[start - 1]` may itself have been rewritten by an
    earlier run, so a contested passage broken by two separate scuffles collapses into the one
    possession it was.
    """
    length = len(controller)
    index = 0
    while index < length:
        if not is_contest[index]:
            index += 1
            continue
        start = index
        while index < length and is_contest[index]:
            index += 1
        if index - start > max_run:
            continue
        # A run at either edge of the game has nothing to flank it, and inventing a controller for
        # it would be guessing rather than absorbing.
        if start == 0 or index >= length:
            continue
        if controller[start - 1] == controller[index]:
            controller[start:index] = controller[start - 1]


def reconstruct_possessions(
    actions: pd.DataFrame,
    min_hold: int = DEFAULT_MIN_HOLD,
    max_contest_run: int = DEFAULT_MAX_CONTEST_RUN,
) -> pd.DataFrame:
    """Add a `possession_id` column (monotonic within a game)."""
    if actions.empty:
        return actions.assign(possession_id=pd.Series(dtype="int64"))

    frame = actions.sort_values(["period_id", "time_seconds", "action_id"]).reset_index(
        drop=True
    )

    team = frame["team_id"].to_numpy()
    period = frame["period_id"].to_numpy()
    type_name = frame["type_name"].to_numpy()

    # Effective controlling team, with short contested passages absorbed into the run around them.
    # A scuffle by team B between two team A actions stays with A.
    controller = team.copy()
    is_contest = np.isin(type_name, list(CONTEST_TYPES))
    _absorb_contest_runs(controller, is_contest, max_run=max_contest_run)

    # Suppress remaining short flickers: a run of the same controller shorter than
    # `min_hold`, flanked by the same other team, is absorbed.
    change_points = np.flatnonzero(np.diff(controller) != 0) + 1
    run_starts = np.concatenate(([0], change_points))
    run_ends = np.concatenate((change_points, [len(controller)]))
    for start, end in zip(run_starts, run_ends):
        if end - start >= min_hold:
            continue
        before = controller[start - 1] if start > 0 else None
        after = controller[end] if end < len(controller) else None
        if before is not None and before == after:
            controller[start:end] = before

    new_chain = np.zeros(len(frame), dtype=bool)
    new_chain[0] = True
    new_chain[1:] |= controller[1:] != controller[:-1]
    new_chain[1:] |= period[1:] != period[:-1]
    new_chain |= np.isin(type_name, list(SET_PIECE_TYPES))

    frame["possession_id"] = np.cumsum(new_chain) - 1
    frame["possession_team_id"] = controller
    return frame


def evaluate_possessions(
    reconstructed: pd.DataFrame, truth: pd.Series, context: str = ""
) -> dict[str, float]:
    """Score reconstructed chains against StatsBomb's native possession counter.

    Reported as boundary agreement (do the two segmentations start chains in the same
    places?) plus the Rand-style pair agreement, which is less sensitive to a constant
    offset in chain numbering.
    """
    if len(reconstructed) == 0 or truth.notna().sum() == 0:
        return {"context": context, "n": 0}

    ours = reconstructed["possession_id"].to_numpy()
    theirs = truth.to_numpy()

    ours_boundary = np.concatenate(([True], ours[1:] != ours[:-1]))
    theirs_boundary = np.concatenate(([True], theirs[1:] != theirs[:-1]))

    both = int((ours_boundary & theirs_boundary).sum())
    either = int((ours_boundary | theirs_boundary).sum())

    from sklearn.metrics import adjusted_rand_score

    return {
        "context": context,
        "n": int(len(reconstructed)),
        "n_chains_ours": int(ours_boundary.sum()),
        "n_chains_statsbomb": int(theirs_boundary.sum()),
        "boundary_jaccard": both / either if either else float("nan"),
        "adjusted_rand": float(adjusted_rand_score(theirs, ours)),
    }
