"""StatsBomb 360 freeze frames: the only view this project has of players without the ball.

Event data records the actor and, by inference, the recipient. It says nothing about where the
other twenty players were standing, which is exactly the information a pass-choice model needs:
"who else was available, and how well covered were they". 360 supplies one freeze frame per
event, and Module 5 is built on it.

Three properties bound what can be done with it, all measured rather than assumed (see
`docs/DATA_SOURCES.md`):

* **Anonymous.** Objects carry `teammate` / `actor` / `keeper` booleans and a location. There is
  no `player_id`, so the action space is *position slots*, never named players, and nothing about
  a specific player can be learned across frames.
* **Partial.** A mean of 14.9 of 22 players are visible and no frame contains all 22, so the pass
  actually played sometimes has no visible recipient at all. That rate is a headline number for
  Module 5, not a detail -- every off-policy estimator assumes the observed action is inside the
  action space.
* **Event-triggered.** Roughly one frame per event. This is not tracking data and cannot be
  interpolated into it.

**Coordinates are the dangerous part, and the reason this module exists rather than a helper.**
Frames are stored on StatsBomb's 120x80 cell grid with the origin top-left and y increasing
*downwards*; the actions they join against are SPADL's 105x68 with the origin bottom-left and y
increasing upwards. That rescale-and-invert is `to_spadl_coordinates`.

**What must *not* be done is the direction flip, and this was established by measurement rather
than by reading.** The actions have been through `spadl.play_left_to_right`, which mirrors the
away team so both sides attack the same way, so the obvious expectation is that frames need the
same treatment. They do not: StatsBomb already stores freeze frames from the attacking team's
perspective, so they arrive in exactly the convention SPADL produces. Applying the flip
*double*-flips every away-team frame.

The first implementation here did apply it, and the check below caught it: alignment fell to
**50.7%** within a metre, with a median of 0.000 m and a 90th percentile of 78 m -- the bimodal
signature of half the data being mirrored. Without the flip it is **99.37%** across all 64
matches, and symmetric between home (99.40%) and away (99.34%), which is what proves the frames
were already normalised rather than that the error merely moved to the other half.

`actor_alignment_error` is what makes that failure loud. Each frame contains the actor, and the
actor *is* the player performing the event, so their converted location must coincide with the
action's `start_x`/`start_y`. It costs one join, and it is the only reason this module is not
silently measuring a mirrored pitch.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from tacticalgraph.config import PITCH_LENGTH, PITCH_WIDTH, Paths, clean_glob

log = logging.getLogger(__name__)

# The raw StatsBomb grid the freeze frames are stored on.
STATSBOMB_LENGTH = 120.0
STATSBOMB_WIDTH = 80.0

# StatsBomb coordinates are cell-based: [1, 120] x [1, 80] names the *cell*, so the centre of
# cell 1 sits half a cell in. High-fidelity feeds use tenth-of-a-yard cells instead. socceraction
# infers this per game from the events (`_infer_xy_fidelity_versions`); the two choices differ by
# only ~0.4 m after conversion, which is below the tolerance `actor_alignment_error` is checked
# at, so it is inferred here from the frame data itself rather than threaded through from events.
CELL_SIDE_LOW = 1.0
CELL_SIDE_HIGH = 0.1

FRAME_COLUMNS: tuple[str, ...] = (
    "game_id",
    "original_event_id",
    "object_index",
    "teammate",
    "actor",
    "keeper",
    "x",
    "y",
)


def _cell_relative_center(locations: np.ndarray) -> float:
    """Half a cell, picking the cell size the feed actually uses.

    A low-fidelity feed stores whole numbers. Any fractional part means tenth-of-a-yard cells.
    """
    finite = locations[np.isfinite(locations)]
    if finite.size and np.any(finite % 1.0 != 0.0):
        return CELL_SIDE_HIGH / 2.0
    return CELL_SIDE_LOW / 2.0


def to_spadl_coordinates(
    x: np.ndarray, y: np.ndarray, cell_relative_center: float
) -> tuple[np.ndarray, np.ndarray]:
    """Raw StatsBomb 120x80 (origin top-left) -> SPADL 105x68 (origin bottom-left).

    Deliberately a transcription of `socceraction.spadl.statsbomb._convert_locations` rather than
    an independent derivation: the frames have to land in the same coordinate system as the
    actions they join to, and "the same" is easiest to guarantee by using the same arithmetic.
    The y axis inverts because StatsBomb counts downward from the top touchline and SPADL counts
    upward from the bottom one.
    """
    spadl_x = (x - cell_relative_center) / STATSBOMB_LENGTH * PITCH_LENGTH
    spadl_y = PITCH_WIDTH - (y - cell_relative_center) / STATSBOMB_WIDTH * PITCH_WIDTH
    return np.clip(spadl_x, 0.0, PITCH_LENGTH), np.clip(spadl_y, 0.0, PITCH_WIDTH)


def _read_match_frames(path) -> pd.DataFrame:
    """Flatten one match's 360 file to one row per visible object."""
    payload = json.loads(path.read_text())
    rows = []
    for entry in payload:
        event_uuid = entry.get("event_uuid")
        for index, obj in enumerate(entry.get("freeze_frame") or []):
            location = obj.get("location") or [np.nan, np.nan]
            rows.append(
                (
                    event_uuid,
                    index,
                    bool(obj.get("teammate", False)),
                    bool(obj.get("actor", False)),
                    bool(obj.get("keeper", False)),
                    float(location[0]),
                    float(location[1]),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "original_event_id",
            "object_index",
            "teammate",
            "actor",
            "keeper",
            "x",
            "y",
        ],
    )


def load_freeze_frames(
    paths: Paths,
    actions: pd.DataFrame,
    game_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Load every match's frames, convert them to SPADL coordinates, drop the unjoinable ones.

    `actions` is required, not optional: frames whose event did not survive SPADL conversion have
    nothing to attach to, and silently keeping them would put rows in the result that no join can
    ever reach.

    The result is keyed `(game_id, original_event_id, object_index)` and carries SPADL coordinates,
    ready to join onto actions on `original_event_id`. Check it with `actor_alignment_error` before
    trusting it -- the module docstring records what that check already caught.
    """
    if not paths.spec.has_360:
        raise ValueError(
            f"corpus {paths.corpus!r} ({paths.spec.label}) declares has_360=False; there are no "
            "freeze frames to load. Module 5 needs a 360 corpus -- see config.CORPORA."
        )

    event_team = (
        actions[["game_id", "original_event_id"]]
        .dropna(subset=["original_event_id"])
        .drop_duplicates("original_event_id")
    )

    available = {int(p.stem): p for p in clean_glob(paths.raw_statsbomb_360, "*.json")}
    wanted = sorted(available) if game_ids is None else sorted(set(available) & set(game_ids))

    out = []
    for game_id in wanted:
        frame = _read_match_frames(available[game_id])
        if frame.empty:
            continue
        frame["game_id"] = game_id

        centre = _cell_relative_center(frame[["x", "y"]].to_numpy())
        frame["x"], frame["y"] = to_spadl_coordinates(
            frame["x"].to_numpy(), frame["y"].to_numpy(), centre
        )

        # Only frames whose event survived SPADL conversion are kept: SPADL drops event types it
        # has no action for, and a frame with no action has nothing to be joined to.
        known = set(event_team.loc[event_team["game_id"] == game_id, "original_event_id"])
        frame = frame[frame["original_event_id"].isin(known)]
        if frame.empty:
            continue
        out.append(frame)

    if not out:
        return pd.DataFrame(columns=list(FRAME_COLUMNS))

    frames = pd.concat(out, ignore_index=True)[list(FRAME_COLUMNS)]
    log.info(
        "freeze frames: %d objects over %d events in %d matches | mean %.1f visible per frame",
        len(frames),
        frames["original_event_id"].nunique(),
        frames["game_id"].nunique(),
        len(frames) / max(frames["original_event_id"].nunique(), 1),
    )
    return frames


def actor_alignment_error(frames: pd.DataFrame, actions: pd.DataFrame) -> pd.Series:
    """Distance between each frame's actor and its action's start location, in metres.

    The correctness check for the whole coordinate path. The actor is by definition the player
    performing the event, so after transforming and flipping, their frame location must be the
    action's start location. A systematic error here means every frame is mirrored, rotated or
    rescaled, and nothing downstream would reveal it -- a covered team-mate would simply look
    open.

    Returned per event rather than aggregated so the caller can report a distribution: a handful
    of large errors is a data quirk, a large median is a broken transform.
    """
    actors = frames[frames["actor"]]
    joined = actors.merge(
        actions[["original_event_id", "start_x", "start_y"]].dropna(
            subset=["original_event_id"]
        ),
        on="original_event_id",
        how="inner",
    )
    if joined.empty:
        return pd.Series(dtype=float)
    return pd.Series(
        np.hypot(joined["x"] - joined["start_x"], joined["y"] - joined["start_y"]).to_numpy(),
        index=joined["original_event_id"].to_numpy(),
    )
