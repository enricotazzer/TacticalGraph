#!/usr/bin/env python
"""Check our IDSSE reader against kloppy, an independent reading of the same files.

    python scripts/check_tracking_reader.py --match J03WOH

Compares the positions of the first frames of the first half, in metres from the centre of the
pitch. Exits with code 1 if a distance reaches `MAX_ERROR_M` or if one reader has a position
the other lacks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.eval.resources import peak_memory_mb  # noqa: E402
from tacticalgraph.tracking import catalog  # noqa: E402
from tacticalgraph.tracking.idsse import idsse_files, read_idsse  # noqa: E402

MAX_ERROR_M = 0.02
KEYS = ["frame", "player_id"]


def _kloppy_positions(match_id: str, limit: int) -> pd.DataFrame:
    """One row per object in each of the first `limit` frames of the first half."""
    from kloppy import sportec

    information, positions = idsse_files(catalog.raw_dir("idsse"), match_id)
    dataset = sportec.load_tracking(
        meta_data=information,
        raw_data=positions,
        limit=limit,
        coordinates="sportec",  # the file's own: metres, origin at the centre, y upwards
    )
    rows = []
    for frame in dataset.records:
        if frame.period.id != 1:
            continue
        ball = frame.ball_coordinates
        rows.append((frame.frame_id, "ball", ball.x, ball.y, ball.z))
        for player, data in frame.players_data.items():
            point = data.coordinates
            rows.append((frame.frame_id, player.player_id, point.x, point.y, np.nan))
    return pd.DataFrame(rows, columns=[*KEYS, "x", "y", "z"])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--match", required=True, metavar="ID", help="IDSSE match id")
    parser.add_argument("--frames", type=int, default=5000, help="frames to compare")
    args = parser.parse_args()

    theirs = _kloppy_positions(args.match, args.frames)
    ours = read_idsse(catalog.raw_dir("idsse"), args.match).positions
    ours = ours[(ours["period"] == 1) & ours["frame"].isin(theirs["frame"])]

    both = ours.merge(theirs, on=KEYS, how="outer", suffixes=("", "_kloppy"), indicator=True)
    side = both.pop("_merge")
    matched = both[side == "both"]
    # Players have no height in either reading; a height only one of them has counts as error.
    dz = (matched["z"].fillna(0) - matched["z_kloppy"].fillna(0)).to_numpy(dtype=float)
    error = np.sqrt(
        (matched["x"] - matched["x_kloppy"]).to_numpy(dtype=float) ** 2
        + (matched["y"] - matched["y_kloppy"]).to_numpy(dtype=float) ** 2
        + dz**2
    )
    only_ours, only_kloppy = int((side == "left_only").sum()), int((side == "right_only").sum())

    frames = theirs["frame"].nunique()
    print(f"compared {len(matched)} positions in {frames} frames of the first half")
    print(f"only in our reader: {only_ours}, only in kloppy: {only_kloppy}")
    if not len(matched):
        print("FAILED: nothing to compare")
        return 1
    print(f"median error: {np.median(error):.4f} m")
    print(f"max error: {error.max():.4f} m")
    print(f"peak memory: {peak_memory_mb():.0f} MB")
    return 1 if only_ours or only_kloppy or not error.max() < MAX_ERROR_M else 0


if __name__ == "__main__":
    sys.exit(main())
