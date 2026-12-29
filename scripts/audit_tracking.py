#!/usr/bin/env python
"""Measure every built tracking match and write docs/reports/tracking_audit.json.

    python scripts/audit_tracking.py

The matches are read one at a time from DATA_ROOT/tracking. A match of the catalogue that is
not built, and is not in `EXCLUDED_MATCHES`, stops the audit with exit code 1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.eval.resources import peak_memory_mb  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402
from tacticalgraph.tracking import catalog, framing, quality, schema  # noqa: E402

REPORT = Path(__file__).resolve().parents[1] / "docs" / "reports" / "tracking_audit.json"

THRESHOLDS = (
    "EXPECTED_BLOCK_S",
    "MAX_MISSING_SHAPE",
    "MAX_MISSING_DISTANCES",
    "TRANSITION_WINDOW_S",
    "TRANSITION_MIN_WINDOW_S",
    "TRANSITION_MIN_USABLE",
    "TRANSITION_MIN_HOLD_S",
    "RELIABLE_SHARE",
    "LIMITED_SHARE",
    "MIN_COMPLETENESS",
    "SPEED_LAG_S",
    "MAX_SPEED_MS",
    "MAX_VIOLATION_SHARE",
    "SOURCE_MIN_MATCH_SHARE",
    "DEMO_MIN_MATCHES",
    "DEMO_MAX_MATCHES",
)


def _spread(values: list[float]) -> dict[str, float]:
    """Median and range over matches, without the matches that have no value."""
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return {"median": math.nan, "min": math.nan, "max": math.nan}
    return {"median": float(np.median(values)), "min": min(values), "max": max(values)}


def _blackouts(data: schema.TrackingData, play_s: float) -> dict:
    """Totals of the runs of play without observed players, and what their frames hold."""
    runs = framing.blackouts(data)
    frames = data.frames
    tick = np.rint(frames["time_s"].to_numpy(dtype=float) * data.frame_rate).astype(int)
    period = frames["period"].to_numpy()
    dark = np.zeros(len(frames), dtype=bool)
    for run in runs.itertuples():
        first = round(run.start_s * data.frame_rate)
        length = round(run.duration_s * data.frame_rate)
        dark |= (period == run.period) & (tick >= first) & (tick < first + length)

    players = data.positions[data.positions["team"] != schema.BALL]
    with_rows = pd.MultiIndex.from_frame(frames[["period", "frame"]]).isin(
        pd.MultiIndex.from_frame(players[["period", "frame"]])
    )
    total = float(runs["duration_s"].sum())
    return {
        "count": len(runs),
        "total_s": total,
        "max_s": float(runs["duration_s"].max()) if len(runs) else 0.0,
        "share_of_play": total / play_s if play_s else math.nan,
        "frames_without_rows": int((dark & ~with_rows).sum()),
        "frames_estimated_only": int((dark & with_rows).sum()),
    }


def _framing(data: schema.TrackingData, play_s: float) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    area = framing.visible_area_share(data)
    row = {
        "visible_area_share": float(area.mean()),  # nan values are ignored
        "visible_area_samples": len(area),
        "visible_area_missing_samples": int(area.isna().sum()),
        "blackouts": _blackouts(data, play_s),
    }
    return row, framing.observed_by_zone(data), framing.observed_by_role(data)


def _pool(tables: list[pd.DataFrame], keys: list[str]) -> list[dict]:
    """Observed share of the rows of every match together."""
    rows = pd.concat(tables, ignore_index=True)
    rows["observed"] = rows["n"] * rows["observed_share"].fillna(0)
    pooled = rows.groupby(keys, sort=False)[["n", "observed"]].sum().reset_index()
    pooled["observed_share"] = pooled.pop("observed") / pooled["n"].where(pooled["n"] > 0)
    return pooled.to_dict("records")


def _source_framing(rows: list[dict], zones: list, roles: list) -> dict:
    found = [row["framing"] for row in rows]
    dark = [f["blackouts"] for f in found]
    total = sum(b["total_s"] for b in dark)
    play = sum(row["quality"]["in_play_minutes"] for row in rows) * 60
    return {
        "n_matches": len(rows),
        "visible_area_share": _spread([f["visible_area_share"] for f in found]),
        "visible_area_missing_share": _spread(
            [f["visible_area_missing_samples"] / max(f["visible_area_samples"], 1) for f in found]
        ),
        "observed_by_zone": _pool(zones, ["third", "channel"]),
        "observed_by_role": _pool(roles, ["role", "in_possession"]),
        "blackouts": {
            "count": sum(b["count"] for b in dark),
            "total_s": total,
            "max_s": max(b["max_s"] for b in dark),
            "share_of_play": total / play if play else math.nan,
            "share_of_play_by_match": _spread([b["share_of_play"] for b in dark]),
            "frames_without_rows": sum(b["frames_without_rows"] for b in dark),
            "frames_estimated_only": sum(b["frames_estimated_only"] for b in dark),
        },
    }


def _source_summary(rows: list[dict]) -> dict:
    analyses = {}
    for analysis in quality.ANALYSES:
        verdicts = [row["verdicts"][analysis] for row in rows]
        analyses[analysis] = {
            "verdict": quality.source_verdict(verdicts),
            **{f"n_{v}": verdicts.count(v) for v in ("reliable", "limited", "excluded")},
            "share": _spread([row["shares"][analysis] for row in rows]),
            "share_with_estimated": _spread(
                [row["shares_with_estimated"][analysis] for row in rows]
            ),
        }
    return {
        "n_matches": len(rows),
        "analyses": analyses,
        "quality": {
            measure: _spread([row["quality"][measure] for row in rows])
            for measure in rows[0]["quality"]
        },
    }


def _clean(value):
    """JSON has no nan: a measure without units is null."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def build_report(matches: list[catalog.TrackingMatch]) -> dict:
    rows, zones, roles = [], {}, {}
    for match in matches:
        data = schema.load(catalog.derived_dir(match.source, match.match_id))
        measures = quality.match_quality(data)
        shares = quality.usable_shares(data)
        row = {
            "source": match.source,
            "match_id": match.match_id,
            "date": match.date,
            "home": match.home,
            "away": match.away,
            "frame_rate": data.frame_rate,
            "quality": measures,
            "shares": shares,
            "shares_with_estimated": quality.usable_shares(data, include_estimated=True),
            "verdicts": quality.match_verdicts(shares, measures),
            "framing": None,  # only where the source says which players were observed
        }
        if data.positions["observed"].notna().any():
            row["framing"], zone, role = _framing(data, measures["in_play_minutes"] * 60)
            zones.setdefault(match.source, []).append(zone)
            roles.setdefault(match.source, []).append(role)
        rows.append(row)
        print(f"{match.source} {match.match_id}: {row['verdicts']}", flush=True)
        del data

    by_source = {
        source: [row for row in rows if row["source"] == source]
        for source in dict.fromkeys(row["source"] for row in rows)
    }
    return {
        **stamp(),
        "thresholds": {
            **{name: getattr(quality, name) for name in THRESHOLDS},
            "MIN_BLACKOUT_S": framing.MIN_BLACKOUT_S,
            "GRID_M": framing.GRID_M,
        },
        "n_matches": len(rows),
        "excluded": [
            {"source": source, "match_id": match_id, "reason": reason}
            for (source, match_id), reason in catalog.EXCLUDED_MATCHES.items()
        ],
        "sources": {source: _source_summary(found) for source, found in by_source.items()},
        "framing": {
            source: _source_framing(by_source[source], zones[source], roles[source])
            for source in zones
        },
        "demos": quality.propose_demos(rows),
        "matches": rows,
    }


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args(argv)
    matches = [
        m for m in catalog.matches() if (m.source, m.match_id) not in catalog.EXCLUDED_MATCHES
    ]
    missing = [
        f"{m.source} {m.match_id}"
        for m in matches
        if not (catalog.derived_dir(m.source, m.match_id) / "meta.json").exists()
    ]
    if missing:
        print(f"not built, and not in EXCLUDED_MATCHES: {', '.join(missing)}")
        return 1

    report = build_report(matches)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(report), indent=2, ensure_ascii=False, allow_nan=False)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"{report['n_matches']} matches, report written to {REPORT.name}")
    print(f"peak memory: {peak_memory_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
