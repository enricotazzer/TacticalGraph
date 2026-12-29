#!/usr/bin/env python
"""Write the local viewer of built tracking matches, under DATA_ROOT/tracking/viewer.

    python scripts/build_tracking_viewer.py --source idsse --match J03WOH
    python scripts/build_tracking_viewer.py --source skillcorner --match 1886347 1899585

Each match gets `<source>_<match_id>/index.html` with its `data.js`: open the page with a
double click. Building SkillCorner 1886347 also writes five pages used to check the states of
the page: `state_error/` (no `data.js`), `state_no_moments/` (no review moment),
`state_flags/` (an approximate action, one without a usable share, a corner that ends in a
goal, two goals missing), `state_no_highlights/` and `state_no_events/`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.config import data_root  # noqa: E402
from tacticalgraph.eval.resources import peak_memory_mb  # noqa: E402
from tacticalgraph.tracking import catalog, quality, schema  # noqa: E402
from tacticalgraph.tracking.events import read_events  # noqa: E402
from tacticalgraph.tracking.highlights import highlights  # noqa: E402
from tacticalgraph.viz.tracking_viewer import viewer_payload, write_viewer  # noqa: E402

SOURCE_NAMES = {"idsse": "IDSSE", "skillcorner": "SkillCorner"}
STATE_PAGES_MATCH = ("skillcorner", "1886347")


def _write_state_pages(payload: dict, index: Path, viewer: Path) -> list[Path]:
    broken = viewer / "state_error"
    broken.mkdir(parents=True, exist_ok=True)
    (broken / "data.js").unlink(missing_ok=True)
    shutil.copyfile(index, broken / "index.html")
    flags = [dict(h) for h in payload["highlights"]]
    changes = (
        {"approximate": True},
        {"usable_share": None},
        {"kind": "goal", "kinds": ["corner", "goal"]},
    )
    for action, change in zip(flags, changes):
        action.update(change)
    states = {
        "state_no_moments": {"moments": []},
        "state_flags": {"highlights": flags, "goals_missing": 2},
        "state_no_highlights": {"highlights": [], "has_events": True, "goals_missing": 1},
        "state_no_events": {"highlights": [], "has_events": False, "goals_missing": 0},
    }
    pages = [write_viewer({**payload, **state}, viewer / name) for name, state in states.items()]
    return [broken / "index.html", *pages]


def _build(match: catalog.TrackingMatch) -> None:
    data = schema.load(catalog.derived_dir(match.source, match.match_id))
    moments = quality.review_moments(data)
    found = read_events(catalog.raw_dir(match.source), data)
    actions = highlights(data, found.events)
    title = f"{match.home} vs {match.away} · {match.date} · {SOURCE_NAMES[match.source]}"
    payload = viewer_payload(data, moments, title, highlights=actions, score=found.score)
    viewer = data_root() / "tracking" / "viewer"
    index = write_viewer(payload, viewer / f"{match.source}_{match.match_id}")
    size = (index.parent / "data.js").stat().st_size / 1e6
    print(
        f"{match.source} {match.match_id}: {len(moments)} moments, {len(actions)} highlights, "
        f"{payload['goals_missing']} goals missing, data.js {size:.1f} MB"
    )
    print(index)
    if (match.source, match.match_id) == STATE_PAGES_MATCH:
        for page in _write_state_pages(payload, index, viewer):
            print(page)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, choices=("idsse", "skillcorner"))
    parser.add_argument("--match", required=True, nargs="+", metavar="ID")
    args = parser.parse_args()

    selected = catalog.matches(args.source)
    unknown = set(args.match) - {m.match_id for m in selected}
    if unknown:
        parser.error(f"unknown match ids: {', '.join(sorted(unknown))}")

    failed = 0
    for match in selected:
        if match.match_id not in args.match:
            continue
        try:
            _build(match)
        except Exception as exc:  # noqa: BLE001 - one bad match must not stop the others
            print(f"{match.source} {match.match_id}: FAILED: {type(exc).__name__}: {exc}")
            failed += 1
    print(f"peak memory: {peak_memory_mb():.0f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
