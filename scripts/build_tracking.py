#!/usr/bin/env python
"""Convert the downloaded tracking matches to the common format, under DATA_ROOT/tracking.

    python scripts/build_tracking.py --source idsse
    python scripts/build_tracking.py --source skillcorner
    python scripts/build_tracking.py --source skillcorner --match 1886347 --force

A match whose folder has `meta.json` is built and is skipped unless `--force`. Matches in
`EXCLUDED_MATCHES` are skipped with their reason. A match that fails is named, the others go
on and the exit code is 1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.eval.resources import peak_memory_mb  # noqa: E402
from tacticalgraph.tracking import catalog, idsse, schema, skillcorner  # noqa: E402

READERS = {"idsse": idsse.read_idsse, "skillcorner": skillcorner.read_skillcorner}


def _build(match: catalog.TrackingMatch, force: bool) -> str:
    reason = catalog.EXCLUDED_MATCHES.get((match.source, match.match_id))
    if reason:
        return f"excluded ({reason})"
    target = catalog.derived_dir(match.source, match.match_id)
    meta = target / "meta.json"
    if force:
        meta.unlink(missing_ok=True)  # before reading: a failed rebuild must not look built
    elif meta.exists():
        return "already built"
    reader = READERS.get(match.source)
    if reader is None:
        raise ValueError(f"no reader for source {match.source}")
    data = reader(catalog.raw_dir(match.source), match.match_id)
    schema.save(data, target)
    return f"built, {len(data.frames)} frames, {len(data.positions)} positions"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, choices=("idsse", "skillcorner", "all"))
    parser.add_argument("--match", nargs="+", metavar="ID", help="only these match ids")
    parser.add_argument("--force", action="store_true", help="rebuild matches already built")
    args = parser.parse_args()

    selected = catalog.matches(None if args.source == "all" else args.source)
    if args.match:
        unknown = set(args.match) - {m.match_id for m in selected}
        if unknown:
            parser.error(f"unknown match ids: {', '.join(sorted(unknown))}")
        selected = tuple(m for m in selected if m.match_id in args.match)

    failed = 0
    for match in selected:
        try:
            outcome = _build(match, args.force)
        except Exception as exc:  # noqa: BLE001 - one bad match must not stop the others
            outcome = f"FAILED: {type(exc).__name__}: {exc}"
            failed += 1
        print(f"{match.source} {match.match_id}: {outcome}", flush=True)
    print(f"peak memory: {peak_memory_mb():.0f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
