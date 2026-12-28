#!/usr/bin/env python
"""Download the open tracking matches under DATA_ROOT/raw/tracking.

    python scripts/download_tracking.py --source all
    python scripts/download_tracking.py --source idsse --match J03WOH J03WOY

Resumable: a file already on disk and valid is not downloaded again. Exits 1 if any file
is missing at the end.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.tracking import catalog, download  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, choices=("idsse", "skillcorner", "all"))
    parser.add_argument("--match", nargs="+", metavar="ID", help="only these match ids")
    args = parser.parse_args()

    selected = catalog.matches(None if args.source == "all" else args.source)
    if args.match:
        unknown = set(args.match) - {m.match_id for m in selected}
        if unknown:
            parser.error(f"unknown match ids: {', '.join(sorted(unknown))}")
        selected = tuple(m for m in selected if m.match_id in args.match)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s | %(message)s")

    failed = 0
    for match in selected:
        directory = catalog.raw_dir(match.source)
        for remote in match.files:
            try:
                done = download.download_file(remote, directory / remote.name)
                outcome = "downloaded" if done else "already valid"
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the others
                outcome = f"FAILED: {exc}"
                failed += 1
            print(f"{match.source} {match.match_id} {remote.name}: {outcome}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
