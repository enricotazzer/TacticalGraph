#!/usr/bin/env python
"""Export a small, self-contained demo bundle into the repo.

The full data store is ~1.5 GB on an external drive, which makes the project unshowable:
the demo app would only run on the machine that built it. This script copies the minimum
needed to drive every demo page into `demo_data/` (~8 MB), so `streamlit run app/Home.py`
works on any checkout with no external drive and no re-ingestion.

What makes 8 MB sufficient: `engineer_node_features()` derives every model input from the
node/edge tables alone, so the 55 MB SPADL action store and the 1.4 GB of raw provider JSON
are not needed for anything the demo shows.

    python scripts/export_demo_bundle.py
    python scripts/export_demo_bundle.py --windowed-matches 30
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tacticalgraph.config import CORPORA, DEFAULT_CORPUS, Paths  # noqa: E402
from tacticalgraph.demo.bundle import TEAM_NAMES, collect_team_names  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("export_demo_bundle")

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "demo_data"

# (source-relative-path, destination-name). Sources are resolved against DATA_ROOT.
COPY_TABLES: tuple[tuple[str, str], ...] = (
    ("spadl/games.parquet", "games.parquet"),
    ("spadl/players.parquet", "players.parquet"),
    # Team names, so a non-Serie-A corpus is not rendered as "team 39" everywhere: the
    # hand-maintained alias table only covers the two Serie A providers.
    ("spadl/teams.parquet", "teams.parquet"),
    ("networks/full_nodes.parquet", "full_nodes.parquet"),
    ("networks/full_edges.parquet", "full_edges.parquet"),
    ("networks/centrality_players.parquet", "centrality_players.parquet"),
    ("networks/centrality_player_season.parquet", "centrality_player_season.parquet"),
    ("networks/centrality_teams.parquet", "centrality_teams.parquet"),
    ("models/role_embeddings.parquet", "role_embeddings.parquet"),
    # Module 3 output. Small enough to ship whole (6,080 test rows).
    ("models/module3_test_predictions.parquet", "module3_test_predictions.parquet"),
    # Module 0's measurement table: one row per team-match across all 23 audited corpora, with
    # corpus, season and provider baked in as columns. Portable in the same sense as Module 5's
    # pass table -- everything needed to reproduce the league baseline, with no DATA_ROOT and no
    # corpus machinery, which is what makes it usable as a Kaggle Dataset.
    ("models/module0_per_team_match.parquet", "module0_per_team_match.parquet"),
    # Module 2's team fingerprint: 80 teams x 4 roles with by-match intervals, and the squad
    # concentration beside it. The absence-effect table ships too, because the module's headline
    # is a null and a reader should be able to check the null rather than take it on trust.
    ("models/module2_team_mix.parquet", "module2_team_mix.parquet"),
    ("models/module2_role_concentration.parquet", "module2_role_concentration.parquet"),
    ("models/module2_absence_effects.parquet", "module2_absence_effects.parquet"),
    # The four repairs. The substitution effects ship because the module's central claim is a
    # null and a reader should be able to check it; the frontier ships because it is the finding
    # the four failures traced out.
    ("models/module2_substitution_effects.parquet", "module2_substitution_effects.parquet"),
    ("models/module2_frontier.parquet", "module2_frontier.parquet"),
    # Module 3's playbook: the surviving claims after Benjamini-Hochberg correction, the
    # top-N over-used signature per team, and the chain-instance timestamps for video review
    # behind every surviving signature. All three ship so a reader can check the family rather
    # than take the surviving count on trust.
    ("models/module3_playbook.parquet", "module3_playbook.parquet"),
    ("models/module3_top_signatures.parquet", "module3_top_signatures.parquet"),
    ("models/module3_pattern_timestamps.parquet", "module3_pattern_timestamps.parquet"),
)

# The full chain table is 109,912 rows / 6.2 MB. The app reads every *headline* number from the
# report JSONs (computed on all chains), and needs the table only to browse individual examples,
# so a cluster-stratified sample is shipped instead.
CHAINS_SAMPLE_PER_CLUSTER = 1500

COPY_FILES: tuple[tuple[str, str], ...] = (
    ("models/role_gnn_both.pt", "role_gnn_both.pt"),
    ("models/chain_encoder.pt", "chain_encoder.pt"),
)

# Review sheets are CSV so a human can open them in a spreadsheet; carried in the bundle so the
# app can report the review status without needing DATA_ROOT.
COPY_CSV_GLOB = "pattern_review_sheet_*.csv"


def _subsample_windowed(paths: Paths, n_matches: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Windowed networks for a handful of matches.

    The full windowed tables are ~17 MB across 24,320 networks -- too large to commit for
    what Module 3's page needs, which is one real window sequence to look at. Matches are
    taken from both seasons so the page can show either provider.
    """
    nodes = pd.read_parquet(paths.networks / "windowed_nodes.parquet")
    edges = pd.read_parquet(paths.networks / "windowed_edges.parquet")

    per_season = max(n_matches // 2, 1)
    keep: list[int] = []
    for _, group in nodes.groupby("season"):
        keep.extend(sorted(group["game_id"].unique())[:per_season])

    return (
        nodes[nodes["game_id"].isin(keep)].reset_index(drop=True),
        edges[edges["game_id"].isin(keep)].reset_index(drop=True),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windowed-matches", type=int, default=20)
    parser.add_argument("--clean", action="store_true", help="wipe the destination first")
    parser.add_argument(
        "--secondary", action="store_true",
        help="write to demo_data/corpora/<slug>/ instead of demo_data/, so the app's corpus "
             "switcher can offer this corpus alongside the primary one",
    )
    parser.add_argument(
        "--corpus", default=DEFAULT_CORPUS, choices=sorted(CORPORA),
        help="which competition corpus to use (default: %(default)s)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    # Rebound rather than threaded through sixteen call sites. A secondary export is the same
    # bundle in a different place, so the only thing that varies is the destination root.
    global BUNDLE_DIR
    if args.secondary:
        BUNDLE_DIR = REPO_ROOT / "demo_data" / "corpora" / args.corpus

    # Writing one corpus's bundle over another's leaves the previous corpus's reports behind,
    # because only the *tables* are overwritten by name -- reports are copied by glob and never
    # deleted. The result is a bundle whose Premier League tables sit beside Serie A's
    # cross-season reports, which reads as a successful export. This has happened twice; the
    # exporter now refuses rather than relying on the operator remembering --clean.
    #
    # Checked before anything reads DATA_ROOT: it is a fact about the bundle directory, and
    # a guard that only fires when the external drive happens to be plugged in is not a guard.
    existing = BUNDLE_DIR / "manifest.json"
    if not args.clean and existing.exists():
        previous = json.loads(existing.read_text()).get("corpus")
        if previous and previous != args.corpus:
            log.error(
                "%s currently holds the %r bundle and you asked for %r. Re-run with --clean; "
                "writing over it would keep %r's reports beside %r's tables.",
                BUNDLE_DIR, previous, args.corpus, previous, args.corpus,
            )
            return 1


    paths = Paths.load(args.corpus)

    if args.clean and BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    (BUNDLE_DIR / "reports").mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        **stamp(),
        "source": f"corpora/{paths.corpus}",  # under DATA_ROOT; no local path is published
        # Named explicitly: Serie A 2015/16 and Premier League 2015/16 share both a season
        # key and a provider, so without this the app cannot tell which league it is showing.
        "corpus": paths.corpus,
        "corpus_label": paths.spec.label,
        "corpus_notes": paths.spec.notes,
        "tables": {},
        "files": {},
        "reports": [],
    }

    missing: list[str] = []

    for source_rel, dest_name in COPY_TABLES:
        source = paths.derived / source_rel
        if not source.exists():
            missing.append(source_rel)
            continue
        frame = pd.read_parquet(source)
        dest = BUNDLE_DIR / dest_name
        frame.to_parquet(dest, index=False)
        manifest["tables"][dest_name] = {
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "size_kb": round(dest.stat().st_size / 1e3, 1),
            "source": source_rel,
        }
        log.info("%-38s %7d rows  %8.1f KB", dest_name, len(frame), dest.stat().st_size / 1e3)

    # The fingerprint covers teams pooled from several corpora, while `teams.parquet` above
    # names only the exported one. A separate table, so no reader of `teams.parquet` suddenly
    # sees other leagues' teams.
    mix_source = paths.derived / "models" / "module2_team_mix.parquet"
    if mix_source.exists():

        def _read_teams(slug: str) -> pd.DataFrame | None:
            source = Paths.load(slug).derived / "spadl" / "teams.parquet"
            return pd.read_parquet(source) if source.exists() else None

        names, unnamed = collect_team_names(pd.read_parquet(mix_source), _read_teams)
        missing.extend(f"{slug}/spadl/teams.parquet" for slug in unnamed)
        dest = BUNDLE_DIR / TEAM_NAMES
        names.to_parquet(dest, index=False)
        manifest["tables"][TEAM_NAMES] = {
            "rows": int(len(names)),
            "columns": int(names.shape[1]),
            "size_kb": round(dest.stat().st_size / 1e3, 1),
            "source": "<pooled corpus>/spadl/teams.parquet",
        }
        log.info("%-38s %7d rows  %8.1f KB", TEAM_NAMES, len(names), dest.stat().st_size / 1e3)

    for source_rel, dest_name in COPY_FILES:
        source = paths.derived / source_rel
        if not source.exists():
            missing.append(source_rel)
            continue
        shutil.copy2(source, BUNDLE_DIR / dest_name)
        manifest["files"][dest_name] = {
            "size_kb": round((BUNDLE_DIR / dest_name).stat().st_size / 1e3, 1),
            "source": source_rel,
        }
        log.info("%-38s %18.1f KB", dest_name, (BUNDLE_DIR / dest_name).stat().st_size / 1e3)

    # Module 4 chains, stratified by cluster so every cluster is browsable.
    chains_source = paths.derived / "models" / "module4_chains.parquet"
    if chains_source.exists():
        chains = pd.read_parquet(chains_source)
        cluster_columns = [c for c in chains.columns if c.startswith("cluster_")]
        if cluster_columns:
            rng = np.random.default_rng(0)
            keep = set()
            for column in cluster_columns:
                for _, group in chains.groupby(column):
                    size = min(len(group), CHAINS_SAMPLE_PER_CLUSTER)
                    keep.update(rng.choice(group.index.to_numpy(), size, replace=False).tolist())
            sample = chains.loc[sorted(keep)].reset_index(drop=True)
        else:
            sample = chains
        dest = BUNDLE_DIR / "module4_chains_sample.parquet"
        sample.to_parquet(dest, index=False)
        manifest["tables"]["module4_chains_sample.parquet"] = {
            "rows": int(len(sample)),
            "columns": int(sample.shape[1]),
            "size_kb": round(dest.stat().st_size / 1e3, 1),
            "source": "models/module4_chains.parquet (stratified sample)",
            "full_rows": int(len(chains)),
        }
        log.info("%-38s %7d rows  %8.1f KB (of %d)", "module4_chains_sample.parquet",
                 len(sample), dest.stat().st_size / 1e3, len(chains))
    else:
        missing.append("models/module4_chains.parquet")

    # Windowed sample, for Module 3's spec page.
    if (paths.networks / "windowed_nodes.parquet").exists():
        window_nodes, window_edges = _subsample_windowed(paths, args.windowed_matches)
        for name, frame in (
            ("windowed_sample_nodes.parquet", window_nodes),
            ("windowed_sample_edges.parquet", window_edges),
        ):
            dest = BUNDLE_DIR / name
            frame.to_parquet(dest, index=False)
            manifest["tables"][name] = {
                "rows": int(len(frame)),
                "columns": int(frame.shape[1]),
                "size_kb": round(dest.stat().st_size / 1e3, 1),
                "source": "networks/windowed_*.parquet (subsampled)",
                "matches": int(frame["game_id"].nunique()),
            }
            log.info("%-38s %7d rows  %8.1f KB", name, len(frame), dest.stat().st_size / 1e3)
    else:
        missing.append("networks/windowed_nodes.parquet")

    # Report JSONs: small, and they carry every published metric.
    for report in sorted(paths.reports.glob("*.json")):
        if report.name.startswith("._"):  # exFAT sidecar
            continue
        shutil.copy2(report, BUNDLE_DIR / "reports" / report.name)
        manifest["reports"].append(report.name)

    # Module 5 lives on the 360 corpus, which is never the corpus being exported: Modules 1-4
    # belong on a league season and Module 5 needs freeze frames, which only the World Cup has.
    # Its reports are a few KB of JSON, so the app can show all six modules from one bundle
    # rather than forcing a corpus switch mid-demo. The page states the corpus explicitly.
    for slug, spec in CORPORA.items():
        if not spec.has_360 or slug == paths.corpus:
            continue
        try:
            other = Paths.load(slug)
        except Exception as exc:  # noqa: BLE001 - a missing 360 corpus must not fail the export
            log.warning("skipping Module 5 reports from %s: %s", slug, exc)
            continue
        for report in sorted(other.reports.glob("module5_*.json")):
            if report.name.startswith("._"):
                continue
            shutil.copy2(report, BUNDLE_DIR / "reports" / report.name)
            manifest["reports"].append(report.name)
            log.info("%-38s (module 5, from %s)", report.name, slug)

        # Module 6's decision inspector needs the frames themselves, not just the metrics. Only
        # the sampled slices ship: the full candidate table is 17 MB and the raw frames are 1.8 M
        # objects, neither of which belongs in a committed bundle.
        for source in sorted(other.derived.glob("module5_frame_sample.parquet")) + sorted(
            other.derived.glob("module5_decision_sample_*.parquet")
        ):
            if source.name.startswith("._"):
                continue
            frame = pd.read_parquet(source)
            dest = BUNDLE_DIR / source.name
            frame.to_parquet(dest, index=False)
            manifest["tables"][source.name] = {
                "rows": int(len(frame)),
                "columns": int(frame.shape[1]),
                "size_kb": round(dest.stat().st_size / 1e3, 1),
                "source": f"{slug}/{source.name}",
            }
            log.info("%-38s %7d rows  %8.1f KB (module 6, from %s)",
                     source.name, len(frame), dest.stat().st_size / 1e3, slug)

    # Module 3 is reported on Serie A as well, as the cross-provider check. Its reports have the
    # same file names in every corpus, so the second one gets a subdirectory. Only the canonical
    # runs: the documents quote no tagged variant from there.
    if paths.corpus == "premier_league":
        other_reports = Paths.load("serie_a").reports
        for report in sorted(other_reports.glob("module3_outcome_*_seed[0-9].json")):
            dest = BUNDLE_DIR / "reports" / "serie_a" / report.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(report, dest)
            manifest["reports"].append(f"serie_a/{report.name}")

    # Module 4 human-review sheets (blank verdict column until a person fills them in).
    for sheet in sorted(paths.reports.glob(COPY_CSV_GLOB)):
        if sheet.name.startswith("._"):
            continue
        shutil.copy2(sheet, BUNDLE_DIR / "reports" / sheet.name)
        manifest["reports"].append(sheet.name)

    if missing:
        log.warning(
            "missing %d source(s): %s -- run the earlier pipeline stages first",
            len(missing),
            missing,
        )
        manifest["missing_sources"] = missing

    (BUNDLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Secondary bundles live at `demo_data/corpora/<slug>/`, i.e. *inside* the primary one, so a
    # naive rglob counts them and reports a 21 MB bundle when the shipped one is 8 MB. They are
    # gitignored and independently exported; only what this run actually wrote belongs in the total.
    secondary_root = BUNDLE_DIR / "corpora"
    total_mb = sum(
        f.stat().st_size
        for f in BUNDLE_DIR.rglob("*")
        if f.is_file() and secondary_root not in f.parents
    ) / 1e6
    log.info("bundle: %d tables, %d reports, %.2f MB total",
             len(manifest["tables"]), len(manifest["reports"]), total_mb)
    print(f"\nwrote {BUNDLE_DIR} ({total_mb:.2f} MB)")
    if missing:
        print(f"WARNING: {len(missing)} source(s) missing -- bundle is incomplete")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
