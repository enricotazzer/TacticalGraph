"""Loader for the demo bundle.

Resolves demo data from one of two places, in order:

1. `demo_data/` in the repo -- the ~8 MB committed bundle. Works on any checkout with no
   external drive, which is what makes the app shareable.
2. `DATA_ROOT` -- the full store, when the drive happens to be mounted.

Deliberately free of any `streamlit` import so it can be unit-tested and reused by scripts.
Caching belongs in the app layer (`st.cache_data`), not here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

import pandas as pd

from tacticalgraph.config import REPO_ROOT, clean_glob

log = logging.getLogger(__name__)

BUNDLE_DIR = REPO_ROOT / "demo_data"

# Secondary corpora live under here, one directory each, so the app can switch between them. The
# *primary* corpus stays at the top level rather than moving into this tree: every checkout, every
# test and every existing path expects `demo_data/manifest.json`, and relocating it to buy symmetry
# would break all of them for no gain a reader can see.
SECONDARY_DIR = BUNDLE_DIR / "corpora"

# Bundle file name -> path relative to DATA_ROOT, for the fallback path.
_FALLBACK = {
    "games.parquet": "spadl/games.parquet",
    "players.parquet": "spadl/players.parquet",
    "full_nodes.parquet": "networks/full_nodes.parquet",
    "full_edges.parquet": "networks/full_edges.parquet",
    "centrality_players.parquet": "networks/centrality_players.parquet",
    "centrality_player_season.parquet": "networks/centrality_player_season.parquet",
    "centrality_teams.parquet": "networks/centrality_teams.parquet",
    "role_embeddings.parquet": "models/role_embeddings.parquet",
    "role_gnn_both.pt": "models/role_gnn_both.pt",
    "windowed_sample_nodes.parquet": "networks/windowed_nodes.parquet",
    "windowed_sample_edges.parquet": "networks/windowed_edges.parquet",
    # Modules 3 and 4.
    "module3_test_predictions.parquet": "models/module3_test_predictions.parquet",
    "module4_chains_sample.parquet": "models/module4_chains.parquet",
    "chain_encoder.pt": "models/chain_encoder.pt",
}


# Module 6's decision inspector. Deliberately *not* in `_FALLBACK`: these live on the 360 corpus,
# which is never the corpus `DATA_ROOT` resolves to, so the fallback path has no way to reach them.
# A bundle without them degrades to a page that says so rather than to a stack trace.
FRAME_SAMPLE = "module5_frame_sample.parquet"


def decision_sample_name(split: str) -> str:
    return f"module5_decision_sample_{split}.parquet"


#: Event-level samples. The exporter writes them, git ignores them: StatsBomb's data may not be
#: redistributed. A fresh clone lacks them and the pages that browse them say so.
LOCAL_ONLY_PATTERNS: tuple[str, ...] = (
    "module3_pattern_timestamps.parquet",
    "module4_chains_sample.parquet",
    "module5_*_sample*.parquet",
    "pattern_review_sheet_*.csv",
)


def is_local_only(name: str) -> bool:
    """Whether a bundle file is kept out of the repository."""
    return any(fnmatch(Path(name).name, pattern) for pattern in LOCAL_ONLY_PATTERNS)


#: (corpus, team_id, team_name) for every corpus pooled into the team fingerprint.
TEAM_NAMES = "team_names.parquet"


def collect_team_names(
    team_mix: pd.DataFrame,
    read_teams: Callable[[str], pd.DataFrame | None],
    provider: str = "statsbomb",
) -> tuple[pd.DataFrame, list[str]]:
    """Names for the teams in `team_mix`, plus the corpora whose teams table was unavailable.

    Filtered to the pool's provider because providers number teams independently, so a
    two-provider corpus could otherwise hand back another club's name for the same id.
    """
    parts: list[pd.DataFrame] = []
    unnamed: list[str] = []
    for corpus, group in team_mix.groupby("corpus"):
        teams = read_teams(str(corpus))
        if teams is None:
            unnamed.append(str(corpus))
            continue
        if "provider" in teams.columns:
            teams = teams[teams["provider"] == provider]
        keep = teams[teams["team_id"].isin(group["team_id"])].drop_duplicates("team_id")
        parts.append(keep.assign(corpus=corpus)[["corpus", "team_id", "team_name"]])
    columns = ["corpus", "team_id", "team_name"]
    names = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    return names, unnamed


class BundleMissingError(FileNotFoundError):
    """Neither the committed bundle nor DATA_ROOT could satisfy a request."""


@dataclass
class DemoBundle:
    """Everything the demo app reads, plus provenance."""

    source: str  # "bundle" | "data_root"
    root: Path
    manifest: dict = field(default_factory=dict)
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- resolution
    def path(self, name: str) -> Path:
        """Locate one bundle member, falling back to DATA_ROOT's layout."""
        direct = self.root / name
        if direct.exists():
            return direct

        if self.source == "data_root" and name in _FALLBACK:
            candidate = self.root / _FALLBACK[name]
            if candidate.exists():
                return candidate

        raise BundleMissingError(
            f"{name!r} not found under {self.root}. Run "
            "`python scripts/export_demo_bundle.py` to build the demo bundle "
            "(requires DATA_ROOT with the full pipeline output)."
        )

    def table(self, name: str) -> pd.DataFrame:
        """Read a parquet member, memoised per bundle instance."""
        if name not in self._cache:
            self._cache[name] = pd.read_parquet(self.path(name))
        return self._cache[name]

    def has(self, name: str) -> bool:
        try:
            self.path(name)
            return True
        except BundleMissingError:
            return False

    def reports(self) -> dict[str, dict]:
        """All report JSONs, keyed by filename stem."""
        directory = self.root / "reports" if self.source == "bundle" else self.root / "reports"
        if not directory.exists():
            return {}
        out = {}
        for file in clean_glob(directory, "*.json"):
            try:
                out[file.stem] = json.loads(file.read_text())
            except json.JSONDecodeError:
                log.warning("skipping unparseable report %s", file)
        return out

    # ---------------------------------------------------------------- convenience
    @property
    def games(self) -> pd.DataFrame:
        return self.table("games.parquet")

    @property
    def players(self) -> pd.DataFrame:
        return self.table("players.parquet")

    @property
    def nodes(self) -> pd.DataFrame:
        return self.table("full_nodes.parquet")

    @property
    def edges(self) -> pd.DataFrame:
        return self.table("full_edges.parquet")

    @property
    def centrality(self) -> pd.DataFrame:
        return self.table("centrality_players.parquet")

    @property
    def centrality_season(self) -> pd.DataFrame:
        return self.table("centrality_player_season.parquet")

    @property
    def centrality_teams(self) -> pd.DataFrame:
        return self.table("centrality_teams.parquet")

    @property
    def embeddings(self) -> pd.DataFrame:
        return self.table("role_embeddings.parquet")

    @property
    def outcome_predictions(self) -> pd.DataFrame:
        """Module 3 per-(match, checkpoint) probabilities on the test fold."""
        return self.table("module3_test_predictions.parquet")

    @property
    def chains(self) -> pd.DataFrame:
        """Module 4 possession chains -- a cluster-stratified sample, not the full table.

        Headline numbers come from the report JSONs, which are computed over all 109,912
        chains; this table exists so individual examples can be browsed.
        """
        return self.table("module4_chains_sample.parquet")

    def embedding_matrix(self) -> tuple[pd.DataFrame, "pd.DataFrame"]:
        """Split the embedding table into (identity columns, embedding columns)."""
        frame = self.embeddings
        dims = [c for c in frame.columns if c.startswith("e") and c[1:].isdigit()]
        identity = [c for c in ("game_id", "team_id", "season", "provider", "player_id") if c in frame]
        return frame[identity], frame[dims]

    def decision_inspector(self) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """`(frames, scored_candidates)` for the sampled decisions, or None if not bundled.

        The two halves are written by different scripts that never communicate -- extraction knows
        the freeze frames, training knows the model -- so they agree only because both apply the
        same deterministic rule in `features.pass_options.sample_decision_ids`. This asserts that
        agreement rather than trusting it: a silent mismatch would pair one decision's frame with
        another's probabilities and draw a picture that is wrong in no visible way.
        """
        if not self.has(FRAME_SAMPLE):
            return None
        frames = self.table(FRAME_SAMPLE)
        split = str(frames["sample_split"].iloc[0])
        name = decision_sample_name(split)
        if not self.has(name):
            return None
        scored = self.table(name)
        if set(frames["original_event_id"]) != set(scored["original_event_id"]):
            log.warning(
                "%s and %s disagree on which decisions they cover; not showing the inspector",
                FRAME_SAMPLE, name,
            )
            return None
        return frames, scored

    def corpus_label(self) -> str:
        """Which competition this bundle was built from.

        Shown on every page because two corpora share a season key and a provider: without
        the competition named, a Premier League 2015/16 bundle is indistinguishable from a
        Serie A 2015/16 one, and every number would be attributed to the wrong league.
        """
        if self.manifest:
            label = self.manifest.get("corpus_label")
            if label:
                return str(label)
        return "unknown corpus"

    def provenance(self) -> str:
        if self.source == "bundle" and self.manifest:
            generated = self.manifest.get("generated_at", "unknown")
            sha = self.manifest.get("git_sha") or "no-commit"
            return (
                f"{self.corpus_label()} · committed bundle · generated {generated} · {sha}"
            )
        return f"{self.corpus_label()} · live DATA_ROOT · {self.root}"


def available_bundles() -> list[dict[str, str]]:
    """Every corpus bundle on disk: the primary one, plus any exported under `corpora/`.

    Returns `[{"slug", "label", "path", "primary"}]`, primary first. Discovery is by manifest
    rather than by directory name so a half-copied directory is simply not offered, instead of
    being offered and then failing when a page reads it.
    """
    found: list[dict[str, str]] = []
    primary = BUNDLE_DIR / "manifest.json"
    if primary.exists():
        manifest = json.loads(primary.read_text())
        found.append({
            "slug": str(manifest.get("corpus", "unknown")),
            "label": str(manifest.get("corpus_label", "unknown corpus")),
            "path": str(BUNDLE_DIR),
            "primary": "yes",
        })
    if SECONDARY_DIR.exists():
        for directory in sorted(p for p in SECONDARY_DIR.iterdir() if p.is_dir()):
            candidate = directory / "manifest.json"
            if not candidate.exists():
                continue
            manifest = json.loads(candidate.read_text())
            slug = str(manifest.get("corpus", directory.name))
            if any(entry["slug"] == slug for entry in found):
                continue  # the primary already covers it; do not offer the same corpus twice
            found.append({
                "slug": slug,
                "label": str(manifest.get("corpus_label", slug)),
                "path": str(directory),
                "primary": "no",
            })
    return found


def load_bundle(prefer_bundle: bool = True, corpus: str | None = None) -> DemoBundle:
    """Load the demo bundle, or fall back to the full store.

    `prefer_bundle=True` (the default) is what makes the app deterministic and portable: it
    reads the committed 8 MB snapshot even when the external drive happens to be attached, so
    what a reviewer sees does not depend on local state.
    """
    if corpus is not None:
        for entry in available_bundles():
            if entry["slug"] == corpus:
                root = Path(entry["path"])
                return DemoBundle(
                    source="bundle",
                    root=root,
                    manifest=json.loads((root / "manifest.json").read_text()),
                )
        raise BundleMissingError(
            f"no bundle for corpus {corpus!r}. Export one with "
            f"`python scripts/export_demo_bundle.py --corpus {corpus} --secondary`."
        )

    manifest_path = BUNDLE_DIR / "manifest.json"
    if prefer_bundle and manifest_path.exists():
        return DemoBundle(
            source="bundle", root=BUNDLE_DIR, manifest=json.loads(manifest_path.read_text())
        )

    # Fall back to the full store. Imported lazily so a missing/unmounted DATA_ROOT does not
    # break the bundle path.
    try:
        from tacticalgraph.config import Paths

        paths = Paths.load()
        if paths.derived.exists():
            return DemoBundle(source="data_root", root=paths.derived)
    except RuntimeError as exc:
        log.debug("DATA_ROOT unavailable: %s", exc)

    if manifest_path.exists():
        return DemoBundle(
            source="bundle", root=BUNDLE_DIR, manifest=json.loads(manifest_path.read_text())
        )

    raise BundleMissingError(
        f"no demo data found. Expected either {BUNDLE_DIR} (run "
        "`python scripts/export_demo_bundle.py`) or a mounted DATA_ROOT with the pipeline "
        "output."
    )


def verify_manifest(bundle: DemoBundle) -> list[str]:
    """Check every table's row count against the manifest.

    Guards against a stale bundle being shipped after the pipeline changed -- the app shows
    these discrepancies rather than silently presenting outdated numbers.
    """
    problems: list[str] = []
    for name, expected in (bundle.manifest.get("tables") or {}).items():
        try:
            actual = len(bundle.table(name))
        except BundleMissingError:
            if not is_local_only(name):
                problems.append(f"{name}: listed in manifest but missing from bundle")
            continue
        if actual != expected.get("rows"):
            problems.append(
                f"{name}: manifest says {expected.get('rows')} rows, file has {actual}"
            )
    return problems
