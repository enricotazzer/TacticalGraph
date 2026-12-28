"""Path and dataset configuration.

All bulk data lives outside the repo, on an external drive, because the internal disk
has under 2 GB free. `DATA_ROOT` is read from the environment (or a `.env` file at the
repo root) and every path in the project is derived from it -- nothing is hardcoded.

The drive is removable, so `data_root()` fails loudly rather than silently creating an
empty tree at a mountpoint that is not actually mounted.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# exFAT volumes (the T7) accumulate AppleDouble sidecar files: for every `spadl` dir
# macOS also writes `._spadl`. They are not parquet and must never reach a reader.
APPLEDOUBLE_PREFIX = "._"

# Defined before `Paths` because it is a dataclass field default, evaluated at class
# creation. The registry it indexes (`CORPORA`) is built further down and only read inside
# methods, so it may be defined later.
DEFAULT_CORPUS = "serie_a"


def _load_dotenv() -> None:
    """Minimal .env loader. Avoids importing python-dotenv just for one variable."""
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def data_root() -> Path:
    """Resolve DATA_ROOT, verifying the external drive is actually mounted."""
    if not os.environ.get("DATA_ROOT"):
        _load_dotenv()
    raw = os.environ.get("DATA_ROOT")
    if not raw:
        raise RuntimeError(
            "DATA_ROOT is not set. Copy .env.example to .env and point DATA_ROOT at a "
            "location with ~5 GB free (the internal disk does not have it)."
        )
    root = Path(raw).expanduser()

    # A path under /Volumes that does not exist almost always means "drive unplugged",
    # which is worth a clearer message than a downstream FileNotFoundError.
    if not root.exists():
        parents = list(root.parents)
        if len(parents) >= 2 and parents[-2] == Path("/Volumes"):
            volume = parents[-3] if len(parents) >= 3 else root
            if not volume.exists():
                raise RuntimeError(
                    f"DATA_ROOT={root} is on volume {volume}, which is not mounted. "
                    "Plug the drive in (or repoint DATA_ROOT) and retry."
                )
        root.mkdir(parents=True, exist_ok=True)
    return root


def clean_glob(directory: Path, pattern: str) -> list[Path]:
    """Glob that drops macOS AppleDouble sidecars written onto exFAT volumes."""
    return sorted(
        p for p in directory.glob(pattern) if not p.name.startswith(APPLEDOUBLE_PREFIX)
    )


@dataclass(frozen=True)
class Paths:
    """Derived layout under DATA_ROOT, namespaced by corpus.

    Two competitions can share a provider and a season key -- Serie A 2015/16 and Premier
    League 2015/16 are both `statsbomb` / `2015-2016`. Partitioning only by season and
    provider would therefore collide, silently merging two competitions into one table.

    Rather than thread a `competition` column through every table, reader and split, each
    corpus gets its own subtree and every derived path hangs off it. `raw/` is deliberately
    *outside* that namespace: StatsBomb event files are keyed by globally unique match id, so
    two corpora can share one download cache instead of duplicating 1.4 GB.
    """

    root: Path
    corpus: str = DEFAULT_CORPUS

    @classmethod
    def load(cls, corpus: str = DEFAULT_CORPUS) -> "Paths":
        if corpus not in CORPORA:
            raise ValueError(
                f"unknown corpus {corpus!r}; known: {sorted(CORPORA)}"
            )
        return cls(root=data_root(), corpus=corpus)

    @property
    def spec(self) -> "CorpusSpec":
        return CORPORA[self.corpus]

    @property
    def derived(self) -> Path:
        """Everything this project computes, isolated per corpus."""
        return self.root / "corpora" / self.corpus

    # -- shared across corpora (keyed by globally unique match id) --
    @property
    def raw_statsbomb(self) -> Path:
        return self.root / "raw" / "statsbomb"

    @property
    def raw_statsbomb_360(self) -> Path:
        """360 freeze frames, keyed by the same globally unique match id as the events.

        Shared rather than per-corpus for the same reason `raw_statsbomb` is: only one corpus
        has 360 today, but the tree is keyed by match id and a second one would reuse, not
        collide. StatsBomb's own path segment is `three-sixty`, which is what
        `download_statsbomb_season` requests, so the local name matches the remote one.
        """
        return self.root / "raw" / "statsbomb" / "three-sixty"

    @property
    def raw_wyscout(self) -> Path:
        return self.root / "raw" / "wyscout"

    # -- per corpus --
    @property
    def spadl(self) -> Path:
        return self.derived / "spadl"

    @property
    def enrichment(self) -> Path:
        """StatsBomb-only fields, quarantined: validation use only, never model input."""
        return self.derived / "enrichment"

    @property
    def networks(self) -> Path:
        return self.derived / "networks"

    @property
    def models(self) -> Path:
        return self.derived / "models"

    @property
    def figures(self) -> Path:
        return self.derived / "figures"

    @property
    def reports(self) -> Path:
        return self.derived / "reports"

    def ensure(self) -> "Paths":
        for path in (
            self.raw_statsbomb,
            self.raw_wyscout,
            self.spadl,
            self.enrichment,
            self.networks,
            self.models,
            self.figures,
            self.reports,
        ):
            path.mkdir(parents=True, exist_ok=True)
        return self


# --------------------------------------------------------------------------------------
# Dataset definitions
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeasonSpec:
    """One competition-season, and where it comes from."""

    key: str  # partition value, e.g. "2015-2016"
    provider: str  # "statsbomb" | "wyscout"
    label: str
    n_matches_expected: int


# Serie A is the target competition. StatsBomb open data contains exactly one usable
# Serie A season (2015/16; the 1986/87 entry has a single match), so the second season
# comes from the Wyscout public dataset. This is the whole reason a harmonization layer
# exists in this project -- see README.
SERIE_A_STATSBOMB = SeasonSpec(
    key="2015-2016",
    provider="statsbomb",
    label="Serie A 2015/2016",
    n_matches_expected=380,
)
SERIE_A_WYSCOUT = SeasonSpec(
    key="2017-2018",
    provider="wyscout",
    label="Serie A 2017/2018",
    n_matches_expected=380,
)
SEASONS: tuple[SeasonSpec, ...] = (SERIE_A_STATSBOMB, SERIE_A_WYSCOUT)

# Premier League 2015/16: a *complete* 380-match season from a single provider. This is the
# corpus the event-based modules (1-4) belong on, because it removes the confound that limits
# the Serie A results -- there, the season change and the provider change are the same event,
# so a drop on the test fold cannot be attributed to either. Here train/val/test are
# matchweeks of one season logged by one provider, so a drop is the model's fault.
#
# It has no 360 data (0 of 380 matches), which is why it cannot host the phase/formation work.
PREMIER_LEAGUE_2015 = SeasonSpec(
    key="2015-2016",
    provider="statsbomb",
    label="Premier League 2015/2016",
    n_matches_expected=380,
)

# FIFA World Cup 2022: the only corpus here with 360 freeze frames, and the only reason it
# exists. Module 5 needs to know where the *other* players were, which no amount of event data
# supplies. 64 matches is far too few for Module 3 (whose unit is a match) but ample for Module 5
# (whose unit is a pass, ~50k of them), so this corpus hosts Module 5 and nothing else.
#
# The cost is honest and worth stating: it is a tournament, not a league, so it departs from the
# framing the rest of the project keeps, and its knockout rounds differ systematically from its
# group stage. See `eval.splits` for how that confound is controlled.
WORLD_CUP_2022 = SeasonSpec(
    key="2022",
    provider="statsbomb",
    label="FIFA World Cup 2022",
    n_matches_expected=64,
)

STATSBOMB_BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# StatsBomb open-data identifiers for Serie A 2015/16, kept as module constants for
# backwards compatibility with the original single-corpus scripts.
STATSBOMB_COMPETITION_ID = 12
STATSBOMB_SEASON_ID = 27


@dataclass(frozen=True)
class CorpusSpec:
    """A competition-level corpus: its seasons, its provenance, and how it may be split.

    `split_kinds` is authoritative. A single-season corpus has no cross-season split, and
    asking for one must fail loudly rather than silently return empty folds.
    """

    slug: str
    label: str
    seasons: tuple[SeasonSpec, ...]
    split_kinds: tuple[str, ...]
    # StatsBomb (competition_id, season_id) pairs to ingest; empty for non-StatsBomb sources.
    statsbomb_ids: tuple[tuple[int, int], ...] = ()
    uses_wyscout: bool = False
    has_360: bool = False
    notes: str = ""
    # Module 0 groups competitions rather than naming them: a comparison is only meaningful
    # within a gender and within a format, and only over seasons the coverage audit accepted.
    # Keeping these on the spec is what stops the analysis layer hardcoding lists of slugs.
    gender: str = "male"
    competition_format: str = "league"  # "league" | "tournament"
    coverage: str = "complete"  # "complete" | "curtailed"; audited, never assumed
    # Counted per match from `match_status_360`, not read from competitions.json's
    # `match_available_360`. The competition-level flag is set for AFCON 2023, which has frames
    # for exactly 1 of its 52 matches -- trusting it put a 52 in this repo's own 360 inventory.
    n_360_matches: int = 0

    @property
    def n_matches_expected(self) -> int:
        return sum(s.n_matches_expected for s in self.seasons)


SERIE_A_CORPUS = CorpusSpec(
    slug="serie_a",
    label="Serie A 2015/16 + 2017/18",
    seasons=(SERIE_A_STATSBOMB, SERIE_A_WYSCOUT),
    split_kinds=("cross_season", "within_season"),
    statsbomb_ids=((12, 27),),
    uses_wyscout=True,
    has_360=False,
    gender="male",
    competition_format="league",
    notes=(
        "Two providers by necessity: StatsBomb open data has exactly one usable Serie A "
        "season. Retained as a cross-provider generalisation study."
    ),
)

PREMIER_LEAGUE_CORPUS = CorpusSpec(
    slug="premier_league",
    label="Premier League 2015/16",
    seasons=(PREMIER_LEAGUE_2015,),
    split_kinds=("matchweek",),
    statsbomb_ids=((2, 27),),
    uses_wyscout=False,
    has_360=False,
    gender="male",
    competition_format="league",
    notes=(
        "Complete 380-match single-provider season. No provider confound; split by "
        "matchweek. No 360 data on any match."
    ),
)

WORLD_CUP_CORPUS = CorpusSpec(
    slug="world_cup_2022",
    label="FIFA World Cup 2022",
    seasons=(WORLD_CUP_2022,),
    split_kinds=("tournament_stage", "group_stage"),
    statsbomb_ids=((43, 106),),
    uses_wyscout=False,
    has_360=True,
    gender="male",
    competition_format="tournament",
    notes=(
        "The only corpus with 360 freeze frames (64 of 64 matches), which is what Module 5 "
        "needs and no event stream supplies. Hosts Module 5 only: 64 matches is too few for "
        "Module 3, whose unit is a match, while Module 5's unit is a pass."
    ),
)

# --------------------------------------------------------------------------------------
# Module 0: the league-wide baseline corpus
# --------------------------------------------------------------------------------------
# Every entry below was classified `complete` -- or, for WSL 2019/20, `curtailed` -- by
# `scripts/audit_coverage.py`, against a rule fixed before the audit ran. The 57 competition-
# seasons it classified `sample` are deliberately absent. StatsBomb's league releases are mostly
# non-random subsets (1. Bundesliga 2023/24 is 34 matches of 306; all fifteen Champions League
# seasons are a single final), and pooling those with a 380-match season would report the
# provider's release schedule as a finding about football.
#
# Note what survives the audit, because it decides what Module 0 can claim: **exactly one
# complete men's league season**, 2015/16, shared by four leagues. The season-over-season axis
# exists only in the women's game -- the FA WSL's four seasons are the single longitudinal league
# panel in the entire open corpus.
#
# Fields: slug, competition_id, season_id, label, season key, matches, split kinds, gender,
# format, coverage, matches with 360.
_MODULE0_SEASONS: tuple[
    tuple[str, int, int, str, str, int, tuple[str, ...], str, str, str, int], ...
] = (
    # -- Women's leagues: the only multi-season league panel available.
    ("fa_womens_super_league_2018_2019", 37, 4, "FA Women's Super League 2018/2019", "2018-2019", 107, ("matchweek",), "female", "league", "complete", 0),
    ("fa_womens_super_league_2019_2020", 37, 42, "FA Women's Super League 2019/2020", "2019-2020", 87, ("matchweek",), "female", "league", "curtailed", 0),
    ("fa_womens_super_league_2020_2021", 37, 90, "FA Women's Super League 2020/2021", "2020-2021", 131, ("matchweek",), "female", "league", "complete", 0),
    ("fa_womens_super_league_2023_2024", 37, 281, "FA Women's Super League 2023/2024", "2023-2024", 132, ("matchweek",), "female", "league", "complete", 0),
    ("frauen_bundesliga_2023_2024", 135, 281, "Frauen Bundesliga 2023/2024", "2023-2024", 132, ("matchweek",), "female", "league", "complete", 0),
    ("liga_f_2023_2024", 182, 281, "Liga F 2023/2024", "2023-2024", 240, ("matchweek",), "female", "league", "complete", 0),
    ("nwsl_2023", 49, 107, "NWSL 2023", "2023", 137, ("matchweek",), "female", "league", "complete", 0),
    ("serie_a_women_2023_2024", 131, 281, "Serie A Women 2023/2024", "2023-2024", 130, ("matchweek",), "female", "league", "complete", 0),
    # -- Men's leagues. Four of these five share one season; that is the whole constraint.
    ("la_liga_2015_2016", 11, 27, "La Liga 2015/2016", "2015-2016", 380, ("matchweek",), "male", "league", "complete", 0),
    ("ligue_1_2015_2016", 7, 27, "Ligue 1 2015/2016", "2015-2016", 377, ("matchweek",), "male", "league", "complete", 0),
    ("indian_super_league_2021_2022", 1238, 108, "Indian Super League 2021/2022", "2021-2022", 115, ("matchweek",), "male", "league", "complete", 0),
    # -- Tournaments. Two time points per competition: a comparison, never a trend.
    ("fifa_world_cup_2018", 43, 3, "FIFA World Cup 2018", "2018", 64, ("tournament_stage", "group_stage"), "male", "tournament", "complete", 0),
    ("uefa_euro_2020", 55, 43, "UEFA Euro 2020", "2020", 51, ("tournament_stage", "group_stage"), "male", "tournament", "complete", 51),
    ("uefa_euro_2024", 55, 282, "UEFA Euro 2024", "2024", 51, ("tournament_stage", "group_stage"), "male", "tournament", "complete", 51),
    ("african_cup_of_nations_2023", 1267, 107, "African Cup of Nations 2023", "2023", 52, ("tournament_stage", "group_stage"), "male", "tournament", "complete", 1),
    ("copa_america_2024", 223, 282, "Copa America 2024", "2024", 32, ("tournament_stage", "group_stage"), "male", "tournament", "complete", 0),
    ("womens_world_cup_2019", 72, 30, "Women's World Cup 2019", "2019", 52, ("tournament_stage", "group_stage"), "female", "tournament", "complete", 0),
    ("womens_world_cup_2023", 72, 107, "Women's World Cup 2023", "2023", 64, ("tournament_stage", "group_stage"), "female", "tournament", "complete", 64),
    ("uefa_womens_euro_2022", 53, 106, "UEFA Women's Euro 2022", "2022", 31, ("tournament_stage", "group_stage"), "female", "tournament", "complete", 31),
    ("uefa_womens_euro_2025", 53, 315, "UEFA Women's Euro 2025", "2025", 31, ("tournament_stage", "group_stage"), "female", "tournament", "complete", 31),
)


def _module0_corpus(entry: tuple) -> CorpusSpec:
    """Build one Module 0 corpus. Generated rather than hand-written because there are twenty
    of them and a transcription slip would bind a corpus to the wrong season id in silence."""
    slug, comp_id, season_id, label, key, n_matches, kinds, gender, fmt, coverage, n_360 = entry
    return CorpusSpec(
        slug=slug,
        label=label,
        seasons=(SeasonSpec(key=key, provider="statsbomb", label=label, n_matches_expected=n_matches),),
        split_kinds=kinds,
        statsbomb_ids=((comp_id, season_id),),
        uses_wyscout=False,
        has_360=n_360 > 0,  # measured per match by the audit, not read from the index flag
        n_360_matches=n_360,
        gender=gender,
        competition_format=fmt,
        coverage=coverage,
        notes="Module 0 baseline corpus; see reports/coverage_audit.json for its verdict.",
    )


MODULE0_CORPORA: dict[str, CorpusSpec] = {
    entry[0]: _module0_corpus(entry) for entry in _MODULE0_SEASONS
}


CORPORA: dict[str, CorpusSpec] = {
    SERIE_A_CORPUS.slug: SERIE_A_CORPUS,
    PREMIER_LEAGUE_CORPUS.slug: PREMIER_LEAGUE_CORPUS,
    WORLD_CUP_CORPUS.slug: WORLD_CUP_CORPUS,
    **MODULE0_CORPORA,
}

# Union of split kinds across all corpora, for `--split` argparse choices. The *valid* set
# for a given run is narrower and is enforced by `eval.splits.temporal_split` against the
# corpus spec -- argparse only rejects typos.
ALL_SPLIT_KINDS: tuple[str, ...] = tuple(
    dict.fromkeys(k for spec in CORPORA.values() for k in spec.split_kinds)
)

# Wyscout public dataset (Pappalardo et al. 2019), figshare collection 4415000.
WYSCOUT_COLLECTION_URL = "https://api.figshare.com/v2/collections/4415000/articles"
WYSCOUT_COUNTRY = "Italy"  # selects Serie A 2017/18 out of the 7 bundled competitions

# Pitch dimensions SPADL normalises to (metres).
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
