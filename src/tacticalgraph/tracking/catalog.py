"""The open tracking matches: identifiers, remote files and local directories.

* **IDSSE** (Bassek et al. 2025, CC BY 4.0): 7 matches, 2022/23, on figshare article
  28196177. Sizes and MD5 come from the figshare API.
* **SkillCorner** open data (MIT): 20 A-League matches, 2024/25, on GitHub. Only the tracking
  file is in Git LFS and has a published SHA-256; the three small files have neither a
  published size nor a checksum.

Dates are the kickoff dates given by the provider (UTC for IDSSE).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tacticalgraph.config import data_root


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    size: int | None
    checksum: str | None
    algorithm: str | None  # "md5" | "sha256" | None


@dataclass(frozen=True)
class TrackingMatch:
    source: str  # "idsse" | "skillcorner"
    match_id: str
    date: str  # ISO, from the provider
    home: str
    away: str
    files: tuple[RemoteFile, ...]


# (source, match_id) -> reason. A match is excluded only when a file proves unreadable.
EXCLUDED_MATCHES: dict[tuple[str, str], str] = {}


# --------------------------------------------------------------------------------------
# IDSSE
# --------------------------------------------------------------------------------------

_IDSSE_NAMES = (
    "DFL_02_01_matchinformation_{competition}_DFL-MAT-{match_id}.xml",
    "DFL_03_02_events_raw_{competition}_DFL-MAT-{match_id}.xml",
    "DFL_04_03_positions_raw_observed_{competition}_DFL-MAT-{match_id}.xml",
)

_BUNDESLIGA = "DFL-COM-000001"
_BUNDESLIGA_2 = "DFL-COM-000002"

# match_id, date, competition, home, away, then (figshare file id, bytes, md5) for
# match information, events and positions.
_IDSSE = (
    ("J03WOH", "2022-08-26", _BUNDESLIGA_2, "Fortuna Düsseldorf", "SSV Jahn Regensburg",
     (51643478, 11745, "b9710781d400dd812f62b0a6e3d7bce8"),
     (51643499, 635747, "ab66e51512f39d06f49f27dd3b4c2f40"),
     (51643520, 348945715, "3efff25a86a61768e7d253b4bba137a3")),
    ("J03WOY", "2022-09-10", _BUNDESLIGA_2, "Fortuna Düsseldorf", "F.C. Hansa Rostock",
     (51643481, 11952, "7b021e577fca917a63111d55cc29ae5b"),
     (51643502, 683018, "64b1be01d6ff6848168efebd56f344b9"),
     (51643523, 362567859, "4e1063e0a0ae499920cf68ac1aa3ab4e")),
    ("J03WPY", "2022-10-15", _BUNDESLIGA_2, "Fortuna Düsseldorf", "1. FC Nürnberg",
     (51643487, 11922, "65a4568e4f374af94d3c1015cbc7c4f5"),
     (51643505, 698898, "f68482441d38723d69f244f896482803"),
     (51643526, 371688499, "e56ff1336a334f8da51110fbe7cab764")),
    ("J03WQQ", "2022-11-05", _BUNDESLIGA_2, "Fortuna Düsseldorf", "FC St. Pauli",
     (51643484, 11932, "5979209af316a914ce57347d0633df6c"),
     (51643508, 732186, "b7e9d82af4034539d802319be6c57776"),
     (51643529, 356219423, "9105bad987191d3c3c362c1fce9a4fcd")),
    ("J03WR9", "2022-11-11", _BUNDESLIGA_2, "Fortuna Düsseldorf", "1. FC Kaiserslautern",
     (51643490, 11823, "5e2d580d3d8ed97e32959de90d04992b"),
     (51643511, 681050, "c13bc5efa5eca4a022cc678210b87d5f"),
     (51643532, 372934140, "e060bb7d7a5a3bfbd15bbf9bc631024d")),
    ("J03WMX", "2023-05-27", _BUNDESLIGA, "1. FC Köln", "FC Bayern München",
     (51643475, 11930, "bc5d5b21dbcf36aa30f4cd0428309f6b"),
     (51643493, 776578, "2d88e180a1f63c7e4157feb980fc7255"),
     (51643514, 418524833, "e4273a2adf5dbd9d4ec42def2f01905c")),
    ("J03WN1", "2023-05-27", _BUNDESLIGA, "VfL Bochum 1848", "Bayer 04 Leverkusen",
     (51643472, 11722, "37b0f85588c0acfb995fe633c7ac2e0d"),
     (51643496, 612114, "83e8ed7ea8e8ebbbdc61f61ac3534008"),
     (51643517, 391722803, "bacb2f609c1d1b0bfc906f6b9d4109f2")),
)


def _idsse_match(match_id, date, competition, home, away, *remote) -> TrackingMatch:
    files = tuple(
        RemoteFile(
            name=pattern.format(competition=competition, match_id=match_id),
            url=f"https://ndownloader.figshare.com/files/{file_id}",
            size=size,
            checksum=md5,
            algorithm="md5",
        )
        for pattern, (file_id, size, md5) in zip(_IDSSE_NAMES, remote, strict=True)
    )
    return TrackingMatch("idsse", match_id, date, home, away, files)


# --------------------------------------------------------------------------------------
# SkillCorner
# --------------------------------------------------------------------------------------

_SKILLCORNER_REPO = "SkillCorner/opendata/master/data/matches"

# match_id, date, home, away, then bytes and SHA-256 of the tracking file (LFS pointer).
_SKILLCORNER = (
    ("1874553", "2024-11-23", "Brisbane FC", "Adelaide United", 90729279,
     "ea97f58f8eaad925feaeacc6395ec24860dd80027af8a89450276adebd29d265"),
    ("1886347", "2024-11-30", "Auckland FC", "Newcastle", 89280839,
     "3577e2803da95390f8b2f85d47829eb55fbbfee6211c94adc65db0dc78e46b41"),
    ("1899585", "2024-12-07", "Auckland FC", "Wellington P FC", 85550410,
     "90b6289ec2181192d1793ec6240fbbe8225ff0219c7956710c6278c31a661100"),
    ("1925299", "2024-12-21", "Brisbane FC", "Perth Glory", 97091519,
     "48528be40ad82fa3e2b232e1af8d311705f7d6d119925ef199d2b59ea36fd3c9"),
    ("1927964", "2024-12-22", "Western Sydney", "Wellington P FC", 91049828,
     "858c7a756ca3d33017f864775af5999d2c0f364e58ab60ae040c8b9ebab17827"),
    # matches.json marks 1953632 "not_started" although all four files exist.
    ("1953632", "2024-12-31", "CC Mariners", "Melbourne City", 90027965,
     "1c2014f97c3eff1ce2475203512c9d126930d7599c036105c9ac442d1de1667e"),
    ("1959846", "2025-01-10", "Melbourne V FC", "Western United", 87710167,
     "5ba2d87f6fd1ba3138301b369bd9266be69416a2d799a3fba5b5ec8a52e1284b"),
    ("1986691", "2025-01-26", "Western Sydney", "Auckland FC", 88531597,
     "630e946950fe459f5e48872b01a36e6dfc319cf9027e7b98156150bb6e2c30f6"),
    ("1996436", "2025-02-01", "Auckland FC", "Macarthur FC", 88945845,
     "fab9d331e06f3042c83ac17798901b49bb259c99a8f3b319cd0146263cde65e7"),
    ("1996435", "2025-02-01", "Sydney FC", "Adelaide United", 88634016,
     "f42764d8bde290e8f738fa21141cadbed75408314b0b337bbf1d5a3444540a02"),
    ("2006229", "2025-03-07", "Melbourne City", "Macarthur FC", 90078007,
     "3ee193ba01f1fe2cbce087eca8a881c21b8b0ea3485ae6c3d7e32e8b2f51e738"),
    ("2006363", "2025-03-08", "Melbourne V FC", "CC Mariners", 90591887,
     "61dfdbd83f8e654127b249b8503f062338c14ec0c9e65404bcf70fb7c1346bd4"),
    ("2007448", "2025-03-15", "Perth Glory", "Brisbane FC", 90025383,
     "12d00d6e4257218812df6e4c4263c49387ba0313a83ff8d826c4416828f9c798"),
    ("2007721", "2025-03-16", "Auckland FC", "CC Mariners", 92872706,
     "fea913b8d4cbde8d85c6bdf5f1a4b3fd203b78227e976a171c8ab0946705d378"),
    ("2010085", "2025-04-05", "Melbourne City", "CC Mariners", 92516156,
     "04562d9754b2977c80430535e9b5733426bc4ce910db56fe7a3760876211ac5a"),
    ("2011166", "2025-04-12", "Wellington P FC", "Melbourne V FC", 87441570,
     "8ec2937050930d87e4f52b2d65515f70ef8edd0ae2814bf40155c4448133390e"),
    ("2013725", "2025-04-27", "Western United", "Sydney FC", 96059074,
     "13eb83329814ed5f5d73da8f8ab5c5979d6c8a7858e89e28a7fa8072f91fb250"),
    ("2015213", "2025-05-03", "Western United", "Auckland FC", 102030769,
     "413990d0024d84856ce1f2a16866b8887472c0cea22c61caef0d1f46505a609e"),
    ("2016236", "2025-05-09", "Western United", "Adelaide United", 94737872,
     "d78555f9dfd7d1ce9de38066d3c98e6d54417c6d45d73b1f1ce7e26f07263d8f"),
    ("2017461", "2025-05-17", "Melbourne V FC", "Auckland FC", 89543442,
     "59cfa5588efee041da439f44df5b5b92f2b7305571dc831164e3d05f7415787a"),
)


def _skillcorner_match(match_id, date, home, away, size, sha256) -> TrackingMatch:
    tracking = f"{match_id}_tracking_extrapolated.jsonl"
    lfs = f"https://media.githubusercontent.com/media/{_SKILLCORNER_REPO}/{match_id}"
    plain = f"https://raw.githubusercontent.com/{_SKILLCORNER_REPO}/{match_id}"
    small = tuple(
        RemoteFile(name, f"{plain}/{name}", None, None, None)
        for name in (
            f"{match_id}_match.json",
            f"{match_id}_dynamic_events.csv",
            f"{match_id}_phases_of_play.csv",
        )
    )
    files = (RemoteFile(tracking, f"{lfs}/{tracking}", size, sha256, "sha256"), *small)
    return TrackingMatch("skillcorner", match_id, date, home, away, files)


# --------------------------------------------------------------------------------------
# Lookups
# --------------------------------------------------------------------------------------

_MATCHES = tuple(_idsse_match(*row) for row in _IDSSE) + tuple(
    _skillcorner_match(*row) for row in _SKILLCORNER
)


def matches(source: str | None = None) -> tuple[TrackingMatch, ...]:
    return tuple(m for m in _MATCHES if source is None or m.source == source)


def get_match(source: str, match_id: str) -> TrackingMatch:
    for match in _MATCHES:
        if (match.source, match.match_id) == (source, match_id):
            return match
    raise KeyError(f"unknown tracking match: {source} {match_id}")


def raw_dir(source: str) -> Path:
    return data_root() / "raw" / "tracking" / source


def derived_dir(source: str, match_id: str) -> Path:
    return data_root() / "tracking" / source / match_id
