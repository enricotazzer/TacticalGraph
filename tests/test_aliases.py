"""Cross-provider player matching: the surname fallback must not ignore given names."""

from __future__ import annotations

import pandas as pd
import pytest

from tacticalgraph.data.aliases import match_players


def _pairs(sb: str, wy: str, column: str = "player_name") -> pd.DataFrame:
    return match_players(
        pd.DataFrame({"player_id": [1], "player_name": [sb]}),
        pd.DataFrame({"player_id": [2], column: [wy]}),
        wy_name_col=column,
    )


@pytest.mark.parametrize(
    "sb,wy",
    [("Andrea Coda", "M. Coda"), ("Andrea Lazzari", "M. Lazzari"),
     ("Seydou Kéita", "C. Keita")],
)
def test_conflicting_initials_are_not_matched(sb, wy):
    assert _pairs(sb, wy).empty


@pytest.mark.parametrize("column", ["player_name", "shortName"])
@pytest.mark.parametrize(
    "sb,wy",
    [
        ("Gonzalo Higuaín", "G. Higuaín"),
        ("Arlind Afrim Ajeti", "A. Ajeti"),
        ("José María Callejón", "M. Callejón"),
        ("Marten de Roon", "M. de Roon"),
        ("Raúl Albiol", "Albiol"),
    ],
)
def test_compatible_names_still_match(sb, wy, column):
    matches = _pairs(sb, wy, column)
    assert matches[["player_id_sb", "player_id_wy"]].values.tolist() == [[1, 2]]
