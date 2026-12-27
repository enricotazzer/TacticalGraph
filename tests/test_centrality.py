"""Freeman centralisation on a directed passing network stays inside [0, 1]."""

from __future__ import annotations

import pandas as pd
import pytest

from tacticalgraph.features.centrality import team_metrics
from tacticalgraph.graphs.passing_network import TeamNetwork


def _network(n: int, pairs: list[tuple[int, int]]) -> TeamNetwork:
    nodes = pd.DataFrame(
        {"player_id": range(n), "mean_x": 50.0, "mean_y": 34.0, "touches": 1}
    )
    edges = pd.DataFrame(pairs, columns=["source", "target"]).assign(weight=1.0)
    return TeamNetwork(
        game_id=1, team_id=1, season="s", provider="statsbomb", nodes=nodes, edges=edges
    )


def test_two_way_star_is_fully_centralised():
    pairs = [p for leaf in range(1, 6) for p in ((0, leaf), (leaf, 0))]
    assert team_metrics(_network(6, pairs))["team_centralization"] == pytest.approx(1.0)


def test_one_way_star_is_half():
    pairs = [(0, leaf) for leaf in range(1, 6)]
    assert team_metrics(_network(6, pairs))["team_centralization"] == pytest.approx(0.5)


def test_complete_graph_is_not_centralised():
    pairs = [(a, b) for a in range(5) for b in range(5) if a != b]
    assert team_metrics(_network(5, pairs))["team_centralization"] == 0.0
