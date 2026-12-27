"""TacticalGraph demo — landing page.

Run with:  streamlit run app/Home.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import (
    PHASES,
    get_bundle,
    is_multi_provider,
    page_header,
    phase_blurb,
    reports,
    sidebar_provenance,
    table,
)
from tacticalgraph.config import CORPORA
from tacticalgraph.provenance import git_revision

st.set_page_config(page_title="TacticalGraph", page_icon="⚽", layout="wide")

page_header(
    "⚽ TacticalGraph",
    "Football tactical analysis on event data — graph neural networks, sequence models and "
    "reinforcement learning, sized to train inside Kaggle's free tier.",
)
sidebar_provenance()
_manifest = get_bundle().manifest
st.caption(
    f"Demo data built {_manifest.get('generated_at', 'unknown')} from revision "
    f"`{_manifest.get('git_sha') or 'unknown'}` · app code at revision `{git_revision()}`."
)

# Which competition this bundle holds, stated before any number is shown. Two corpora in this
# project share a season key *and* a provider (Serie A 2015/16 and Premier League 2015/16 are
# both statsbomb/2015-2016), so an unlabelled page would be genuinely ambiguous.
_bundle = get_bundle()
_is_premier_league = _bundle.manifest.get("corpus") == "premier_league"
st.info(
    f"**This demo shows the `{_bundle.manifest.get('corpus', 'unknown')}` corpus — "
    f"{_bundle.corpus_label()}.** The project runs Modules 1–4 on two corpora: the "
    f"**Premier League 2015/16** ({CORPORA['premier_league'].n_matches_expected} matches, "
    "one provider, split by matchweek 1-26 / 27-33 / "
    "34-38) is the primary one because it carries no provider confound, and **Serie A 2015/16 + "
    f"2017/18** ({CORPORA['serie_a'].n_matches_expected} matches, two providers) is kept as a "
    "cross-provider generalisation study."
    + (
        "\n\nBecause this bundle has a single provider, the Module 1 harmonisation sections "
        "are hidden rather than shown empty — there is no second annotation convention to "
        "reconcile. Those results, and the cross-season stability tests, are in the README "
        "and reproducible with `--corpus serie_a`."
        if _is_premier_league
        else "\n\nThis bundle has two providers, so the Module 1 harmonisation sections are "
        "populated. Premier League results are in the README and reproducible with "
        "`--corpus premier_league`."
    )
)

# --------------------------------------------------------------------------------- status
st.subheader("What is built")

status = pd.DataFrame(
    [
        {
            "Module": f"M{p.number}",
            "Phase": p.name,
            "Status": "✅ implemented" if p.built else "⬜ not implemented",
            "Notes": phase_blurb(p, reports()),
        }
        for p in PHASES
    ]
)
st.dataframe(status, hide_index=True, width="stretch")

built = sum(p.built for p in PHASES)
st.caption(
    f"{built} of {len(PHASES)} modules implemented. Pages for the rest are **specifications** "
    "— they describe the design and show the real inputs that already exist, and say so in a "
    "banner at the top. Nothing on an unimplemented page is a model output."
)

# --------------------------------------------------------------------------------- corpus
st.divider()
st.subheader("The corpus")

left, right = st.columns([3, 2])

with left:
    games = table("games.parquet")
    nodes = table("full_nodes.parquet")
    edges = table("full_edges.parquet")

    summary = (
        games.groupby(["season", "provider"])
        .agg(matches=("game_id", "nunique"))
        .reset_index()
    )
    network_counts = (
        nodes.groupby("season")
        .agg(networks=("team_id", lambda s: len(s.drop_duplicates())), nodes=("player_id", "size"))
        .reset_index()
    )
    summary = summary.merge(
        nodes.groupby("season").size().rename("network_nodes").reset_index(), on="season"
    ).merge(
        edges.groupby("season").size().rename("network_edges").reset_index(), on="season"
    )
    summary.columns = ["Season", "Provider", "Matches", "Network nodes", "Network edges"]
    st.dataframe(summary, hide_index=True, width="stretch")

with right:
    st.metric("Matches", f"{games['game_id'].nunique():,}")
    st.metric("Team-match networks", f"{len(nodes.groupby(['game_id', 'team_id'])):,}")
    st.metric("Passing edges", f"{len(edges):,}")

# ------------------------------------------------------------------------------- honesty
st.divider()
st.subheader("Read this before the numbers")

if is_multi_provider():
    st.warning(
        "**The two seasons come from different providers, and that is a confound.**\n\n"
        "StatsBomb open data contains only *one* usable Serie A season (2015/16). The second "
        "season (2017/18) comes from the Wyscout public dataset. Training on 2015/16 and testing "
        "on 2017/18 is therefore the strongest available anti-leakage split *and* it changes the "
        "data provider at the same moment it changes the season — so a performance drop cannot be "
        "attributed to football alone.\n\n"
        "This was a deliberate choice. The project's response is to **measure** the confound "
        "rather than hide it: Module 1's page quantifies the provider shift, and every headline "
        "metric is reported next to an unconfounded within-season control."
    )
else:
    st.warning(
        "**One league, one season, one provider.** There is no provider confound here, and "
        "equally no evidence that any result carries over to another league or season."
    )

harmonisation = reports().get("harmonization_report", {})
if harmonisation:
    accuracy = pd.DataFrame(harmonisation.get("recipient_accuracy", []))
    columns = st.columns(3)
    if not accuracy.empty:
        native = accuracy[accuracy["context"] == "statsbomb-native"]
        degraded = accuracy[accuracy["context"] == "statsbomb-degraded"]
        if not native.empty:
            columns[0].metric(
                "Recipient inference (StatsBomb truth)", f"{native['accuracy'].iloc[0]:.2%}"
            )
        if not degraded.empty:
            columns[1].metric(
                "Same rule, Wyscout-like density", f"{degraded['accuracy'].iloc[0]:.2%}",
                help="Best available estimate for the 2017/18 season, which has no ground truth.",
            )
    possession = pd.DataFrame(harmonisation.get("possession", []))
    if not possession.empty:
        columns[2].metric(
            "Possession chains (ARI vs StatsBomb)",
            f"{possession['adjusted_rand_mean'].iloc[0]:.3f}",
        )

st.divider()
st.caption(
    "Navigate with the sidebar. Every module page is computed from the real corpus. Source: "
    "`github.com/enricotazzer/TacticalGraph` — see README.md for full results, "
    "baselines and limitations."
)
