"""Module 3 (brief numbering) -- the per-team playbook, and the multiplicity it survives."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import get_bundle, page_header, reports, selected_corpus, sidebar_provenance

st.set_page_config(page_title="M3 · Team Playbook", page_icon="📋", layout="wide")

page_header(
    "📋 Module 3 — Team playbook",
    "Which patterns a team leans on more than the league, under which conditions, and whether "
    "the claim survives a stated correction for the thousands of comparisons a playbook implies.",
)
sidebar_provenance()

report = reports().get("module3_playbook", {})
if not report:
    st.error(
        "No Module 3 playbook report in the bundle. Run `python scripts/build_playbook.py`."
    )
    st.stop()

pool = report["pool"]
family = report["family"]
control = report["negative_control"]
coherence = report["coherence"]


@st.cache_data(show_spinner=False)
def _tables(corpus: str | None) -> dict[str, pd.DataFrame]:
    bundle = get_bundle()
    out = {}
    for name in ("module3_playbook", "module3_top_signatures", "module3_pattern_timestamps"):
        path = bundle.root / f"{name}.parquet"
        out[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return out


data = _tables(selected_corpus())
playbook_table = data["module3_playbook"]
top_signatures = data["module3_top_signatures"]

left, middle, right = st.columns(3)
left.metric("Teams", pool["n_teams"])
middle.metric("Chains", f"{pool['n_chains']:,}")
right.metric("Clusters (k, not re-selected)", pool["k"])

st.caption(
    f"Four complete {pool['season'].replace('-', '/')} leagues, all {pool['provider']} — the "
    "same unconfounded panel Module 0 and Module 2 both use. `serie_a` contributes its "
    "StatsBomb partition only. Clustering is fit at k=8, the value already published for the "
    "primary corpus, and is not re-tuned here — re-selecting it after this module's results "
    "are visible would be a free parameter chosen with the answer in hand."
)

# ---------------------------------------------------------------------------------------
# The multiplicity, and the correction, come first: they govern how everything below may
# be read.
# ---------------------------------------------------------------------------------------
st.subheader("A playbook is thousands of comparisons")

st.warning(
    f"**{family['declared_size']:,} tests are declared before any is scored** — "
    f"{family['block_sizes'].get('signature', 0)} team-signature, "
    f"{family['block_sizes'].get('conditional', 0)} conditional (game state, venue, "
    f"substitution timing), {family['block_sizes'].get('success', 0)} success-rate. "
    f"Uncorrected, roughly {round(0.05 * family['declared_size'])} of these fire by chance "
    "alone at the conventional 5% threshold — a playbook built without a stated correction is "
    "a list of coincidences with a coach's name on it.\n\n"
    f"**Benjamini-Hochberg at q={family['fdr_q']}** controls the false-discovery rate across "
    f"the whole family: **{family['n_surviving']} of {family['declared_size']:,}** tests "
    f"survive ({family['surviving_fraction_of_family']:.1%}), covering "
    f"{playbook_table['team_id'].nunique() if not playbook_table.empty else 0} of "
    f"{pool['n_teams']} teams. Untested cells (fewer than "
    f"{family['min_cell_chains']} chains on either side, {family['n_excluded_for_size']} of "
    f"them here) are reported as `not_tested`, never silently folded into the same table."
)

verdict_ok = control["verdict"].startswith("passed")
(st.success if verdict_ok else st.error)(
    f"**Negative control — {'passed' if verdict_ok else 'FAILED'}.** Team labels are shuffled "
    "at *team-match* granularity (one game's worth of one team's chains moved as a unit, never "
    "across leagues) and the identical family-and-correction pipeline re-run "
    f"{control['n_permutations']} times. Real survival is **{control['real_surviving']}**; "
    f"permuted draws average **{control['mean_surviving_count']}** "
    f"(max **{control['max_surviving_count']}** across all draws). A shuffled corpus has no "
    "team signatures, so this is what tells apart \"the family found real structure\" from "
    "\"the family is measuring the correction procedure.\""
)

BLOCK_NAMES = ("signature", "conditional", "success", "team_specific")
# Bundles exported before the per-block control carry no verdicts; say so rather than guess.
verdicts = control.get("block_verdicts", {})
failed_blocks = {name for name, v in verdicts.items() if not v.get("passed")}
if verdicts:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "block": name,
                    "real survivors": verdicts[name]["real"],
                    "permuted mean": verdicts[name]["permuted_mean"],
                    "permuted max": verdicts[name]["permuted_max"],
                    "control": "passed" if verdicts[name]["passed"] else "not supported",
                }
                for name in BLOCK_NAMES if name in verdicts
            ]
        ),
        width="stretch", hide_index=True,
    )
    if failed_blocks:
        st.error(
            f"**Not supported:** {', '.join(sorted(failed_blocks))}. Shuffled team labels "
            "produce at least as many survivors there, so read those claims as noise."
        )
else:
    st.caption("This bundle predates the per-block control; only the total is checked above.")

if "n_surviving_naive" in family:
    st.caption(
        "p-values are cluster-robust (the unit is one team in one match). Treating every chain "
        f"as independent would have claimed {family['n_surviving_naive']:,} survivors."
    )

with st.expander("The bug this negative control caught while the module was being built"):
    st.markdown(
        """
The first version of the permutation shuffled **whole seasons** — team 24's entire 38-game
identity swapped with team 31's. That is a bijection on labels: it produces the *exact same*
multiset of p-values across the family, just attached to different team_id values, so the
surviving count after correction was identical to the real run on every one of 30 draws. That
is the clearest possible sign a permutation is not permuting the thing being tested.

The fix shuffles at **team-match granularity** instead — one game's worth of one team's chains
— which destroys the within-team, across-games consistency a genuine signature depends on,
while leaving every cell-size guarantee intact. It is why the control above is trustworthy
rather than a rubber stamp.
"""
    )

# ---------------------------------------------------------------------------------------
st.subheader("Do the clusters describe something beyond the coordinates that built them?")

coherence_ok = coherence["p_value"] < 0.05
(st.success if coherence_ok else st.warning)(
    f"**Clustering runs on 14 purely geometric features** (`features.chains.CHAIN_FEATURES`), "
    "so a chain's action-type sequence is genuinely held out. Chains sharing a cluster match "
    f"their own cluster's action-type-bigram profile at cosine **{coherence['matched_cosine']}**, "
    f"against **{coherence['shuffled_cosine']}** for a random other cluster — a lift of "
    f"**{coherence['lift']}** (p={coherence['p_value']:.4f} against a label-permutation null "
    f"over {coherence['n_permutations']} draws). The effect is real but modest in absolute "
    "size: clusters carry detectable action-grammar structure beyond geometry, not a large "
    "amount of it."
)
st.caption(
    "The first token of every chain is dropped before this comparison — "
    "`started_with_set_piece`, one of the fourteen clustering features, is a direct function "
    "of that token's type, and keeping it would let a clustering input leak into a check meant "
    "to be independent of all of them."
)

# ---------------------------------------------------------------------------------------
st.subheader("The playbook")

st.info(
    "**Descriptive only.** This reports which patterns a team over-uses relative to the "
    "80-team population, under which conditions, and which of those carry an elevated shot "
    "rate. It does **not** generate counter-tactics — nothing in this corpus records whether "
    "a counter would have worked, the same discipline Module 2 applied after its own "
    "load-bearing claim failed to survive testing."
)

if playbook_table.empty:
    st.warning("No surviving claims in this bundle.")
else:
    choices = sorted(playbook_table["team_name"].dropna().unique())
    team = st.selectbox("Team", choices)
    team_rows = playbook_table[playbook_table["team_name"] == team]

    columns = ["pattern_name", "block", "condition", "level", "direction", "lift",
               "rate_focal", "rate_rest", "n_focal", "q_value"]
    shown = team_rows.sort_values("q_value").copy()
    if "team_specific" in shown.columns:
        conditional = shown["block"] == "conditional"
        shown["team-specific"] = ""
        shown.loc[conditional, "team-specific"] = [
            "yes" if flag else "no" for flag in shown.loc[conditional, "team_specific"]
        ]
        columns += ["team-specific", "q_team_specific"]
    if failed_blocks:
        shown["control"] = [
            "not supported" if block in failed_blocks else "passed" for block in shown["block"]
        ]
        if "team-specific" in shown.columns and "team_specific" in failed_blocks:
            shown.loc[shown["team-specific"] == "yes", "team-specific"] = "not supported"
        columns.append("control")
    st.dataframe(shown[columns].round(4), width="stretch", hide_index=True)

    st.caption(
        "`signature` — used more/less than the other 79 teams overall. `conditional` — shifts "
        "under one game state / venue / substitution level, compared to the team's own other "
        "levels. `success` — this team's shot rate on this pattern differs from the "
        "population's on the same pattern. `lift` = rate_focal / rate_rest."
    )
    if "team_specific" in playbook_table.columns:
        st.caption(
            "`team-specific` (conditional rows): the team's shift also differs from the shift "
            "of the other teams in its league. `no` may just be what the whole league does when "
            "leading or at home. This second test was added after the first results were known."
        )

    # ------------------------------------------------------------------------------- video
    st.subheader("Where to look in video")
    timestamps = data["module3_pattern_timestamps"]
    mine = (
        timestamps[timestamps["team_id"] == team_rows["team_id"].iloc[0]]
        if not timestamps.empty else timestamps
    )
    if timestamps.empty:
        st.info(
            "The list of single possessions is not in the public repository, because StatsBomb's "
            "data may not be redistributed. Build it locally: `docs/REPRODUCE.md`."
        )
    elif mine.empty:
        st.write("No surviving signature claim for this team, so no chain instances to list.")
    else:
        pattern_names = (
            playbook_table.drop_duplicates("cluster").set_index("cluster")["pattern_name"]
        )
        cluster = st.selectbox(
            "Pattern", sorted(mine["cluster"].unique()),
            format_func=lambda c: f"{pattern_names.get(c, 'pattern')} (cluster {c})",
        )
        if "signature" in failed_blocks:
            st.warning("The signature block failed its control: not supported.")
        instances = mine[mine["cluster"] == cluster].sort_values(
            ["game_id", "period_id", "start_minute"]
        )
        match = "match" if "match" in instances.columns else "game_id"
        listing = instances[[match, "period_id", "start_minute", "end_minute", "ends_in_shot"]]
        listing = listing.rename(columns={"period_id": "period"}).round(2)
        st.dataframe(listing, width="stretch", hide_index=True)
        st.download_button(
            "Download CSV", listing.to_csv(index=False).encode("utf-8"),
            file_name=f"{team}_cluster{cluster}_timestamps.csv", mime="text/csv",
        )

with st.expander("Top over-used signature patterns, by team"):
    if top_signatures.empty:
        st.write("No surviving signature claims.")
    else:
        st.dataframe(
            top_signatures[["team_name", "pattern_name", "n_focal", "rate_focal", "lift", "q_value"]]
            .round(4),
            width="stretch", hide_index=True,
        )

with st.expander("Cluster profiles"):
    profile = pd.DataFrame(report["cluster_profiles"])
    st.dataframe(profile, width="stretch", hide_index=True)

st.caption(
    "Per-pattern chain timestamps (match clock, not video) are built locally for every "
    "surviving signature claim, for a coach's own footage — StatsBomb open data has no video "
    "and no broadcast timecode, so this is not a deep link. Full argument: "
    "`docs/MODULE3_PLAYBOOK.md`."
)
