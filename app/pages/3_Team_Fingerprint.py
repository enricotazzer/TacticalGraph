"""Module 2 — the team fingerprint, and the load-bearing claim that did not survive it."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import (
    csv_download,
    get_bundle,
    glossary,
    page_header,
    reports,
    selected_corpus,
    sidebar_provenance,
)
from tacticalgraph.config import CORPORA

st.set_page_config(page_title="M2 · Team Fingerprint", page_icon="🧬", layout="wide")

page_header(
    "🧬 Module 2 — Team tactical fingerprint",
    "How squads distribute their players across a shared role vocabulary, measured against "
    "the population — and the pre-registered test that refused the load-bearing claim.",
)
sidebar_provenance()
glossary("embedding", "cluster", "confidence interval", "base rate")

report = reports().get("module2_team_roles", {})
repairs = reports().get("module2_repairs", {})
if not report:
    st.error(
        "No Module 2 team-role report in the bundle. Run "
        "`python scripts/build_team_roles.py`."
    )
    st.stop()

pool = report["pool"]
vocabulary = report["vocabulary"]
validations = report["validations"]
absence = validations["absence_test"]


@st.cache_data(show_spinner=False)
def _tables(corpus: str | None) -> dict[str, pd.DataFrame]:
    bundle = get_bundle()
    out = {}
    for name in ("module2_team_mix", "module2_role_concentration", "module2_absence_effects",
                 "module2_substitution_effects", "module2_frontier"):
        path = bundle.root / f"{name}.parquet"
        out[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    teams = bundle.root / "teams.parquet"
    out["teams"] = pd.read_parquet(teams) if teams.exists() else pd.DataFrame()
    pooled = bundle.root / "team_names.parquet"
    out["team_names"] = pd.read_parquet(pooled) if pooled.exists() else pd.DataFrame()
    return out


data = _tables(selected_corpus())
profiles = pd.DataFrame(vocabulary["profiles"])
role_names = dict(zip(profiles["role"], profiles["name"]))

left, middle, right = st.columns(3)
left.metric("Teams", pool["n_teams"])
middle.metric("Team-matches", f"{pool['n_team_matches']:,}")
right.metric("Roles (k, chosen on validation)", vocabulary["k_selected"])

st.caption(
    f"Four complete {pool['season'].replace('-', '/')} leagues, all {pool['provider']} — the "
    "only unconfounded panel Module 0 found. `serie_a` contributes its StatsBomb partition "
    f"only. `{'`, `'.join(pool['excluded_pass_types'])}` are excluded from pass edges: they are "
    "the sole reason Module 0's gate flags every pass metric on this axis, at 1.77% of volume."
)

# ---------------------------------------------------------------------------------------
# The negative result comes first, because it governs how everything below may be read.
# ---------------------------------------------------------------------------------------
st.subheader("The load-bearing claim, and its null")

correlations = pd.DataFrame(absence["correlation_block_null"])
confirmation = correlations[correlations["half"] == "confirmation"]
st.error(
    "**Nothing measured here predicts how differently a team plays without a player.** Three "
    f"scores were declared together and all three were reported: the largest confirmation-half "
    f"correlation is **ρ = {confirmation['spearman'].abs().max():.4f}** "
    f"(smallest p = {confirmation['p_value'].min():.2f}) over "
    f"n = {int(confirmation['n'].iloc[0])} team-player pairs. That includes the volume baseline, "
    "so this is not 'the graph score failed and something simpler worked'. At this sample size "
    "it is a well-powered null, not an underpowered shrug."
)
st.dataframe(
    correlations.assign(arm=correlations["arm"]).round(4), width="stretch", hide_index=True
)

with st.expander("The permutation null failed its own check first, and fixing it moved a result"):
    control = pd.DataFrame(absence["negative_control"])
    st.markdown(
        f"""
The pre-registered null drew absent matches at random within venue. Its **negative control** —
players with many absences but a low predicted score, who should sit at zero — came out at
**+0.21 to +0.29 (p = 0.001 to 0.011)**. Something was lifting everybody.

Real absences are spells: mean run length **{absence['mean_absence_run_length']}** matches, and
longer for goalkeepers. A team's style drifts across a season, so any contiguous block sits
further from the season mean than a scattered draw of the same size.

The block-preserving null rotates the real absence pattern around the fixture list, so a
four-match spell is compared against other four-match spells. **This changed a result that would
otherwise have been published**: under the venue null the absence effect ordered cleanly by role
(GK 0.503 > FWD 0.415 > DEF 0.318 > MID 0.225), which reads as an obvious finding. It is an
artefact of goalkeepers having the longest absence spells in the data. Under the corrected null
the ordering is not significant (p = 0.49 and 0.70).

Both nulls stay in the report. The pre-registered one keeps its column rather than being
quietly dropped.
"""
    )
    st.dataframe(control.round(4), width="stretch", hide_index=True)
    st.caption(
        "Negative control under the corrected null: every arm is indistinguishable from zero, "
        "which is what it must be for the headline test to mean anything."
    )

with st.expander("What is not controlled"):
    st.markdown(
        f"""
Absence is not random — injury, suspension and rotation select different fixtures. Venue is
controlled by construction. **Opponent strength is reported, not adjusted for**: the mean gap in
opponent season goal difference between a player's missed and played matches is
**{absence['mean_opponent_strength_gap']}** across all {absence['n_pairs']:,} pairs, so there is
no population-level rotation effect, though individual players vary widely.

The absence effect **bounds** a player's importance. It does not identify it.
"""
    )

# ---------------------------------------------------------------------------------------
st.subheader("The vocabulary, and what it turned out to be")

refinement = validations["position_refinement"]
st.warning(
    f"**The vocabulary is {refinement['coarse_purity']:.0%} the four-class label it was "
    "supervised on**, at every k from 4 to 16 — extra clusters subdivide within GK/DEF/MID/FWD "
    f"rather than escaping it. Its mutual information with the 24-class position "
    f"({refinement['ami_vs_position']:.4f}) does not beat what that four-class label scores by "
    "itself (0.483). Clustering the same features with no supervision anywhere gives 0.54 "
    "purity instead of 0.87, so the cause is the training signal, not the data. This is a valid "
    "and stable description of position-plus-passing-direction; it is not 'roles specific to "
    "that team's system', and it is not labelled as such."
)

st.dataframe(
    profiles[["role", "name", "share", "mean_x", "progression_made", "progression_received"]]
    .round(3),
    width="stretch", hide_index=True,
)

stability = validations["cross_match_stability"]
st.success(
    f"**What does hold: the representation is stable.** A player's embedding in weeks 20–38 "
    f"matches their own from weeks 1–19 at cosine **{stability['matched_cosine']}**, against "
    f"**{stability['shuffled_cosine']}** for a randomly paired player — a lift of "
    f"**{stability['lift']}** over {stability['n_players']:,} players."
)

with st.expander("Choosing k, and the exchange rate it buys"):
    st.dataframe(pd.DataFrame(vocabulary["k_tradeoff"]).round(4), width="stretch", hide_index=True)
    st.markdown(
        f"""
`k` is chosen on the **validation** matchweeks by chance-corrected role agreement —
{vocabulary['selection_rule']} — and the test fold is never consulted. The correction matters:
the uncorrected quantity is exactly 1.0 at k=1 and would pick the smallest grid point while
measuring nothing.

The criterion has real discriminating power. On Gaussian noise, and on this same embedding with
player identity shuffled out, it returns **−0.005 to +0.003** at every k against 0.40–0.80 here.

Reliability falls monotonically with k, so the rule selects **k = {vocabulary['k_selected']}**.
The whole curve is shown because the exchange rate is the useful part: four reproducible roles,
or sixteen unreliable ones.
"""
    )

# ---------------------------------------------------------------------------------------
st.subheader("The fingerprint — how a squad is arranged")

mix = data["module2_team_mix"]
concentration = data["module2_role_concentration"]

if mix.empty:
    st.info("The fingerprint tables are not in this bundle.")
else:
    # `team_names` covers every pooled corpus. Bundles exported before it existed only name
    # their own league, so the other teams are listed by id rather than silently dropped.
    lookup: dict[int, str] = {}
    for names in (data["teams"], data["team_names"]):
        if not names.empty:
            lookup.update(zip(names["team_id"].astype(int), names["team_name"]))

    def _named(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(
            team=[lookup.get(int(t), f"team {int(t)}") for t in frame["team_id"]],
            role_name=frame["role"].map(role_names),
        )

    mix = _named(mix)
    concentration = _named(concentration)

    def _league(slug: str) -> str:
        return CORPORA[slug].label if slug in CORPORA else slug

    st.caption(
        f"Every share carries a 95% interval resampled **by match**. "
        f"{report['fingerprint']['n_above_population']} team-roles sit above the population "
        f"share and {report['fingerprint']['n_below_population']} below by non-overlapping "
        "interval."
    )
    if len(set(mix["team_id"]) - set(lookup)):
        st.caption(
            "This bundle predates the pooled team-name table, so some teams appear by id. "
            "Re-export it to name them."
        )

    league = st.selectbox(
        "League", ["All leagues", *sorted(mix["corpus"].unique(), key=_league)],
        format_func=_league,
    )
    teams_frame = mix[["corpus", "team_id", "team"]].drop_duplicates()
    if league != "All leagues":
        teams_frame = teams_frame[teams_frame["corpus"] == league]
    teams_frame = teams_frame.assign(order=teams_frame["corpus"].map(_league)).sort_values(
        ["order", "team"]
    )
    choices = list(zip(teams_frame["corpus"], teams_frame["team_id"], teams_frame["team"]))
    if choices:
        corpus, team_id, team = st.selectbox(
            f"Team ({len(choices)})", choices,
            format_func=lambda c: f"{c[2]} · {_league(c[0])}",
        )
        shown = mix[(mix["corpus"] == corpus) & (mix["team_id"] == team_id)][
            ["role_name", "share", "ci_low", "ci_high", "population_share",
             "above_population", "below_population"]
        ].round(3)
        st.dataframe(shown, width="stretch", hide_index=True)
        csv_download(shown.assign(team=team), "team_fingerprint.csv", "Download this team (CSV)")
        here = (concentration["team_id"] == team_id)
        if "corpus" in concentration:
            here &= concentration["corpus"] == corpus
        st.dataframe(
            concentration[here][["role_name", "herfindahl", "effective_players"]].round(3),
            width="stretch", hide_index=True,
        )
        csv_download(mix, "team_fingerprints_all.csv", "Download all teams (CSV)")

    st.info(
        "**This describes the squad. It makes no claim about what happens when a player is "
        "missing** — that claim is the test above, and the test returns a null. A concentration "
        "figure is a fact about who played; reading it as fragility would re-assert exactly "
        "what the test refused."
    )

# ---------------------------------------------------------------------------------------
# The four repairs. Placed after both failures, because the frontier only means something
# once you know what was tried against it.
# ---------------------------------------------------------------------------------------
if repairs:
    st.subheader("Four repairs, attempted in a declared order")

    frontier = repairs.get("frontier", {})
    st.markdown(
        f"""
Both failures above were attacked directly, in an order fixed before the first attempt:
the within-match substitution test, a minimum-detectable-effect bound, phase-split networks,
a contrastive encoder — stopping at the first to produce a result. **None did.** The pattern
across all four turned out to be worth more than any of them.

> **{frontier.get('reading', '')}**
"""
    )

    points = pd.DataFrame(frontier.get("points", []))
    if not points.empty:
        st.dataframe(
            points[points["k"] == 4].sort_values("reliability")[
                ["representation", "reliability", "coarse_purity"]
            ].round(3),
            width="stretch", hide_index=True,
        )
        st.caption(
            f"At k = 4 the ordering is monotone across every representation tried. Over all "
            f"{len(points)} (representation, k) points, Spearman(reliability, position-purity) "
            f"= **{frontier.get('spearman_reliability_vs_purity')}** "
            f"(p = {frontier.get('p_value', 0):.2g}). A vocabulary can reproduce across matches, "
            "or be something other than position — not both."
        )

    outcomes = repairs.get("outcomes", {})
    substitution = outcomes.get("substitution_test", {})
    placebo = substitution.get("placebo", {})
    if placebo:
        st.success(
            f"**The one instrument in this module that passes its validity check outright.** "
            f"Real substitutions move the difference-in-differences to "
            f"**{placebo.get('real_mean')}** against a placebo's **{placebo.get('placebo_mean')}** "
            f"(p = {placebo.get('p_value', 0):.2g}, n = {substitution.get('n_events', 0):,}). "
            "When a team makes a substitution the other ten measurably reorganise — style is "
            "measured only over the players on the pitch for both windows, and differenced "
            "against the opponent over the same two windows of the same match, so fatigue and "
            "game state cancel. **Which player left still does not predict how much.**"
        )
    interaction = substitution.get("interaction", [])
    if interaction:
        st.dataframe(pd.DataFrame(interaction).round(4), width="stretch", hide_index=True)
        st.caption(
            "The pre-registered interaction is the one encouraging line in the sequence: the "
            "effect is larger when the replacement occupies a different role, and the sign is "
            "correct in **both** independent halves — but neither is significant. Consistent "
            "direction, underpowered, and reported as exactly that."
        )

    bounds = outcomes.get("minimum_detectable_effect", {}).get("bounds", {})
    if bounds:
        with st.expander("What these nulls actually rule out"):
            st.dataframe(
                pd.DataFrame(bounds).T.reset_index().rename(columns={"index": "test"}),
                width="stretch", hide_index=True,
            )
            st.markdown(
                "\"We found nothing\" and \"we can rule out anything above rho = x\" are "
                "different claims, and only the second is falsifiable. Any relationship between "
                "a graph-derived load score and how a team reorganises without a player explains "
                "at most about the `variance_explained` percentage in the table above — small, "
                "but the bound differs between the absence and substitution tests."
            )

with st.expander("Capacity: what the GPU budget buys here"):
    st.dataframe(
        pd.DataFrame(report["capacity"]["runs"])[
            ["capacity", "parameters", "hidden_channels", "embedding_dim",
             "val_acc", "test_acc", "seconds"]
        ].round(4),
        width="stretch", hide_index=True,
    )
    st.markdown(
        """
**A 123× increase in parameters moves test accuracy by −0.0030.** The spread across all four
rungs is 0.0034 — smaller than this module's published seed spread — so the ordering is noise,
and validation prefers the *smallest* model.

The reason is structural: these graphs have **~12 nodes**. There is no capacity for a larger
model to use. Spending the weekly GPU budget on model size would be spending it on nothing;
on this project's own evidence it should go on seeds and configurations instead, where Module 3
measured a validation-winner/test anti-correlation of ρ = −0.359.
"""
    )

st.caption(
    "Full argument, including the two deliverables this corpus cannot support: "
    "`docs/MODULE2_TEAM_ROLES.md`."
)
