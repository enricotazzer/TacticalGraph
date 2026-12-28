# Lab notebook, version 1

> **Read [RESULTS_V1.md](RESULTS_V1.md) for the current results.** This file is the project README as
> it stood on 2026-09-15, kept because it records how each conclusion was reached and withdrawn. It
> was written before the final review of version 1. Its figures for Modules 3 and 4, the playbook
> and Module 5 are superseded, and nothing below has been edited to hide that.

---

## TacticalGraph

[![CI](https://github.com/enricotazzer/TacticalGraph/actions/workflows/ci.yml/badge.svg)](https://github.com/enricotazzer/TacticalGraph/actions/workflows/ci.yml)

Football tactical analysis on event data, combining graph neural networks, sequence models and
reinforcement learning. Every module is benchmarked against an explicit baseline and validated
quantitatively, and everything is sized to train inside Kaggle's free tier.

**Status: seven modules complete, on 23 audited competition-seasons.** Module 0 is the league-wide
baseline every later module compares a team against — 3,220 matches, each competition-season
audited as complete before use. Module 2 now extends to the **team** level across the four
complete 2015/16 leagues (1,517 matches, 80 teams), where two of its three deliverables did not
survive their own pre-registered tests — see [`docs/MODULE2_TEAM_ROLES.md`](MODULE2_TEAM_ROLES.md).
Module 4 extends to a **per-team playbook** on the same four-league pool, with 290 of 5,760
pre-declared comparisons surviving Benjamini-Hochberg correction against a team-label
permutation control — see [`docs/MODULE3_PLAYBOOK.md`](MODULE3_PLAYBOOK.md).
Then: data ingestion, passing network construction,
the classical centrality baseline, GNN functional-role embeddings, in-match result prediction
(baseline ladder vs GNN+Transformer), recurring tactical pattern discovery, and pass completion
from 360 freeze frames. Module 5 needed a third corpus — the World Cup 2022, the only one here
with 360 — and is reported with that cost stated. Module 6 is the Streamlit app, including a
decision inspector that renders a single pass from the freeze frame that produced it. See
[`docs/ROADMAP.md`](ROADMAP.md).

## The corpora, and why there are so few usable ones

StatsBomb open data publishes **80 competition-seasons**. `scripts/audit_coverage.py` finds that
only **22 are complete** (plus one curtailed): most league releases are non-random slices —
1. Bundesliga 2023/24 is 34 matches of 306, and all fifteen Champions League seasons are a single
final. Module 0 uses the 23 usable ones, **3,220 matches**; the modelling modules use the three
below. Full inventory in [`docs/MODULE0_LEAGUE_BASELINE.md`](MODULE0_LEAGUE_BASELINE.md).

| Corpus | Matches | Provider(s) | Split | Role |
|---|---|---|---|---|
| **`premier_league`** | 380 | StatsBomb | matchweek 1-26 / 27-33 / 34-38 | **Primary.** One complete season, one provider — no confound. |
| `serie_a` | 760 | StatsBomb 2015/16 + Wyscout 2017/18 | cross_season / within_season | Cross-**provider** generalisation study. |
| `world_cup_2022` | 64 | StatsBomb, with 360 freeze frames | tournament_stage / group_stage | **Module 5 only.** The only corpus here with freeze frames; 64 matches is too few for Module 3, whose unit is a match. |
| *+20 more* | 2,396 | StatsBomb | — | **Module 0 only.** Every other complete competition-season: four men's leagues, eight women's leagues, ten tournaments. |

The project began on Serie A because that is what the brief asked for, and hit a hard limit:
StatsBomb open data contains exactly one usable Serie A season, so a second season had to come
from Wyscout. That makes the season change *and* the provider change the same event — a drop on
the test fold cannot be attributed to either. The Premier League 2015/16 season is complete
(380 matches, 38 matchweeks × 10) from a single provider, so the split is by matchweek and a
drop is the model's fault.

Serie A was not discarded. The harmonisation work is a real result, and it now answers the
question it can answer cleanly: does a model trained on one provider transfer to another?

Both corpora coexist: derived data is namespaced under `DATA_ROOT/corpora/<slug>/`, because the
two share a season key (`2015-2016`) *and* a provider (`statsbomb`) and differ only by
competition id. `raw/` is shared, since StatsBomb match ids are globally unique (verified: zero
overlap). Scripts take `--corpus`; `temporal_split` validates the split kind against the corpus,
so asking for `cross_season` on a single-season corpus raises instead of returning empty folds.

**Tracking data is out of scope**, and that is a limitation rather than an oversight — no open
tracking exists at league-season scale, and 360 freeze-frames are anonymous and show a mean of
14.9 of 22 players. What this makes impossible is stated explicitly in
[`docs/DATA_SOURCES.md`](DATA_SOURCES.md), along with the one dataset worth revisiting
(PFF FC's World Cup 2022 release: 64 matches, 30 fps, identified players).

Three of the five headline findings are negative, and they are reported as prominently as the
positive ones:

| Module | Finding |
|---|---|
| 0 | **There is exactly one complete men's league season in the entire open corpus.** Four leagues share 2015/16; every other men's league release is a sample. So the season-over-season trends the brief asked for are not computable for men's football, and the only genuine season panel is the women's game — where the annotation-drift gate then rejects **all 11 metrics**. What survives is a four-league comparison on the three metrics that pass the gate: Serie A took the most shots from furthest out, La Liga fewer from closest. |
| 2 (frontier) | **Four repairs were attempted in a declared order and all four failed — which located the real limit.** Every representation tried sits on one trade-off: `topology+direction` (reliability 0.349 / position-purity 0.518), raw features (0.368 / 0.540), phase-split (0.601 / 0.652), supervised (0.804 / 0.872), contrastive on player identity with **no position label in the loss at all** (0.815 / **0.868**). Across 25 (representation, k) points, **Spearman(reliability, purity) = +0.749, p = 1.7×10⁻⁵**. *In passing-network terms, what is reproducibly true about a player is their position* — a vocabulary can reproduce across matches or be something other than position, not both. The limit is the relation, not the model: a graph whose only edge is "passed to" describes ball circulation, and ball circulation is where people stand. |
| 2 (team) | **Two of three deliverables failed their own tests, and the tests were the point.** The learned role vocabulary is **87% the four-class label it was supervised on** at every k from 4 to 16, and carries no more information about nominal position (AMI 0.469) than that label does by itself (0.483) — clustering the same features unsupervised gives 0.54 purity, so the cause is the supervision. And **nothing predicts how differently a team plays without a player**: three scores declared together, including a mandatory volume baseline, give abs(ρ) ≤ 0.015 (p ≥ 0.69) on a held-out half of 679 team-player pairs. What survives is a stable representation (half-season cosine lift **0.823** over 1,627 players) and a described-not-diagnosed squad fingerprint for 80 teams. |
| 2 | The GNN embedding beats classical centrality **~10×** on role alignment. Passing *volume* adds only **+1.00 pp** (Premier League) to +1.07 pp (Serie A control) over pitch position — but adding pass **direction** takes that to **+2.65 pp / +2.53 pp**, the first non-trivial contribution from graph structure in this project. Volume is a positional proxy; direction is not. |
| 3 | The graph model starts *as* a frozen B1 and learns a correction to it. It is **indistinguishable from B1** on the primary corpus (Δ +0.0076, **0/10 significant** at ten seeds) and on the within-season control, but significantly worse on the confounded split. An earlier claim that it was *the best model outright* is **withdrawn**: it rested on three seeds that understated the seed spread tenfold and came from code that no longer reproduces. Four earlier conclusions have now been withdrawn here — batch size was 1, capacity looked unsupportable because of it, **7 of 10 node features leaked the future**, and the seed count was too small to say what it said. |
| 4 | Clustering finds possession patterns reaching a **57.3% shot rate against a 12.37% base** (4.6× above; 81.3% on the within-season control) — and the interpretable baseline beats the learned encoder at every k. |

---

## Demo

```bash
streamlit run app/Home.py
```

Runs from a **~7.7 MB bundle committed to this repo** (`demo_data/`), so it works on a fresh
clone with no external drive and no re-ingestion. The bundle is small enough because
`engineer_node_features()` derives every model input from the network node/edge tables — the
55 MB action store and 1.4 GB of raw provider JSON are not needed for anything the demo shows.

| Page | Module | What it is |
|---|---|---|
| Data & Harmonisation | M1 | **Live demo.** Harmonisation scorecard; per-match action-rate comparison; pick any match and draw both passing networks; same club side by side across providers. |
| Player Roles | M2 | **Live demo.** Centrality leaderboard; centrality on the pitch by metric; the 3-seed ablation; clustering vs baseline; embedding map; **find players with a similar functional role**. |
| Result Prediction | M3 | **Live demo.** The B0/B1/B2 ladder against the GNN+Transformer, with per-match probability timelines over the 16 checkpoints. |
| Tactical Patterns | M4 | **Live demo.** Chain clusters both ways, shot lift per cluster with bootstrap intervals, and the review sheets awaiting a human. |
| Pass Completion & Choice | M5 | **Live demo.** The 360 ablation with its baselines, the pass-choice policy's two claims, the coordinate check that caught a mirrored pitch, and the coverage measurement that bounds the policy. Runs on the World Cup corpus, stated on the page. |
| Decision Inspector | M6 | **Live demo.** One pass rendered from its freeze frame: every visible player, each candidate sized by the policy's probability, the model's pick ringed, the pass actually played drawn over it. 150 test-fold decisions ship in the bundle. |
| Limitations | — | Every caveat that applies to the numbers above. |

Unimplemented modules open with an explicit banner stating that the page is a specification
and that nothing on it is a model output. The app computes no headline metrics of its own —
they are read from the pipeline's report JSONs, so the demo cannot drift from the results
reported below.

The similar-player search is the most direct evidence the embedding learned something: asked
for players like **Jorginho (2015/16)**, its top neighbours are Badelj, Vecino, Hamšík and
Pjanić — and **Jorginho's own 2017/18 season, ranked second at 0.979 cosine, across a change
of data provider**. Buffon's six nearest neighbours are all goalkeepers.

To rebuild the bundle after changing the pipeline:

```bash
python scripts/export_demo_bundle.py     # writes demo_data/ (~7.7 MB)
pytest tests/test_demo_bundle.py         # manifest integrity + checkpoint round-trip
```

---

## Module numbering — the brief and this repository

The commissioning brief numbers tactical patterns as Module 3 and result prediction as Module 4;
this repository has them the other way round, from before the brief was rewritten. The mapping is
recorded here rather than acted on: renaming ~48 report files, app pages and tests that the
shipped demo bundle keys on would be a large diff with no measurement in it.

| Brief | This repo | Where |
|---|---|---|
| M0 league-wide analysis | Module 0 | [`docs/MODULE0_LEAGUE_BASELINE.md`](MODULE0_LEAGUE_BASELINE.md) |
| M1 data pipeline | Module 1 | Harmonisation section below |
| M2 team tactical roles | Module 2 | [`docs/MODULE2_TEAM_ROLES.md`](MODULE2_TEAM_ROLES.md) |
| M3 tactical pattern mining | **Module 4** | `train_patterns.py`, app page 4 |
| M4 result prediction | **Module 3** | `train_outcome.py`, app page 3 |
| M5 RL / pass choice | Module 5 | `train_pass_policy.py`, app page 5 |
| M6 manager dashboard | Module 6 | `app/`, decision inspector |

---

## Module 2 (team level) — the fingerprint, and the claim that did not survive

Built on the four complete 2015/16 leagues — **1,517 matches, 3,034 team-matches, 80 teams**, one
season and one provider, the only unconfounded panel Module 0 found. Full argument:
[`docs/MODULE2_TEAM_ROLES.md`](MODULE2_TEAM_ROLES.md).

**The load-bearing claim is the one the brief cares most about, and it fails a well-powered
test.** Players miss matches, so "this player is structurally load-bearing" is checkable: 1,372
(team, player) pairs have ≥10 appearances *and* ≥5 absences. Three scores were declared together
before any was scored — because the graph score failed this project's own volume bar on first
measurement, at ρ = **+0.805** against `touches`:

| arm | confirmation-half ρ | p |
|---|---|---|
| `touches` (mandatory volume baseline) | +0.0031 | 0.935 |
| `disruption` (network efficiency lost on node removal) | −0.0022 | 0.953 |
| `disruption_excess` (volume fitted out) | −0.0019 | 0.961 |

**Nothing predicts how differently a team plays without a player**, including the simple
baseline, at n = 679 on a half fixed by `team_id` parity before the answer was visible. Nominal
role does not predict it either (Kruskal-Wallis p = 0.49 and 0.70).

**The instrument failed its own check first, and fixing it withdrew a result.** The
pre-registered permutation null drew absences at random within venue; its negative control —
low-load frequent absentees, who must sit at zero — came out at **+0.21 to +0.29 (p = 0.001 to
0.011)**. Real absences are *spells*: mean run **3.88 matches**, **8.51 for goalkeepers**. Under
that broken null the effect ordered beautifully by role (GK 0.503 > FWD 0.415 > DEF 0.318 > MID
0.225) — an obvious, publishable-looking finding that is entirely an artefact of goalkeepers
having the longest absence spells. A block-preserving null fixes the control (+0.035, p = 0.67)
and the ordering vanishes. Both nulls stay in the report.

**The role vocabulary is the label it was supervised on.** Coarse purity is **0.87 at every k
from 4 to 16** — extra clusters subdivide within GK/DEF/MID/FWD rather than escaping it — and
AMI against the 24-class position (0.469) never beats what the four-class label scores alone
(0.483). Clustering the *same 18 features* with no supervision anywhere gives 0.54 purity, so the
cause is the training signal, not the data. A self-supervised encoder is the named next
experiment.

**What holds:** the representation is stable (half-season matched cosine **0.9077** against
**0.0845** shuffled, lift **0.823**, n = 1,627), and the fingerprint describes 80 squads
comparably — role mix against the population with by-match intervals, and squad concentration.
It is reported as description, not diagnosis: reading a concentration figure as fragility would
re-assert exactly what the test refused.

**Capacity, measured rather than assumed** — the compute constraint asked for this trade-off to
be stated:

| capacity | parameters | val | test |
|---|---|---|---|
| small | 2,292 | **0.8889** | 0.8803 |
| medium | 6,628 | 0.8885 | 0.8801 |
| large | 75,652 | 0.8877 | **0.8807** |
| xlarge | 282,372 | 0.8873 | 0.8773 |

**A 123× parameter increase moves test accuracy by −0.0030**, a spread smaller than this module's
own seed spread, and validation prefers the *smallest* model. These graphs have ~12 nodes; there
is no capacity for a bigger model to use. The GPU budget should go on seeds and configurations
instead, where Module 3 measured a validation-winner/test anti-correlation of ρ = −0.359.

**Not delivered, and stated rather than omitted:** how a player's role changes *across teams*
(within one season nobody transfers; the only route confounds the team change with a provider
change), and "which opponent roles to disrupt" (it needs the load-bearing ranking, which failed).

---

## Module 3 (brief numbering) — the team playbook, and the multiplicity it survives

Built on the same four-league pool as Module 2 — **1,517 matches, 80 teams, 198,441 chains**,
base shot rate 14.5%. Full argument: [`docs/MODULE3_PLAYBOOK.md`](MODULE3_PLAYBOOK.md).

**A playbook is thousands of comparisons, declared as one family before any p-value existed.**
80 teams × 8 clusters (the published k, not re-tuned) × (1 signature + 7 condition levels + 1
success) = **5,760 tests**. Uncorrected, roughly 288 fire by chance alone — a playbook without a
stated correction is a list of coincidences with a coach's name on it. **Benjamini-Hochberg at
q=0.05** controls the false-discovery rate across the whole family: **290 of 5,760 survive**
(5.0%), covering 70 of 80 teams. Untested cells (<30 chains either side, 0 here) are counted in
the family total but excluded from correction, never folded silently into the same table.

**The negative control caught a real bug, and it is the module's transferable lesson.** The
first version of the team-label permutation shuffled *whole seasons* — team 24's entire 38-game
identity swapped with team 31's. That is a bijection on labels: it produces the exact same
multiset of p-values, just attached to different team_id values, so the surviving count after
correction was **identical to the real run on every one of 30 draws**. Season-level relabeling
is a statistical no-op, not a null. The fix shuffles at **team-match granularity** — one game's
worth of one team's chains, moved as a unit, never across leagues — which destroys the
within-team, across-games consistency a genuine signature depends on. Under the corrected
permutation: real survival (290) sits well above the mean of 50 permuted draws (67.5) and above
every single one of them (max 117) — a clean pass.

**Coherence is measured, and it is real but modest.** Clustering runs on 14 purely geometric
features, so a chain's action-type sequence — first token dropped, since
`started_with_set_piece` is a direct function of exactly that token — is genuinely held out.
Chains sharing a cluster match their own cluster's action-grammar bigram profile at cosine
**0.865**, against **0.851** for a random other cluster: a lift of **0.014** (p=0.0066 against a
label-permutation null). The clusters describe something beyond the coordinates that built
them; the effect is real and small.

**Descriptive only.** The playbook reports which patterns a team over-uses and under which
conditions — never a generated counter-tactic. Nothing in this corpus records whether a counter
would have worked, the same discipline Module 2 applied to "which opponent roles to disrupt"
after its own load-bearing claim failed testing.

**Not delivered, stated rather than attempted:** pressing triggers (out-of-possession; already
measured as unbuildable from event data) and an era comparison (one season exists — Module 0's
finding; a four-league comparison is reported on this axis instead).

---

## Module 0 — the league-wide baseline

The population later modules compare a team against, built from **3,220 matches / 6,440
team-matches across 23 competition-seasons**. Full writeup:
[`docs/MODULE0_LEAGUE_BASELINE.md`](MODULE0_LEAGUE_BASELINE.md).

**The corpus audit is the finding.** Of StatsBomb's 80 competition-seasons, 22 are complete, 1 is
curtailed and **57 are samples** — and the samples are not small seasons, they are slices. The
consequence decides the module: **exactly one complete men's league season exists** (2015/16,
shared by four leagues). The brief's trend questions — pressing over time, xG-per-zone evolution,
set-piece contribution over seasons — are **not computable for men's league football**, and
building them from 30-match samples would chart StatsBomb's release schedule under football's name.

**Every comparison passes an annotation-drift gate first.** A per-match action rate that moves
between competitions has two possible causes — football or the annotation — and this repo has been
bitten by the second before (StatsBomb logs 29.6 `bad_touch` per match to Wyscout's 0.1). The gate
reuses the same 1.33 band, runs per axis, and cannot separate the causes; it bounds the claim
instead.

**Cross-league, 2015/16 (1,517 matches).** 5 of 21 action types fail the gate even within one
season and one provider — `interception` worst at **1.79×**. **3 of 11 metrics survive**, all built
on `shot`, the most stably annotated type in the corpus:

| Metric | Ligue 1 | La Liga | Premier League | Serie A |
|---|---|---|---|---|
| shots per team-match | **11.69** | 12.06 | 13.04 | **13.16** |
| mean shot distance (m) | 17.35 | **16.74** | **16.66** | 17.81 |
| share from inside the box | 0.608 | **0.634** | 0.618 | **0.567** |

> Serie A took the **most** shots and took them from **furthest out** and **least often from inside
> the box**. La Liga took **fewer** but from **closest** and **most often inside the box**.

Separable on all three, by 95% intervals resampled **by match**. The Premier League and Serie A are
indistinguishable on shot volume, so this is two tiers rather than a ranking of four. **PPDA is not
reported as a league comparison**: `interception` is a third of its denominator and the worst
drifter on this axis.

**The women's panel fails its gate completely.** The FA WSL's four seasons are the only genuine
season panel in public football event data — and **0 of 11 metrics are comparable** across them.
Seven action types drift, `interception` stepping **1.54× between adjacent seasons** (22.0 → 34.0).
Materiality shows the damage is uneven — `set_piece_shot_share` is 69.9% compromised, `ppda` 30.9%,
the shot and pass metrics only 1–4% — and a materiality threshold would rescue the latter. That
rule is **not** adopted now, having seen which metrics it would save; it is recorded as a candidate
to pre-register before a future run.

> The only longitudinal league dataset in public football event data cannot support a single trend
> claim under this project's own comparability standard.

**Comparisons the corpus cannot support**, stated because each would produce a plausible number:
men versus women (the men's corpora are all 2015/16, the women's 2018–2024, so gender is confounded
with era — and the WSL's own box-share moves 0.606 → 0.734 across its four seasons, a larger gap
than the gender one); league versus tournament, for the same reason; and anything over time in
men's league football.

---

## The dataset problem, and what was actually done about it

The goal was multi-season Serie A. **StatsBomb open data does not contain it**: Serie A
appears exactly twice, as 2015/16 (380 matches) and 1986/87 (a single match). Multi-season
Serie A event data is a paid licence.

The only open route to a second season is the **Wyscout public dataset**
(Pappalardo et al. 2019, figshare collection `4415000`), which includes *Italian first
division 2017/18*, 380 matches. So the corpus is deliberately two-provider:

| Corpus | Season | Provider | Matches | Actions | Actions/match |
|---|---|---|---|---|---|
| `serie_a` | Serie A 2015/16 | StatsBomb | 380 | 761,745 | 2,004.6 |
| `serie_a` | Serie A 2017/18 | Wyscout | 380 | 495,873 | 1,304.9 |
| `premier_league` | Premier League 2015/16 | StatsBomb | 380 | 758,434 | 1,995.9 |
| **Total** | | | **1,140** | **2,016,052** | |

The Serie A pair buys a cross-*season* split — train on one season, test on a *later* one — at
the cost of confounding the season change with a provider change. That trade-off was accepted
deliberately, so the project's job is to **measure the confound rather than hide it**. That is
what `scripts/validate_harmonization.py` exists for, and its output is reproduced below.

The Premier League corpus was added later, once it became clear the confound was limiting every
downstream conclusion. It is a **complete 380-match single-provider season** (38 matchweeks × 10,
`match_week` present on all 380, 0 conversion failures), split by matchweek, so it carries no
provider effect at all. It has **no 360 data on any of its 380 matches**, which is why it cannot
host the phase/formation work. Serie A stays as the cross-provider study.

### Why SPADL rather than a bespoke schema

`socceraction` ships official converters from both StatsBomb and Wyscout into **SPADL**, a
provider-agnostic action representation, plus xThreat/VAEP implementations. Adopting it
removes the largest source of risk in a two-provider project — that a hand-written adapter
quietly treats the two sources differently — and keeps results comparable with published
research. The adapter layer in `src/tacticalgraph/data/adapters.py` is a single code path
parameterised by provider, not two parallel implementations.

**Design rule — intersection, not union.** Model inputs are restricted to what *both*
providers express. StatsBomb-only richness (carries, pressures, true pass recipients,
fine-grained positions, `statsbomb_xg`, 360 freeze-frames) is written to a separate
`enrichment/` table used **only for validation**, and
`schema.assert_no_enrichment_leakage()` enforces this mechanically at every feature-matrix
boundary.

---

## Harmonisation results

Both providers are missing things the project needs, so those are **reconstructed
identically for both** — never "real value where available, estimate elsewhere", which would
make 2015/16 systematically better than 2017/18 and corrupt the cross-season test.

### Pass recipient (neither provider survives SPADL with one)

Rule: *recipient = the player of the next action within the following 3 actions, same team,
different player; never across a period boundary.*

| Measurement | n | Correct | Wrong | Unresolved | Actions/match |
|---|---|---|---|---|---|
| StatsBomb, native density | 289,296 | **99.59%** | 0.23% | 0.18% | 2,004.6 |
| StatsBomb, degraded to Wyscout-like density | 289,296 | **96.12%** | 2.59% | 1.30% | 1,214.6 |

The second row is the important one. Wyscout has no ground truth, so accuracy there cannot
be measured directly. Degrading the StatsBomb stream (dropping carry-derived `dribble`
actions) to comparable density and re-running the inference gives the best available
estimate of Wyscout-side accuracy: **≈96%**. That is corroborated by the observed
*coverage* on the real Wyscout season, 96.13% of completed passes resolved, versus 99.82%
on StatsBomb.

### Possession chains (StatsBomb has them, Wyscout does not)

Scored against StatsBomb's native possession counter over 60 matches:

| Metric | Before | Now |
|---|---|---|
| Adjusted Rand index | 0.832 | **0.907** |
| Boundary Jaccard | 0.616 | **0.696** |
| Chains per match (ours vs StatsBomb) | 246.2 vs 195.8 | 165.5 vs 194.7 |

**The rule over-segmented by ~25%, and the cause documented here was wrong.** This section used
to say chains over-segmented "because it treats every set-piece as a hard restart". The defect was
real; that explanation was not. Measured on 40 Premier League matches, **StatsBomb starts a new
possession at 100.0% of set-piece restarts too** — every type, and whether or not the team already
had the ball. Corners are 97% same-team restarts and StatsBomb splits all of them.

All 3,613 excess chain starts came from the **team-change rule**: 1,786 on
`tackle`/`clearance`/`interception`, where the flicker guard only ever looked one action wide, and
1,827 on `dribble`/`pass`, where the opponent genuinely touched the ball and StatsBomb still
counted one possession.

Fixed by search rather than argument — [`scripts/tune_possession.py`](scripts/tune_possession.py)
grids `min_hold` and `max_contest_run` on Premier League matchweeks 1–19 and reports once on
20–38. Held-out adjusted Rand **0.8054 → 0.9006**. Serie A's grid then chose the same
`(min_hold=5, max_contest_run=3)` independently and scored **0.9079**, so this is a property of
football rather than of one competition.

Two things worth stating plainly. The count now sits *below* StatsBomb's (0.85× rather than
1.26×): adjusted Rand was pre-registered as the objective precisely so the chain count could not
be optimised in its place, and it is the metric that penalises over- and under-segmentation
together. And `min_hold` does essentially all the work — widening contest absorption, which the
diagnosis pointed at, is worth **+0.0012**. The diagnosis found the right rule and the wrong lever.

### How far apart are the two seasons?

Two-sample KS statistic on the features models actually consume:

| Feature | KS | mean 2015/16 | mean 2017/18 |
|---|---|---|---|
| pass length (m) | 0.102 | 18.33 | 20.86 |
| start_x | 0.070 | 50.97 | 49.74 |
| pass Δx | 0.053 | 6.62 | 6.47 |
| start_y | 0.022 | 34.23 | 34.16 |

Spatial features are close. **Action-type counts are not**, and this was the single most
consequential finding of Phase 1 — per-match rates:

| Action type | 2015/16 | 2017/18 | ratio |
|---|---|---|---|
| `bad_touch` | 29.6 | 0.1 | **296×** |
| `dribble` | 790.0 | 90.4 | **8.7×** |
| `tackle` | 36.7 | 8.7 | 4.2× |
| `interception` | 26.3 | 86.0 | 0.31× |
| `pass` | 847.7 | 874.0 | **0.97** |
| `shot` | 24.7 | 23.2 | 1.07 |

These gaps are annotation convention, not football. A feature that counts actions naively
would encode *which provider this is* and collapse at test time. Hence
`schema.PROVIDER_COMPARABLE_TYPES`, and hence node `touches` counts only comparable types.

**Passing networks survive precisely because passes do not have this problem:** all
pass-like types together run 974.1 vs 1,005.9 per match, a ratio of **0.968**. That is the
quantitative licence for the whole project.

> Note on methodology: an earlier version of this report compared action-type *shares*,
> which was misleading — StatsBomb's dribble inflation mechanically deflates every other
> type's share, making comparable types look divergent. Per-match rates isolate each type
> and are what the report now uses.

### Identity resolution

Team ids are provider-private, so clubs are bridged with a hand-checked table (20 per
season; **16 appear in both**, 4 relegated after 2015/16 and 4 promoted for 2017/18).
Players are matched on normalised names (accent-folded, punctuation-stripped), full name
first then unique-surname fallback, with surname collisions dropped rather than guessed:
**199 players** matched across the two seasons.

### Visual verification

`scripts/visual_qa.py` writes `figures/provider_comparison.png` — the same club's season
network from each provider, side by side. This is the check that catches a mirrored
coordinate flip, which no summary statistic would reveal. Both providers produce the same
structure: goalkeeper isolated at the back, defensive line, midfield band, forwards ahead,
all attacking left-to-right.

Node positions are also correct in absolute terms, which is worth stating because the plots
*look* compressed (no player's *mean* position is in the attacking third — as it should be):

| | GK | Centre back | DEF | MID | FWD | Centre forward |
|---|---|---|---|---|---|---|
| mean_x (105 m pitch) | 8.8 | 33.2 | 43.9 | 56.4 | 68.1 | 68.6 |

`mean_y ≈ 34` on a 68 m pitch for every role, i.e. dead centre.

---

## Module 2 — functional role: GNN embedding vs classical centrality

### Phase 2 baseline: classical centrality

Degree, strength, betweenness, closeness, eigenvector, PageRank and clustering coefficient
per player-match over 1,520 team-match networks. Betweenness and closeness run on
**inverted** edge weights, since a passing network's weight is volume (a short hop), not
cost — getting this backwards silently inverts the interpretation.

The football sanity check passes convincingly. Top of Serie A by PageRank:

| 2015/16 | 2017/18 |
|---|---|
| Jorginho (MID) | F. Viviani (MID) |
| Federico Viviani (MID) | L. Cigarini (MID) |
| Maximiliano Moralez (FWD) | **Jorginho** (MID) |
| Francesco Magnanelli (MID) | F. Magnanelli (MID) |
| Miralem Pjanić (MID) | E. Pulgar (MID) |

Deep-lying playmakers dominate, as they should, and five players recur across both seasons
and both providers. Napoli tops team pass volume in both seasons (612 and 572 per match) —
Sarri's side, exactly as expected.

### Phase 3: GraphSAGE, and the leakage trap

Node classification of the **4-class coarse role** (GK/DEF/MID/FWD) — the only vocabulary
both providers express. Wyscout has 4 static roles; StatsBomb has a 25-position vocabulary
(24 occur in Serie A 2015/16) with per-match spells. The fine-grained positions are held
back as a **validation signal the model never sees**.

A player's mean pitch position nearly determines their coarse role (see the table above), so
a model handed `(x, y)` can score well while learning nothing about passing structure. The
feature set is therefore split into three variants, and **all three are always reported**:

- `position` — mean/spread of pitch location (4 features)
- `topology` — connectivity and volume shares only, no coordinates (10 features)
- `both` — the union (14 features)

Test accuracy, 3 seeds, mean ± std:

| Corpus / split | `position` | `topology` | `both` | `both − position` |
|---|---|---|---|---|
| **Premier League, matchweek (primary)** | 0.8498 ± 0.0017 | 0.7538 ± 0.0086 | **0.8598 ± 0.0054** | **+1.00 pp** |
| Serie A, within-season (control) | 0.8915 ± 0.0062 | 0.7659 ± 0.0045 | **0.9022 ± 0.0007** | **+1.07 pp** |
| Serie A, cross-season (confounded) | 0.7769 ± 0.0102 | 0.6777 ± 0.0095 | **0.7916 ± 0.0026** | **+1.47 pp** |

The headline +1.47 pp is the *confounded* split. Compare the two unconfounded rows instead:
**+1.00 pp** (Premier League) and **+1.07 pp** (Serie A within-season). Part of the apparent
cross-season contribution was the provider change, not passing structure.

### Pass direction more than doubles the graph's contribution

Every one of those ten `topology` features is a **volume** measure — touches, passes, degree,
strength, edge share. That is why the graph adds so little over pitch position, and why centrality
built on them is a positional proxy (midfielders are 31% of Premier League players with ≥10
matches and **84% of the top 50 by degree**; goalkeepers take 0% on all ten metrics).

Four features computed from `mean_dx` and `mean_length` — which had been sitting unused on the
edge table since Module 1 — measure *what kind* of pass instead: progression made, progression
received, mean length, and share of progressive passes. Adding them:

| Corpus / split | `position` | `both` | `all` (+ direction) | `all − position` |
|---|---|---|---|---|
| **Premier League, matchweek (primary)** | 0.8498 | 0.8598 | **0.8763 ± 0.0026** | **+2.65 pp** |
| Serie A, within-season (control) | 0.8915 | 0.9022 | **0.9169 ± 0.0055** | **+2.53 pp** |
| Serie A, cross-season (confounded) | 0.7769 | 0.7916 | **0.8343 ± 0.0034** | **+5.74 pp** |

**This is the first time in the project that graph structure adds a non-trivial amount over
position**, and unlike the ~1 pp `both − position` gap — which sits inside its own seed spread —
these gaps are five to ten times the seed standard deviation. Direction contributes more on its own
(+1.65 pp on the Premier League, on top of `both`) than the entire volume-based feature set does.

Why it works is visible in the raw means, and it is ordinary football:

| role | progression *made* | progression *received* | length made |
|---|---|---|---|
| GK | **+30.3 m** | −19.5 m | 36.4 m |
| DEF | +3.8 m | −1.1 m | 17.1 m |
| MID | +1.7 m | +3.6 m | 15.7 m |
| FWD | −1.2 m | **+13.7 m** | 13.3 m |

Forwards are the *receivers* of vertical passes and keepers the senders. A target man and a deep
recycler can have identical degree, and volume features cannot tell them apart at all.

Three caveats kept deliberately in view. The **largest gain is on the confounded split** (+5.74 pp),
so it earns the same suspicion every cross-season number here does — though the two unconfounded
splits agree at +2.65 and +2.53 pp, so the finding does not rest on it. **`topology+direction`
without position is worse than position alone** on every split, so direction complements pitch
location rather than replacing it. And three of the four features are in **metres**, not shares, so
unlike the rest of the feature table they carry any provider difference in how pass end points are
annotated; `progressive_share` is the provider-robust member of the group.

### Threat features: a null, and a clean one

The natural next step was to add what the passing graph still could not see — how much a player's
passes were *worth*. Four more features: `xt_generated` (share of the team's xThreat created),
`shot_involvement` (share of the team's shot-ending possessions the player appears in), and the
in/out strength of edges reweighted by xT instead of pass count. All four are fitted or computed
**after** the split; the xThreat surface is fitted on the training fold only.

| Corpus / split | `all` − `position` | `all+threat` − `position` | seed σ |
|---|---|---|---|
| **Premier League, matchweek (primary)** | +2.65 pp | +2.22 pp | ±0.26–0.38 |
| Serie A, within-season (control) | +2.53 pp | +2.17 pp | ±0.20–0.55 |
| Serie A, cross-season (confounded) | +5.74 pp | +5.21 pp | ±0.34–1.76 |

**They add nothing, and the retuned possession rule made that clearer rather than murkier.** The
pre-registered bars were "beat +2.65 pp and +2.53 pp"; they are **missed** by 0.43 pp and 0.36 pp,
and the confounded split misses by 0.53 pp. Each gap sits inside the seed spread, so the honest
reading is still a null rather than active harm — but it is now a null pointing the *same way on
all three splits*, where the earlier figures (+0.08 and +0.03, with the confounded split
disagreeing) were a wash. `threat` on its own remains the **weakest feature set in the project** at
0.6320, below both `topology` (0.7538) and `direction` (0.7422).

These numbers moved because `shot_involvement` is computed over possessions and the segmentation
rule was retuned (chains per match 249 → 165). The conclusion did not move, which is the useful
part: a finding that survives a 34% change in its own input is not an artefact of how chains were
cut.

In hindsight this is the result to expect, and it sharpens what Module 2 is actually measuring:
threat answers *how valuable were this player's actions*, while the 4-class target asks *where do
they play*. Those turn out to be close to orthogonal. Pass **direction** helped precisely because
it is geometric — a keeper's +30.3 m and a forward's +13.7 m received are facts about pitch
location — and pass **value** is not.

A fifth feature, `shot_conversion`, was added afterwards to test that reading. It removes the
volume component of `shot_involvement` (ρ vs `degree_total` falls from +0.72 to −0.09) at the cost
of a much higher positional R² (0.056 → 0.473). If the explanation above is right it should
*hurt*, because the model already receives pitch position directly — and it does:
`all+threat+conv` scores **+2.41 pp** and **+2.11 pp** on the two unconfounded splits against
`all`'s +2.65 and +2.53, and **+4.09 pp** against +5.74 on the confounded one — worse on all three.
A prediction made from the diagnosis and then checked, rather than a result explained after the
fact.

The features are kept, because they are what the leaderboard needs even though the classifier does
not: see [Limitations](#limitations) for what they did to the volume-proxy problem, which is
the question they were actually built for.

### Clustering: the actual comparison against the baseline

K-means over each representation, scored against the coarse role and against the
fine-grained position **that nothing was trained on**:

All figures are **mean ± std over 3 seeds**. k-means on a learned embedding is seed-sensitive,
and an earlier version of this table quoted seed 0 alone — which flattered the Premier League
embedding by ~35% (0.631 for a 0.463 mean). The spread is part of the result.

Serie A, cross-season split:

| Representation | k | ARI (4-class) | NMI (4-class) | Silhouette | ARI (fine) | NMI (fine) |
|---|---|---|---|---|---|---|
| centrality (baseline) | 4 | 0.051 ± 0.000 | 0.096 | 0.196 | 0.030 | 0.076 |
| gnn-topology | 4 | 0.282 ± 0.040 | 0.328 | 0.281 | 0.106 | 0.266 |
| gnn-position | 4 | 0.347 ± 0.081 | 0.419 | 0.276 | 0.151 | 0.390 |
| **gnn-both** | 4 | **0.537 ± 0.019** | **0.544** | **0.311** | **0.184** | **0.426** |
| centrality (baseline) | 12 | 0.042 ± 0.000 | 0.111 | 0.153 | 0.055 | 0.104 |
| gnn-position | 12 | 0.263 ± 0.022 | 0.418 | 0.246 | **0.348** | **0.513** |
| gnn-both | 12 | 0.271 ± 0.008 | 0.444 | 0.245 | 0.307 | 0.466 |

Premier League, matchweek split, k=4:

| Representation | ARI (4-class) | NMI (4-class) | ARI (fine) | NMI (fine) |
|---|---|---|---|---|
| centrality (baseline) | 0.052 ± 0.000 | 0.100 | 0.037 | 0.082 |
| gnn-topology | 0.295 ± 0.008 | 0.354 | 0.094 | 0.255 |
| gnn-position | 0.495 ± 0.184 | 0.555 | 0.179 | 0.416 |
| gnn-both | 0.463 ± 0.145 | 0.543 | 0.155 | 0.389 |

**On Serie A adding topology clearly helps clustering** (0.537 ± 0.019 vs 0.347 ± 0.081 for
position alone) — the one place in this project where topology earns its keep by a margin
larger than its noise. **On the Premier League corpus the two are indistinguishable**: 0.463
against 0.495 with seed standard deviations of 0.145 and 0.184, so the gap is a fraction of the
spread. An earlier draft called this "topology *hurts* clustering"; three seeds cannot support a
directional claim about a 0.03 difference, and that wording has been withdrawn. What survives is
weaker and corpus-dependent: topology's contribution to unsupervised structure is clear on Serie
A, unmeasurable on the Premier League, and worth under +0.73 pp of supervised accuracy on either.

Stability diagnostics (cosine lift = same-player minus different-player similarity):

| Representation | within-player lift (Serie A) | cross-season lift (Serie A, n=199) | half-season lift (PL, n=383) |
|---|---|---|---|
| centrality (baseline) | 0.295 | 0.651 | 0.692 |
| gnn-topology | 0.419 | 0.728 | 0.740 |
| gnn-position | 0.581 | 0.762 | 0.810 |
| **gnn-both** | **0.609** | **0.814** | **0.835** |

The Premier League column uses `half_season_stability` (weeks 1-19 vs 20-38), the
single-season replacement for cross-season stability. It is the cleaner measure: one provider
and one competition, so a low score is the representation's fault with no provider change to
blame. Players appearing in only one half are excluded — that is a transfer window, not
instability.

### What this actually shows — and what it does not

**The GNN embedding decisively beats classical centrality.** On every measure, by a wide
margin: 10× the ARI against coarse role at k=4 (0.537 vs 0.051), 5–6× the NMI against
fine-grained position (0.426 vs 0.076), and roughly double the within-player consistency
lift. This is not a close call, and it is not an artefact of a broken baseline — the
centrality matrix has 100% join coverage, no duplicate keys, and sensible spread on all ten
metrics. Classical centrality genuinely does not encode role: it measures *how much* a
player is involved, not *in what capacity*. A centre-back and a centre-forward can both
have degree 8.

**The embedding recovers structure nobody supervised.** Trained on 4 coarse classes, it
separates Right Back from Left Back, and Centre Defensive Midfield from Centre Midfield —
visible in `figures/role_embedding_cross_season.png` and quantified as NMI 0.42–0.50 against
the fine-grained positions.

**But passing topology is the minor contributor, and that is the honest headline.** Three
findings point the same way:

1. `topology` alone is the *weakest* variant everywhere (0.766 / 0.678 accuracy).
2. Adding topology to position buys only **+1.1 to +1.5 pp**. The direction is reliable
   (positive in 6/6 runs) but the magnitude is small and its spread is comparable to the
   effect itself.
3. At k ≥ 6, `position` alone **matches or beats** `both` at recovering fine-grained
   positions (k=12: 0.340 vs 0.321 ARI). Much of the fine structure the embedding recovers
   — left versus right — is available directly from `mean_y`.

So the defensible claim is: *a learned representation of a player's passing network is a far
better description of role than classical centrality metrics, but most of the recoverable
signal at this granularity is spatial rather than structural.* The stronger version of the
thesis — that who you pass to reveals a functional role that position cannot — is only
weakly supported by this evidence.

**One suggestive result in topology's favour:** it degrades least across the
provider boundary (−8.8 pp, versus −11.5 pp for position and −11.1 pp for both), consistent
with within-network normalised shares being more provider-robust than raw coordinates. With
a single provider pair this is indicative, not established.

**The cross-season cost is ~11 pp** (0.902 → 0.792 for `both`). Because season and provider
change together, that figure is an upper bound on the true seasonal effect and cannot be
decomposed with this corpus.

---

## Module 3 — in-match result prediction

Predicts win/draw/loss at each of **16 checkpoints** (the closing minute of each 15-minute
window, so the tabular ladder and the graph model are scored on identical support).

### The rule that governs this module

> Every feature at checkpoint *t* must be computable from actions with `minute <= t`, and
> nothing else.

That rules out full-match aggregates *and* full-match network metrics — B2's structural
features come from the window that has just closed, not from `centrality_teams.parquet`.
A leak here would not raise an error; it would make every number below look excellent and mean
nothing. `tests/test_match_state.py` enforces it by rebuilding each feature row from a
truncated action stream and asserting it is unchanged, at five different checkpoints.

Transformer causality is enforced by an additive `-inf` mask and **verified empirically**:
perturbing windows 12–15 leaves predictions 0–11 bit-identical.

### Results (test fold)

The graph model runs as a **residual on a fitted, frozen B1** (see below), so B1 — not B0 — is
the reference that tests whether the graph contributes anything. The tabular rungs are
deterministic, so only the graph model varies between seeds.

**The Premier League column is 10 seeds; the Serie A columns are still 3.** They are not equally
trustworthy and should not be read as if they were — see the withdrawal note below.

| Model | Features | **PL matchweek** (10 seeds) | Serie A cross-season (3) | Serie A within-season (3) |
|---|---|---|---|---|
| prior | class frequencies | 1.0913 | 1.0758 | 1.0268 |
| B0 | scoreline + minutes left | 0.7969 | 0.7504 | **0.7125** |
| B1 | + shots, passes, xThreat | 0.7913 | **0.7075** | 0.7305 |
| **B2** | + rolling form, network (GBM) | **0.7852** | 0.7660 | 0.7181 |
| GNN + Transformer | B1 + windowed graph sequences | 0.7989 ± 0.0236 | 0.7339 ± 0.0167 | 0.7262 ± 0.0033 |

Paired bootstrap **resampled by match** (16 correlated rows per match; resampling rows would
shrink every interval ~4× and manufacture significance):

| Comparison | PL Δ | sig. | Serie A cross Δ | sig. | Serie A within Δ | sig. |
|---|---|---|---|---|---|---|
| **GNN vs B1** | **+0.0076** | 0/10 | +0.0264 | **2/3** | **−0.0042** | 0/3 |
| GNN vs B0 | +0.0020 | 0/10 | −0.0164 | 0/3 | +0.0137 | 0/3 |
| B1 vs B0 | −0.0056 | 0/10 | **−0.0429** | 3/3 | +0.0180 | 0/3 |
| B2 vs B0 | −0.0116 | 0/10 | +0.0156 | 0/3 | +0.0056 | 0/3 |

- **Withdrawn: "the graph model is the best model outright on the primary corpus."** That claim
  was made at three seeds, on 0.7795 against B1's 0.7913. At **ten** seeds it is 0.7989 and the
  graph model is *last of the four rungs*. Δ vs B1 moves from −0.0119 to **+0.0076** — the point
  estimate flips against it. The companion claim that it has the lowest calibration error goes
  too: B1's ECE is 0.0442 against the graph model's 0.0607.
- **What survives is the sentence that was already the careful one.** Δ vs B1 is **0/10
  significant**, so *indistinguishable from B1* was true at three seeds and is still true at ten.
  Only the direction of the point estimate was an artefact. The habit of reporting significance
  rather than rank is what kept the headline from being wrong twice over.
- **Two independent causes, both measured rather than inferred.** (1) Three seeds understated the
  spread roughly tenfold: ±0.0022 published against **±0.0236** over ten. (2) The published runs
  came from code that no longer exists — none of the six seed 0–2 runs reproduce at HEAD. That is
  not nondeterminism: re-running a seed at a fixed commit is **bit-identical**, selected config
  included. `scripts/compare_node_features.py` regenerates the whole comparison.
- **B2 is now the best rung on this corpus** (0.7852, from 0.8014). Its code has not changed since
  before the published run; its *inputs* were regenerated when the possession fix re-ran the
  pipeline, and B2 reads the games table for rolling form. A deterministic baseline that moves is
  a reminder that "deterministic" is a property of code plus data, not code alone.
- **The Serie A columns were not re-run** and are still three seeds of the older code. Given what
  ten seeds did to the Premier League column, the honest reading is that their point estimates
  carry the same risk and their significance counts are the part to trust.
- **An earlier withdrawal, kept for the record**: before the leak fix this table read
  0.8191 / 0.7131 / 0.9100 and concluded the graph model "cannot improve on B1 on any split".
  That was a bug, not data. This is the second time a Module 3 headline has been withdrawn; both
  times the significance test was the thing that did not need revising.
- **B1 is still the best model on Serie A cross-season** and the only rung whose advantage over B0
  is ever significant. On the within-season control B0 still wins outright (0.7125).
- B2 is indistinguishable from B0 everywhere.

### The node features leaked the future, and fixing it changed the result

**Seven of the ten node features handed to the graph model were full-match values.**
`engineer_node_features` aggregated the edge table on `(game_id, team_id, season, provider)` —
without `window_index` — while Module 3 called it on the *windowed* tables. Every edge-derived
feature was therefore the player's whole-match value repeated across all 16 windows: the token for
minute 15 already carried passing structure from minute 90.

| feature | before the fix |
|---|---|
| `degree_in_norm`, `degree_out_norm`, `strength_in_norm`, `strength_out_norm`, `edge_share_in`, `edge_share_out` | full-match, identical in all 16 windows |
| `touches` | windowed numerator over a full-match denominator |
| `passes_attempted`, `passes_completed`, `pass_completion_rate` | correctly windowed |

Module 2 was unaffected — it uses the full-match networks, where match-level aggregation is
correct — and so was B2, whose network features already filter to the closing window. The fix is a
`group_keys` argument that `build_window_features` passes explicitly. It is explicit rather than
inferred because the full-match tables *do* carry a `window_index` column that is entirely null,
so any auto-detection would fail silently in one direction or the other.

**The effect was the opposite of what I predicted.** Leakage is supposed to flatter a model, so
removing it should have hurt:

| | before (leaking) | after (windowed), 3 seeds | PL re-measured, 10 seeds |
|---|---|---|---|
| PL matchweek | 0.8191 ± 0.0680 | 0.7795 ± 0.0022 | **0.7989 ± 0.0236** |
| Serie A cross-season | 0.7131 ± 0.0050 | 0.7339 ± 0.0167 | not re-run |
| Serie A within-season | 0.9100 ± 0.1471 | **0.7262 ± 0.0033** | not re-run |
| Δ vs B1, unconfounded splits | +0.028, +0.180 | −0.012, −0.004 | **+0.008**, not re-run |

The middle column is what was measured at the time and is kept so the leak fix stays auditable.
The right-hand column is the same configuration at ten seeds, and it revises the size of the win
without changing its direction: removing the leak still improved the Premier League fold
(0.8191 → 0.7989), but by 0.020 rather than 0.040.

**The variance claim needed the most revision.** This section used to say seed variance fell "by a
factor of 31 to 45". On the Premier League the real factor is **2.9×** (±0.0680 → ±0.0236); the
31× came from comparing a 3-seed spread against a 3-seed spread, and three seeds estimate a
standard deviation badly. Two of three splits still improved and the within-season control still
improved by 0.18. The mechanism is that those six features were
*constant along the sequence*: a Transformer given inputs that never vary with time gets no signal
from them, only capacity spent and a fold-specific offset that did not transfer. They were not
usable future information — they were noise with a leak's provenance.

**Why it survived so long:** the existing causality test perturbs windows 12–15 of graphs *already
handed to the model* and checks predictions 0–11 are unchanged. It passes either way, because the
leak was upstream in feature construction. `tests/test_outcome_gnn.py` now has the truncation test
that mirrors the state table's — build window *t*'s features from the whole match, rebuild from
tables truncated at *t*, assert identical — and it is verified to **fail on the old behaviour**,
naming all seven leaking columns, and pass on the new.

### Making B1 the floor: what it took to get an interpretable answer

For most of this module's life the graph model reached the logits through a *parallel learned*
linear path from the scalar state. It could in principle rediscover B1, but only by gradient
descent from a random start — so a null result was ambiguous between "graphs do not help" and
"the network failed to relearn goal difference", and the floor was chance.

It now runs as a **residual on a fitted, frozen B1**:

1. `fit_ladder` already fits B1 on the training fold and predicts every fold, so the frozen
   baseline is provably the same B1 the table above reports — no refit, no new leakage surface.
2. Its clipped log-probabilities are **added** to the model's output, and the graph head is
   **zero-initialised**. At step 0 the prediction is therefore exactly B1's.
3. Early stopping scores the **untrained** model too, so it can always fall back to B1.

That third point was a bug I found only by running the thing: the trainer evaluated validation
only *after* each epoch, so the initial state — the one that equals B1 — could never win. "B1 is
the floor" was a claim the code did not honour. It now reports `best_epoch = -1` when nothing beat
the starting point, which happened for **3 of 72** configurations.

The payoff is that the reported Δ vs B1 means something: the model was handed B1 and could not
improve on it. `--baseline-residual none` reproduces the old parallel path for comparison.

**Checkpoint weighting: a fix I proposed, measured, and could not justify.** All 16 checkpoints
carried equal loss, although minute 15 is close to irreducible (B0 scores ~1.06 there) and minute
90 is nearly determined, so a large share of the objective was spent fitting noise. Three schemes
were tried — `uniform`, `linear` in match time, and `b0_signal` (inverse of B0's per-checkpoint
log-loss on the *train* fold) — each selected on validation, with every reported metric left
unweighted so the ladder stays comparable.

| scheme | times selected (of 9) | verdict |
|---|---|---|
| `uniform` (the control) | **5** | wins the plurality |
| `b0_signal` | 3 | won the two runs with the *worst* test scores (1.0793, 0.8132) |
| `linear` | 1 | — |

Validation margins were 0.004–0.038, i.e. noise, and where reweighting won the selection it
coincided with the worst generalisation. It stays available and validation-selected, but it is
**not** an improvement and is not presented as one.

### The earlier negative result was largely an optimiser bug

**Earlier versions of this README reported the GNN as significantly worse than B0 in all 9 runs
and attributed it to too few independent training labels. Both claims were wrong.**

Two measurements overturned them, in order:

**1. The data-scarcity explanation does not survive contact with a learning curve.**
`scripts/estimate_ceiling.py` fits the ladder on random subsets of the pooled 1,140-match corpus
(subsampled **by match**, 5 draws per size):

| Rung | 280 → 560 train matches (Serie A fold) | subsample noise | verdict |
|---|---|---|---|
| B0 | 0.7494 → 0.7456 | 0.0058 | **plateaued** |
| B1 | 0.7257 → 0.7090 | 0.0118 | still improving, barely |
| B2 | 0.9586 → 0.7785 | 0.0550 | far from converged |

B0 saturates by ~280 matches and the whole headroom beneath it is **~0.037 log-loss** — far less
than the GNN's then-deficit of +0.15 to +0.24. More data could not have closed that gap.

**2. The optimiser was the cause.** `optimiser.step()` sat inside the per-match loop, so batch
size was literally **1**: ~260–300 updates per epoch, each from one match's 16 heavily-correlated
checkpoints. Best validation epoch was 0 or 1 in 6 of 8 runs — a model never better than
initialisation-plus-one-step. Batching 16 matches per step (and encoding all window graphs in one
PyG pass) changes the result:

Both columns below are the *parallel-`state_head`* architecture — this comparison isolates the
batching, so neither column is the current canonical arm (which is the residual on B1, above):

| | batch = 1 | batch = 16 |
|---|---|---|
| PL matchweek | 0.9902, Δ +0.1933, **3/3 significant** | **0.8629**, Δ +0.0660, 0/3 |
| Serie A cross-season | 0.9012, Δ +0.1508, **3/3 significant** | **0.7336**, Δ **−0.0168**, 0/3 |
| Serie A within-season | 0.9551, Δ +0.2425, **3/3 significant** | **0.8298**, Δ +0.1173, 1/3 |
| Significantly worse than B0 | **9 of 9 runs** | **1 of 9 runs** |
| Best validation epoch | 0–3 | 1–28, median 7 |
| ECE (Serie A cross-season) | 0.128 | **0.045** |
| Wall time, 6 configs | 663 s | **145 s** |

Controlled: given an **identical 6-configuration budget** batch=1 reproduced its own 3-config
result exactly (the extra learning rate was never selected), and every batch-16 configuration beat
every batch-1 configuration on validation with no overlap. So the gain is the batching, not a
wider search.

**A second inference also has to be withdrawn.** The capacity sweep previously chose the
*smallest* model (5k–13k params) in 7 of 8 runs, which was reported as evidence that the corpus
could not support capacity. What batching actually did was make capacity **roughly neutral**, not
make bigger better — the spread between the best 5k, 13k and 77k configuration collapsed from
**0.25–0.28 to a mean of 0.038** log-loss:

| | 5k | 13k | 77k | spread |
|---|---|---|---|---|
| batch = 1 (PL seed 0) | **0.908** | 0.912 | 1.190 | 0.282 |
| batch = 16 (PL seed 0) | 0.833 | 0.851 | **0.800** | 0.051 |

Across the 9 canonical runs the winner is now 13k four times, 5k three times and 77k twice — the
largest model went from *consistently worst* to *competitive and sometimes best*, which is why the
old inference fails. It is not that the corpus wants a big model; it is that at batch size 1 extra
parameters were only extra surface for single-match gradient noise, so the sweep's preference was
measuring the optimiser rather than the corpus.

Both fixes that this section previously listed as unbuilt — checkpoint weighting and the residual
on a fitted B1 — have since been built and measured; see the two subsections above. Neither
rescues the model. What remains true is that the GNN does not beat B1 anywhere, and that it
overfits after its validation minimum.

Also measured: **pooling the corpora is safe and mildly useful** — B0 −0.005 to −0.011, B1 −0.017
on the Premier League fold, B2 −0.17 to −0.23. Cross-provider training needs no domain adaptation
to pay off.

### What this shows

**B1 wins on the cross-season split**: shots, passes and accumulated xThreat genuinely add
over the scoreline. But on the **unconfounded within-season control, B0 wins** and B1/B2 are
indistinguishable from it — with 60 test matches the intervals overlap heavily, so B1's
advantage may be specific to the cross-season setting rather than general.

**The graph sequence model is indistinguishable from B1 on both unconfounded splits, with the point
estimate in its favour on each — and it is the best model on the primary corpus.** That is the
fourth version of this conclusion, and every revision was caused by a bug in this repository rather
than by new data:

| # | claim | what falsified it |
|---|---|---|
| 1 | "significantly worse than B0 in 9/9 runs; 300 labels cannot support a sequence model" | `optimiser.step()` ran once per match — batch size 1 |
| 2 | "the corpus cannot support capacity" (sweep prefers the smallest model) | an artefact of batch size 1; capacity is near-neutral once fixed |
| 3 | "cannot improve on B1 even when handed it for free; high seed variance is part of the finding" | 7 of 10 node features were full-match values |

What is left is deliberately modest. Δ vs B1 is **0/10 significant** on the Premier League and
0/3 on the within-season control. "Indistinguishable from B1" is the honest reading — not a win,
and at ten seeds not even a win on points: the Premier League Δ is +0.0076, i.e. pointing the
wrong way. On Serie A cross-season the graph model is still significantly *worse* than B1 in 2 of
3 runs.

What is genuinely new is that the model is no longer *broken* — but that claim also needed
trimming. Best-epoch is consistent (3–6 on the Premier League), which still holds. The seed spread
is **±0.024 on the Premier League, not ±0.002**, and B1 has the lowest ECE (0.0442 against the
graph model's 0.0607), so "the most stable and best-calibrated rung" is withdrawn. A model that
ties the best baseline without leaking is still worth more than the three previous versions, which
were measurements of bugs — it is just not the stable winner this paragraph once described.

**Withdrawn: "richer node features do not transfer from Module 2."** That was three seeds. This
section previously ended by saying the instability "cannot be distinguished from intrinsic" at
three seeds and that settling it was "the next thing to try, not a settled negative". It has now
been tried, at **ten seeds per arm, every run at the same commit**, under a decision rule fixed
before any seed past 2 existed (`scripts/compare_node_features.py`):

| arm | log-loss | ± std | Δ vs B1 | sig | beats B1 |
|---|---|---|---|---|---|
| `volume` (canonical) | 0.7989 | 0.0236 | +0.0076 | 0/10 | 5/10 |
| `volume+direction` | 0.7984 | 0.0507 | +0.0071 | 1/10 | 6/10 |

**They are indistinguishable.** Paired by seed, the difference is −0.0005 at **p = 0.49**, with the
direction arm ahead in 6 of 10. The published negative was an artefact of three seeds, and so
would a published positive have been. The pre-registered rule requires both a lower mean *and* a
significant paired difference, so `volume` stays the default — not because direction lost, but
because nothing here separates them.

The mechanism this section used to assert — sample size per feature, ~5–10 passes per 15-minute
window against ~40 per match — is **not what the evidence points at**. The sweep selects capacity ×
learning rate × checkpoint weighting on ~70 validation matches, `train_outcome.py` already warns
that this "is enough selection pressure for the winner to be noise", and across the 20 runs the
configuration that wins on validation is *negatively* correlated with test performance
(ρ = **−0.359**). Ten seeds produced ten different selected configurations.

Pinning the choice tests that directly. `--capacity` pins capacity, and averaging validation loss
across all ten seeds picks one configuration per arm instead of re-picking inside each — 10× the
validation data behind the decision, and test is never consulted:

| arm | log-loss | ± std | Δ vs B1 | sig | beats B1 |
|---|---|---|---|---|---|
| `volume`, pooled selection | 0.7889 | 0.0204 | −0.0024 | 0/10 | 6/10 |
| `volume+direction`, pooled selection | **0.7790** | **0.0148** | **−0.0123** | 2/10 | **8/10** |

The direction arm's spread falls **3.4×** (0.0507 → 0.0148) and both arms improve. That is the
signature of selection noise rather than feature noise: the features did not change, only how the
configuration was chosen.

**This does not promote anything, and the distinction matters.** The pooled runs were designed
*after* Phase 1's test numbers were known. Letting them move the verdict would be the exact
post-hoc selection the pre-registration exists to prevent, and 0.7790 vs 0.7889 is p = 0.23 in any
case. What they establish is a mechanism and a hypothesis. Confirming it needs a fresh
pre-registered run on a split not used to form it — Serie A's within-season control is the
obvious candidate, and it is untouched by all of this.

Also still worth trying: **a larger unit of analysis**, since the ceiling estimate leaves only
~0.037 log-loss of headroom under B0 at this corpus size. The two graph-enrichment items this
sentence used to name as open — xT-weighted edges and shot-chain involvement — have both since been
built, and `docs/ROADMAP.md` records each as a failure: xT weighting makes six of seven metrics
*more* positional, and shot-chain involvement is substantially another volume proxy.

**Two label caveats, reported not hidden.** The derived running scoreline reproduces the
recorded final score for **758/760 games (99.7%)**; the two failures are Wyscout matches where
a goal is simply absent from the event stream, and no phantom goal was inserted to hide it.
And the test season's outcome prior differs from the training season's (away wins 28.9% →
35.0%), a real calibration headwind.

`goal_diff` dominates B2's permutation importance (0.563), which is the expected sanity check —
anything outranking it would mean the feature layer is broken.

---

## Module 4 — recurring tactical patterns

Clusters possession chains two ways and measures how often each pattern precedes a shot. On the
Serie A corpus that is **93,757 chains** (those with ≥3 provider-comparable actions, from 118,887
reconstructed); the Premier League corpus contributes 48,048. Serie A results are given first
because they carry the cross-provider stability test; the Premier League repeat follows.

> **These numbers changed when the possession rule was retuned** (see
> [Possession chains](#possession-chains-statsbomb-has-them-wyscout-does-not)). Chains are now
> longer and fewer — 118,887 rather than 186,318 on Serie A — so every count, base rate and lift
> below was recomputed. The conclusion did not change: the interpretable baseline still beats the
> learned encoder at every k on both corpora, and by a **wider** margin than before.

### Base rate: 16.0%, not 14.9%

14.9% of *all* chains contain a shot, but the module clusters only chains with ≥3 comparable
actions, and longer possessions are likelier to shoot — so the population being clustered has a
**16.0%** base rate. Every lift below is measured against that; using the unfiltered figure would
inflate them all.

The comparable-types filter is still doing real work, though less than it was: raw chain length
differs between providers by **1.26×** (mean 11.64 vs 9.28 actions, StatsBomb logging carries as
dribbles), and filtering moves it to **0.82×** (7.51 vs 9.21). Both are closer than the raw gap,
but note the filtered ratio is slightly *further* from parity than the 0.90× it was before
retuning — absorbing brief opponent touches lengthens Wyscout chains a little more than StatsBomb
ones. Without the filter the clustering would partly be clustering the data provider.

### Results (k = 8, cross-season test fold)

Hand-crafted representation, P(shot | cluster) with Wilson intervals against the 16.9% test
base rate:

| Cluster | Auto-generated name | Share | P(shot) | 95% CI | Lift |
|---|---|---|---|---|---|
| 4 | set-piece long from middle third, high threat | 3.3% | **0.592** | [0.566, 0.617] | **3.50×** |
| 6 | set-piece long lateral from middle third, high threat | 11.3% | 0.303 | [0.290, 0.316] | 1.79× |
| 2 | set-piece brief from final third | 10.4% | 0.296 | [0.283, 0.310] | 1.75× |
| 7 | open-play direct from defensive third | 8.6% | 0.281 | [0.267, 0.296] | 1.66× |
| 5 | long from middle third | 21.9% | 0.172 | [0.165, 0.180] | 1.02× |
| 0 | set-piece lateral from middle third | 15.3% | 0.076 | [0.070, 0.083] | 0.45× |
| 3 | set-piece direct from defensive third | 21.6% | 0.048 | [0.044, 0.053] | 0.29× |
| 1 | brief direct from defensive third | 7.7% | **0.008** | [0.005, 0.011] | 0.05× |

**7 of 8 clusters differ from the base rate by more than sampling noise.** Shot rates span
**0.8% to 59.2%** against the 16.9% base — 3.5× above to 22× below.

| Representation | max lift (test) | shot-rate spread | Silhouette | clusters ≠ base | stable on held-out |
|---|---|---|---|---|---|
| **hand-crafted (baseline)** | **3.50×** | 0.584 | 0.111 | 7/8 | 3/8 |
| GRU autoencoder | 1.67× | 0.273 | 0.134 | 8/8 | 6/8 |

**One honest wrinkle on this corpus: the learned encoder is the more *stable* of the two.** Six of
its eight clusters keep an indistinguishable shot rate across the cross-season boundary against
three of the baseline's. The baseline finds far sharper patterns; the encoder finds blander ones
that survive a provider change better. That is a genuine trade, and it is only visible on the
confounded split — on the Premier League below, both are 8/8.

### The same experiment on the Premier League corpus

48,048 chains (single season, so roughly half the Serie A count), base rate **15.6%**, k = 8:

| Representation | max lift (test) | shot rates | clusters ≠ base | stable on held-out |
|---|---|---|---|---|
| **hand-crafted (baseline)** | **4.75×** | 5.9% – 76.3% | 7/8 | 8/8 |
| GRU autoencoder | 2.09× | 0.4% – 33.5% | 5/8 | 8/8 |

max lift by k, and the gap is wider than on Serie A at every single k:

| k | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|
| hand-crafted | 1.78× | 4.80× | **4.75×** | 4.79× | 4.81× |
| GRU autoencoder | 1.32× | 2.13× | 2.09× | 1.88× | 2.96× |

**The interpretable baseline wins at every k on both corpora**, and by a larger margin on the
unconfounded one (2.3× the learned encoder's lift at k=8, against 2.1× on Serie A). All 8
clusters keep an indistinguishable shot rate on the held-out fold for both representations —
expected here, since the split stays inside one season and one provider.

One trade-off worth naming: this run keeps the `PROVIDER_COMPARABLE_TYPES` filter even though a
single-provider corpus does not need harmonising. That discards dribbles (~790 per match in
StatsBomb) and is a deliberate conservatism so the two corpora stay comparable. A
Premier-League-only run could use the full action vocabulary and would probably find more
structure; that is left undone rather than quietly changed.

### What this shows

**The interpretable baseline beats the learned encoder at every k** (3.50× vs 1.67× at k=8;
3.51× vs 1.47× at k=6). Inspecting the latent clusters shows why: two of eight are 97–100%
set-piece-initiated and two more are 76–79%, so the autoencoder is largely clustering *how a
possession started* — the action-type one-hot dominates its reconstruction loss — rather than how
it developed. The same pattern as Module 2, where simple positional features also beat the learned
alternative.

**Cross-season stability isolates the provider effect, and it does not favour the baseline.**
Within a single season and provider, **8 of 8** clusters keep a statistically indistinguishable
shot rate for both representations. Across the season/provider boundary that drops to **3 of 8**
for the hand-crafted baseline and **6 of 8** for the GRU. The baseline finds sharper patterns; the
encoder finds ones that transfer. Reporting only max lift would hide that entirely, and the control
split is what makes the attribution possible at all.

### Human validation: pending, by design

The project's validation plan calls for sampling patterns and judging whether they are
tactically sensible. **That requires a person and has not been done.**
`scripts/review_patterns.py` produces everything a reviewer needs — a 48-row sheet per
representation with match, timestamp, zones and a blank `sensible_y_n` column, plus 16
per-cluster pitch figures drawing the sampled possessions action by action. The app reports the
step as pending rather than implying a review happened.

Cluster names are generated from the same profile numbers printed beside them, ranked relative
to sibling clusters. They are a reading aid and cannot corroborate anything.

---

## Module 5 — pass completion from 360 freeze frames

Built on a third corpus, the **FIFA World Cup 2022** (64 matches), because it is the only
StatsBomb open-data competition here with 360 freeze frames — a snapshot of where the other
twenty players were standing at each event. Nothing transfers back to the league analysis in
either direction, and the page says so.

### Why completion is the headline and pass choice is not

The obvious Module 5 is a pass-choice agent. It is not the headline here, for one reason:
**whether a pass completed is observed; which team-mate a player should have chosen is not.** A
policy can only be scored against a value function this project invented, so "the agent beats
the human" would mean "the agent scores higher on our own reward model" — circular as a claim
about football. Pass completion has a real label and is scored the way Modules 2-4 are.

### Results (3 seeds, mean; lower log loss and Brier are better)

| Model | group_stage (control) | tournament_stage (headline, confounded) |
|---|---|---|
| B0 · completion rate of the training fold | 0.4592 / AUC 0.500 | 0.4411 / 0.500 |
| B1 · logistic on pass length alone | 0.4432 / 0.572 | 0.4201 / 0.587 |
| `event_only` · all event-stream geometry | 0.3646 / 0.807 | 0.3382 / 0.827 |
| `frame_only` · the 360 features alone | 0.3241 / 0.872 | 0.3045 / 0.881 |
| **`event+360`** | **0.3074 / 0.886** | **0.2873 / 0.895** |

**`event+360` beats `event_only` by −0.0572 and −0.0509 log loss, significant in 3 of 3 seeds on
both splits**, under a paired bootstrap resampled *by match* — passes inside one game share a
team, an opponent and a game state, so resampling them independently would report an interval
several times too tight.

The line worth reading twice is `frame_only`: the 360 features with **no event geometry at all**
beat every event-stream feature combined. Where the opponents stood carries more about whether a
pass survives than how far and in which direction it was played. **This is the first unambiguous
"the enrichment works" result in the project** — and unlike the graph-representation work in
Module 2, it rests on an observed label rather than on a metric this project chose.

Seed spread is ~1e-5 and is *not* the uncertainty: a logistic regression on a fixed fold is a
convex problem, so the seeds differ only in initialisation. The bootstrap interval is the honest
one. The model is deliberately a logistic regression — the comparison of interest is between
*feature sets*, and a linear model keeps that a statement about information rather than capacity.

### The gate that failed, and what it cost

Two targets were registered before anything was built. The coordinate check **passed at 99.37%**
and immediately earned its place: the first implementation applied SPADL's `play_left_to_right`
flip to the frames and scored **50.74%** — the bimodal signature of half the data being mirrored.
StatsBomb already stores 360 from the attacking team's perspective. Nothing downstream would have
shown it; a covered team-mate simply reads as open.

The action-space target **failed at 53.4%** against a 70% bar. The freeze frame is captured when
the ball is *released* and the receiver moves while it travels, so the recipient sits near the
ball's arrival point only for short passes — 84% under 10 m, 13% over 30 m. Filtering to passes
under 20 m reaches 71.7% and would clear the bar, but that selects on the action actually taken,
so it is not reported as a pass. The completion model sidesteps this entirely: it asks whether a
pass to *this location* survives and never identifies a recipient, which is why it is the layer
that carries the module.

### The pass-choice layer — two claims, only one of which is evidence

The RL leg is built and reported as **exploratory**, split into two claims that are not the same
kind of statement. A conditional (McFadden) logit scores each visible team-mate and softmaxes over
whichever candidates the frame happens to show — the choice set varies from decision to decision,
which is exactly what that model is for, and 360 objects are anonymous so there is no player
identity for a network to embed.

**Claim 1 — imitation. Real observed label, and it could have failed.** Did we predict the pass a
World Cup player actually made? Top-1 accuracy over test decisions, 3 seeds, ties given `1/k`
credit rather than a free hit:

| Policy | group_stage (control) | tournament_stage (confounded) |
|---|---|---|
| B1 · team-mate furthest up the pitch | 0.2390 | 0.2434 |
| B3 · uniform over visible team-mates | 0.3227 | 0.3218 |
| greedy value · the agent, maximising our reward | 0.3680 | 0.3622 |
| B0 · nearest visible team-mate | 0.4462 | 0.4681 |
| imitation · event geometry only | 0.4755 | 0.4814 |
| imitation · 360 features only | 0.5484 | 0.5271 |
| **imitation · both** | **0.6137** | **0.6135** |

Read these against B3, not against zero: with 3.57 candidates per decision, guessing already
scores 32%. The learned policy beats uniform by **+0.291 / +0.292** and the nearest-team-mate
baseline by **+0.168 / +0.145**, significant in 3 of 3 seeds on both splits under a paired
bootstrap resampled *by match*. `event+360` beats `event_only` by **+0.138 / +0.132**, 3 of 3 —
**the same ordering as the completion layer, and `frame_only` again beats `event_only`.** Two
independent tasks on the same corpus agree that where the opponents stood carries more than the
event geometry does.

**Claim 2 — value under our own reward. Circular, and reported as such.** Under
`P(complete) × xT(end) − xT(start)`, the greedy agent scores −0.00031 against the human's
−0.00064 on the control split. That is not a finding: the greedy policy selects the candidate
maximising the exact quantity the column measures, so its lead is arithmetic. Pre-registered
target 4 set no bar against B2 and none is claimed.

The cross-comparison between the two tables is where the interesting thing sits. **The
value-maximising agent predicts human choices at 0.368 — barely above the 0.323 of guessing.**
World Cup players are not picking the option that maximises completion-weighted threat. That
admits two readings and this data cannot separate them: either the players are optimising
something else (tempo, risk, what happens two passes later), or our reward is a poor proxy for
what a good pass is. Stating which would require exactly the ground truth the module does not
have.

**Off-policy evaluation was built, and the honest result is that it collapses.** SNIPS, the
doubly-robust estimator, weight clipping and effective sample size are all implemented in
[`eval/off_policy.py`](src/tacticalgraph/eval/off_policy.py). Two things defeat them here, both
registered in advance:

- **Behaviour propensities are not logged.** These are human decisions with no action
  distribution, so the denominator of every importance ratio is *estimated*, which makes IPS
  biased rather than unbiased. Nothing reports a bare IPS number, and ESS sits next to every
  estimate — it ranges from 0.14 of the sample for B1 to 1.00 for the arm that *is* the behaviour
  model.
- **The reward is computable for every candidate, not just the taken one.** Importance sampling
  exists to recover the outcome of actions nobody took; here there are none. The doubly-robust
  residual `r − Q(s, a)` is therefore identically zero — `residual_max_abs` is **0.0** in all six
  reports — and DR is the direct method wearing a different name. That is the module's actual
  finding about off-policy evaluation, and the estimator returns the residual so the collapse is
  visible in the output rather than asserted in prose.

The bound underneath all of it: **the chosen action is identifiable for only 53.6% of decisions**,
so imitation is scored on that subset, and the action space averages 3.57 candidates rather than
the ten a complete frame would give.

### Trained on Kaggle

Extraction and training are deliberately split. `scripts/build_pass_options.py` runs locally
because it needs 1.8 M raw freeze-frame objects, and writes a **6.2 MB** self-contained parquet
with the fold assignment baked in as a column. `scripts/train_pass_completion.py --table <path>`
then runs anywhere — no `DATA_ROOT`, no corpus, no split machinery — so a Kaggle run and a local
run provably score the same partition. Driver:
[`notebooks/kaggle/module5_pass_completion.ipynb`](notebooks/kaggle/module5_pass_completion.ipynb).

---

## Resource footprint

Everything runs on a laptop; nothing here needs a Kaggle GPU session, which is the point.

| Stage | Wall time | Peak RSS | Notes |
|---|---|---|---|
| Download (760 matches) | ~8 min | — | 1.4 GB raw, resumable |
| SPADL conversion, both providers | 53 s (Wyscout) + ~4 min (StatsBomb) | — | 0 failures / 760 games |
| Passing networks (full + windowed) | 128 s | — | 1,520 + 24,320 networks |
| Centrality baseline (volume + xT-weighted) | 6.7 s | 1,548 MB | 19,335 player-match rows, pipeline run twice |
| xThreat fit + per-edge join | 1.5 s | 1,505 MB | fitted on the 260 train matches only |
| GNN `position` | 6.6 s | 672 MB | 4 features |
| GNN `topology` | 11.5 s | 703 MB | 10 features |
| GNN `both` | 7.8 s | 719 MB | 14 features |
| M3 state table (12,160 rows × 16 checkpoints) | 10.2 s | 1,987 MB | leakage-safe, per checkpoint |
| M3 baseline ladder (prior/B0/B1/B2) | 1.5 s | 1,754 MB | incl. val-based capacity selection |
| M3 GNN+Transformer (3-config sweep) | 165 s | 948 MB | all three capacities trained |
| M4 chain table (93,757 chains) | 1.0 s | 1,840 MB | from 1.26 M actions |
| M4 GRU autoencoder | 43 s | 362 MB | self-supervised, 30 epochs |
| Possession rule tuning (30 settings x 380 games) | 70.3 s | 800 MB | grid on mw 1-19, held out on 20-38 |
| M5 360 ingest + coverage check (64 matches) | 17.2 s | 822 MB | 1.8 M frame objects |
| M5 feature extraction (57k passes + 164k candidates) | 52.3 s | 836 MB | writes a 6.2 MB portable parquet |
| M5 completion ablation (5 arms + bootstrap) | 0.1 s | 327 MB | logistic; runs on Kaggle CPU |
| M5 feature extraction incl. per-split xT surfaces | 55.0 s | 871 MB | two surfaces, each fitted on its own train fold |
| M5 pass-choice policy (8 policies + OPE + bootstrap) | 0.6 s | 540 MB | conditional logit; no GPU |

Device: Apple M-series (MPS). GPU allocation is reported as ~0 MB because these graphs
(~13 nodes each, 1,520 graphs) are trained full-batch on CPU tensors — neighbour sampling
would add overhead and approximation for no memory benefit at this scale. It earns its place
in Module 3, where graph sequences get large.

---

## Reproducing

```bash
conda env create -f environment.yml
conda activate tacticalgraph
python -m pip install -e .          # NOT bare `pip` -- see below

cp .env.example .env                # point DATA_ROOT at ~5 GB of free space

python scripts/ingest.py --all               # ~1.4 GB, resumable
python scripts/build_spadl.py --all          # canonical store + enrichment
python scripts/validate_harmonization.py     # Phase 1 gate
python scripts/tune_possession.py            # segmentation rule vs StatsBomb's counter
python scripts/build_networks.py --all
python scripts/visual_qa.py                  # inspect figures before continuing
python scripts/run_centrality.py             # Module 2 baseline
python scripts/train_roles.py                # Module 2 GNN
python scripts/train_roles.py --split within_season   # unconfounded control

python scripts/train_outcome.py                       # Module 3
python scripts/train_outcome.py --split within_season  # control
python scripts/train_patterns.py --k 8                # Module 4
python scripts/review_patterns.py                     # review sheet + figures

# Module 5 lives on its own 360 corpus
python scripts/ingest.py --corpus world_cup_2022 --statsbomb
python scripts/build_spadl.py --corpus world_cup_2022 --provider statsbomb
python scripts/measure_360_coverage.py --corpus world_cup_2022   # the gating measurement
python scripts/build_pass_options.py --corpus world_cup_2022     # portable parquet + xT surfaces
for s in group_stage tournament_stage; do for k in 0 1 2; do
  python scripts/train_pass_completion.py --split $s --seed $k   # headline, real label
  python scripts/train_pass_policy.py     --split $s --seed $k   # exploratory policy
done; done

python scripts/export_demo_bundle.py --corpus premier_league   # refresh demo_data/
# optional: a second corpus for the app's switcher (gitignored, ~13 MB)
python scripts/export_demo_bundle.py --corpus serie_a --secondary
pytest                                       # 74 tests
```

### Environment gotchas, all of them load-bearing

- **`socceraction` 1.5.3 pins `python<3.13`, `numpy<2`, `pandas<3`.** Every pre-existing
  conda env on the development machine violated this, hence a dedicated env. Do not
  "upgrade" numpy to satisfy a newer torch.
- **`pandera` 0.17.2 needs `multimethod<2`** — 2.0 removed the `overload` symbol it imports,
  and without the pin the entire `socceraction.spadl` import fails.
- **Use `python -m pip`, never bare `pip`.** On this machine a system Python 3.13 framework
  pip shadows the conda env on `PATH`, which silently resolves `cp313` wheels and produces
  spurious "no matching distribution found for socceraction" errors.
- **`torch==2.6.0`** is the oldest published for macOS arm64 / cp311; the plan's 2.4.1 does
  not exist for this platform.
- **Data lives outside the repo** via `DATA_ROOT`. The development machine's internal disk
  had 1.8 GB free, so bulk data sits on an external drive. `config.data_root()` fails loudly
  if the volume is not mounted rather than silently creating an empty tree.
- **exFAT sidecars**: macOS writes `._`-prefixed AppleDouble files next to every real file on
  exFAT volumes. They are not parquet. All directory listings go through
  `config.clean_glob()`; a naive glob will crash a reader.

---

## Limitations

- **The season/provider confound is real and undecomposable.** 2015/16 is StatsBomb and
  2017/18 is Wyscout, so the ~11 pp cross-season drop mixes a genuine seasonal effect with an
  annotation-convention effect. This is why every headline number is reported next to a
  within-season control. It is a deliberate, documented trade-off, not an oversight.
- **Pass recipients are inferred, not observed** — ~96% accurate on Wyscout-like density.
  Roughly 1 edge in 25 in the 2017/18 networks is wrong or missing.
- **Possession chains now under-segment slightly** — 0.85x StatsBomb's native chain count,
  having over-segmented at 1.26x before the rule was tuned against that counter on held-out
  matchweeks. Adjusted Rand is **0.907**. The count is a diagnostic; adjusted Rand was the
  pre-registered objective because it penalises over- and under-segmentation together.
- **Minutes played are estimated from first-to-last action**, symmetrically for both
  providers, because Wyscout exposes no per-match position spells. A player with a single
  action is credited 0 minutes and filtered out of the network.
- **Role labels are 4-class**, forced by Wyscout. The fine-grained validation signal exists
  for one of the two seasons only.
- **Module 5 runs on a different corpus from Modules 1-4, and that is a real cost.** The World
  Cup is a tournament: no home/away symmetry, no league table, heterogeneous opponents, and a
  knockout stage that differs systematically from the group stage — which is why
  `tournament_stage` is reported next to an unconfounded `group_stage` control. Nothing from
  Module 5 transfers back to the league analysis.
- **Module 5's pass-choice layer is bounded by an action space 360 can only partly identify** —
  53.6% of decisions have a recoverable chosen action, against a pre-registered 70% bar, so
  imitation is scored on that subset and the module is reported as data-limited rather than
  patched by filtering to short passes (which would select on the action taken). The completion
  model avoids the problem entirely. Two further bounds were registered before anything ran and
  both held: behaviour propensities are unobserved, so every importance-weighted estimate is
  biased and ESS is reported beside it; and the reward is this project's own value model, which
  makes the doubly-robust residual identically zero and collapses DR onto the direct method.
- **The value-maximising policy is not a model of how football is played.** It predicts human
  pass choice at 0.368 against 0.323 for guessing. Either players optimise something other than
  completion-weighted xT, or that reward is a poor proxy; this data cannot separate the two, and
  no claim is made against the human policy in either direction.
- **Modules 1-4 have no 360 freeze-frame data.** Premier League 2015/16 has 0 of 380 matches;
  Serie A has none in either season. Module 5 therefore needs a third corpus
  (World Cup 2022, 64 matches, or Euro 2024, 51), which departs from the league framing. 360 is
  also anonymous and partially visible — measured on a real match: **mean 14.9 of 22 players,
  0% of frames with all 22**, only `teammate`/`actor`/`keeper` flags and no player ids — so the
  action space is position slots, not named players.
- **No tracking data, and this bounds what the graphs can represent.** No open tracking exists
  at league-season scale. Consequences, stated precisely: **player-level defensive centrality is
  not buildable** (360 has no player identity, and out of possession event data records a median
  of only 3-4 actions per player, with ~5 of 11 players reaching 5); and a **defensive-phase
  graph is not buildable from events at all**, only team-level scalars such as line height and
  recovery zones. See [`docs/DATA_SOURCES.md`](DATA_SOURCES.md).
- **Pass-only edges make centrality a volume proxy. Every candidate fix is now built, and the
  cause is measured: they are all still functions of pitch position.** Regressing each metric on
  mean pitch position (quadratically — volume peaks in midfield, so a linear fit would miss the
  arch) shows xT weighting makes a metric **more** positional in 6 of 7 cases: `pagerank` goes
  from R² 0.416 to **0.773**. That is why `pagerank_xt` swings from a 76% midfielder top-50 to a
  **90% forward** one — pass volume peaks in midfield, xThreat peaks in the box, and both are
  position. `shot_involvement` is a third volume proxy (**ρ +0.72** with `degree_total`); fixing
  its denominator (`shot_conversion`) drops that to **−0.09** but raises its positional R² from
  0.056 to **0.473**, and its top-50 from 24% to **76% forwards** — trading one confound for the
  other. Role-relative z-scoring evens the mix but is true by
  construction. **Two things did help**: `strength_out_xt` — the one metric that got *less*
  positional — and residualising against position, which improves 6 of 7 metrics.
  See [`docs/DATA_SOURCES.md`](DATA_SOURCES.md) for the full tables.
- **Event data is a partial representation of football.** Off-ball movement, verbal
  communication and tactical intent are not observable here, and no amount of modelling
  recovers them.
- **Reduced scale by design.** Three competition-seasons across two corpora, small models,
  short training schedules. These are proof-of-concept results, not state-of-the-art claims.
- **Three seeds per configuration everywhere except Module 3 on the Premier League**, which is
  now ten. That exception exists because three seeds proved to be *not* enough: they understated
  Module 3's seed spread tenfold and produced a headline that ten seeds withdrew. Read every
  remaining 3-seed figure — Modules 2, 4, 5, and both Serie A splits of Module 3 — with that in
  mind: the ablation *orderings* have held up wherever they have been re-tested, but the point
  estimates and spreads should not be trusted to two decimal places.
- **Module 3's headline conclusion has been rewritten five times, and every revision was caused
  by a defect in this repository rather than by new data.** In order: too few training labels
  (refuted by a measured learning curve — B0 plateaus by ~280 matches and total headroom is
  ~0.037 log-loss against a deficit of +0.15 to +0.24); "robust across 9 runs" (refuted by
  `optimiser.step()` running once per match, i.e. batch size 1 — fixing it cut "significantly
  worse than B0" from **9 of 9 runs to 1 of 9**); "the corpus cannot support capacity" (the same
  bug); and "cannot beat B1 even when handed it" (refuted by **7 of 10 node features being
  full-match values repeated across all 16 windows**). **The evaluation methodology was sound the
  whole time — temporal splits, per-match bootstrap, val-only sweeps, `reject_random_split` — and
  it caught none of them.** Each was found by reading or exercising the code. The two fixes that
  used to be listed here as unbuilt — checkpoint-weighted loss and a residual on a *fitted* B1 —
  are both built; the residual is kept as the right experimental design, the checkpoint weighting
  is kept as a validation-selected option and is **not** an improvement.
  The fifth revision is the one documented above: "the best model outright on the primary corpus"
  rested on three seeds of code that no longer reproduces. It is the first revision the
  methodology *did* catch rather than miss — but only because the question was re-asked, and it
  was re-asked because the README had recorded that three seeds could not settle it.
- **The Module 3 running scoreline is 99.7% faithful** (758/760 games). Two Wyscout matches are
  missing a goal from the event stream entirely; no substitute goal was invented.
- **Module 4's shot-precursor analysis is associational.** A cluster with a 57% shot rate
  describes possessions that ended in shots; it does not establish that playing that way causes
  them.
- **Module 4's human review has not been performed.** The sheets and figures are generated and
  waiting, so any "proportion judged sensible" is absent rather than estimated.
- **Module 6 ships without video deep links, and that is permanent rather than pending.** The
  original specification called for a timestamp link into match footage; StatsBomb open data
  carries no video and no broadcast timecode, so the link has nowhere to point. It is stated on
  the page rather than left looking unfinished.
- **The corpus switcher offers one corpus on a fresh clone.** It discovers every bundle on disk,
  but a second full bundle is another 13 MB, so secondary bundles are gitignored and must be
  exported locally (`export_demo_bundle.py --corpus <slug> --secondary`). Module 5's reports are
  still carried alongside whichever league corpus is primary, because its own corpus has none of
  the tables the other pages need.
- **The decision inspector shows 150 decisions, not the fold.** They are a deterministic,
  evenly-spread sample of the `group_stage` test fold — enough to browse, not a basis for any
  number. Every metric on that page is recomputed from those 150 and labelled as such; the
  module's actual results come from the full fold and live on the Module 5 page.

---

## Layout

```
src/tacticalgraph/
  config.py            DATA_ROOT resolution, dataset specs, exFAT-safe globbing
  data/
    download.py        resumable acquisition for both providers
    adapters.py        one conversion path, parameterised by provider
    schema.py          canonical columns, PROVIDER_COMPARABLE_TYPES, leakage guard
    recipient.py       recipient inference + scoring harness
    possession.py      chain reconstruction + scoring harness
    roles.py           25-position -> 4-class collapse, the only place it is defined
    aliases.py         club table + player name matching
    players.py         cross-provider player directory
    freeze_frames.py   360 ingestion; the coordinate check that caught a mirrored pitch
    enrichment.py      StatsBomb-only fields, quarantined for validation
    spadl_store.py     partitioned parquet store
  graphs/
    passing_network.py full-match and 15-min/5-min-stride windowed networks
  features/
    centrality.py      classical baseline (inverted weights for path metrics)
    match_state.py     M3 labels + leakage-safe per-checkpoint features
    chains.py          M4 possession chains, features and token sequences
    pass_options.py    M5 pass features: lane occupancy, pressure, candidate sets
  models/
    role_gnn.py            GraphSAGE + the three feature sets
    outcome_baselines.py   the B0/B1/B2 ladder
    outcome_gnn_transformer.py  GraphSAGE per window + causal Transformer
    chain_encoder.py       GRU autoencoder over possession sequences
    pass_completion.py     M5 logistic completion model + baselines, dependency-free
  eval/
    splits.py          temporal splits; rejects random splits
    clustering.py      representation comparison + stability diagnostics
    outcome_metrics.py log-loss/Brier/ECE, bootstrap resampled BY MATCH
    patterns.py        Wilson intervals, shot lift, cross-season stability
    resources.py       wall time and peak memory for every run
  viz/
    pitch.py           mplsoccer networks, provider comparison plot
  demo/
    bundle.py          loads demo_data/ (or DATA_ROOT); no streamlit import
app/
  Home.py              phase status, corpus, the confound stated up front
  _shared.py           cached loaders, status banner, forces the Agg backend
  pages/1..6_*.py      one page per macro phase
scripts/               one entry point per phase, plus export_demo_bundle.py
demo_data/             ~7.4 MB committed bundle -- the demo's input
tests/                 187 tests
```

## References

- Decroos et al. (2019), *Actions Speak Louder than Goals* — SPADL / VAEP.
- Pappalardo et al. (2019), *A public data set of spatio-temporal match events in soccer
  competitions*, Sci Data 6:236 — the Wyscout open dataset.
- Hamilton et al. (2017), *Inductive Representation Learning on Large Graphs* — GraphSAGE.
- StatsBomb Open Data — <https://github.com/statsbomb/open-data>.

---

# Version 2 notes

Everything above belongs to version 1 and is left as it was. Entries below are dated.

## Decisions

### Version 2 is post-match analysis of the coach's own team (2026-12-27)

Version 2 supports a coach after a match, on their own team. Opponent scouting before a match moves
to version 3, and so does comparing different teams. The demo therefore follows one team over three
or four matches. Rejected: doing both uses at once, because one clear use comes first.

### Our own tracking readers, with kloppy only as a check (2026-12-27)

The IDSSE and SkillCorner files are read by our own code into one common format. `kloppy` 3.19.1 is
used only by `scripts/check_tracking_reader.py`, as an independent reading of the IDSSE files.
Rejected: `kloppy` as the main reader, because it drops SkillCorner's `is_detected` flag and the
filmed area. A quality audit needs to know which positions were seen and which were estimated.

## Results

### All 27 open tracking matches are readable (2026-12-27)

7 IDSSE and 20 SkillCorner matches were built, with none excluded. The tables equal the raw files on
all 27. Against `kloppy`, the largest position difference was 0.0000 m over 115,000 positions (the
first 5,000 frames of the first half of J03WOH). This shows that both readers read the file the same
way. It does not show that the provider's positions are accurate.

### Only 59.3% of positions in SkillCorner 1886347 are observed (2026-12-27)

The other 40.7% are estimated by the provider. The share is over all player rows with a period, in
play or not, read from `is_detected`. It describes one match, not the source.

## Known traps

### SkillCorner phases can run past half-time (2026-12-27)

In 16 of 20 matches the frame range of the last first-half phase reaches into the second half's
frames. A stretch of play must be split where `period` changes, not only where play stops.

### IDSSE events are about 5 s off the tracking in two matches (2026-12-27)

This was seen in J03WN1 and J03WMX. Version 2 does not use the events yet. Any later work that joins
events to positions must measure and correct the offset first.
