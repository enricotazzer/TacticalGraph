# Module 0 — the league-wide baseline

The population later modules compare a single team against. Built from **3,220 matches / 6,440
team-matches across 23 competition-seasons**, every one of which was audited as complete before it
was used.

This document reports what the open corpus can support and, at greater length, what it cannot.
The second half is the larger finding.

> **Corrected in December 2026.** Penalty shoot-outs used to count as open shots. The figures for
> competitions with a knock-out stage were recomputed without them; those of the four 2015/16
> leagues do not change.

---

## 1. The corpus is mostly not usable, and that decides the module

StatsBomb open data publishes **80 competition-seasons**. `scripts/audit_coverage.py` classifies
each one against a rule fixed before it ran:

| Verdict | Count | Meaning |
|---|---|---|
| complete | 22 | a full double round-robin (≥97%), or a tournament reaching a Final over ≥8 teams |
| curtailed | 1 | FA WSL 2019/20 — dense to the week COVID stopped it, 87 of 132 |
| **sample** | **57** | everything else. Ingested and counted, never aggregated. |

**3,133 of 3,961 released matches sit in complete seasons**, but that ratio flatters the corpus.
The samples are not small versions of seasons — they are non-random slices:

- 1. Bundesliga 2023/24 is **34 matches of 306**; Ligue 1 2022/23 is **32 of 380**; La Liga
  2020/21 is **35 of 342**; Premier League 2003/04 is **38 of 380**.
- All **fifteen** Champions League releases are a single match: the final.
- The historic World Cups (1958–1990) are 1–6 matches each, not tournaments.
- Most La Liga seasons are one club's fixtures.

### The consequence

**There is exactly one complete men's league season in the entire open corpus.** Four leagues
share 2015/16 — Premier League, Serie A, La Liga and Ligue 1, 1,517 matches — and nothing else in
men's league football is whole.

The brief that commissioned this module asked for *"pressing intensity trends across seasons"*,
*"xG-per-zone evolution over time"*, *"set-piece contribution and how it's changed"* and
*"formation trend shifts over the covered seasons"*. **None of these is computable for men's league
football.** Building them from the 30-odd-match samples would produce a chart of StatsBomb's
release schedule with football's name on it.

**The only genuine season panel in the open corpus is the women's game.** The FA WSL has four
complete seasons, 2018/19 to 2023/24. That is the entire longitudinal league dataset available,
and it is the reason the trend section below is women's football rather than men's.

---

## 2. The comparability gate, and why it runs per axis

A per-match action rate that moves between competitions or seasons has two possible causes:
football changed, or the annotation did. This project has already been bitten by the second —
StatsBomb logs 29.6 `bad_touch` per match against Wyscout's 0.1, a **296×** gap that is convention,
not play.

`scripts/audit_annotation_drift.py` applies the band this repository already defends for two
providers:

> a type is comparable iff `max(per-match rate) / min(per-match rate) ≤ 1.33` across the axis

The gate **cannot** separate the two causes and does not try. What it does is bound the claim: any
metric depending on a flagged type is reported but never drawn as a trend or used to rank.

It runs **per axis**, because comparability is a property of the comparison. Four leagues in one
season and four seasons of one league face different failure modes.

Two numbers are reported per metric. The **verdict** is binary and follows the pre-registered rule.
The **materiality** — what share of the metric's worst-affected component comes from flagged types
— is a fact reported beside it, because the verdict cannot distinguish a metric that is ruined from
one that is barely touched. Materiality is computed per component, not pooled: `interception` sits
in PPDA's denominator of ~90 defensive actions, and pooling it with the ~880-pass numerator made a
one-third-compromised denominator look like a 4.8% problem.

---

## 3. Axis 1 — four men's leagues, one season (2015/16)

1,517 matches, one provider, one season, so a difference between these leagues is not a difference
in era or annotation. **5 of 21 action types still fail the gate**, `interception` worst at
**1.79×** (La Liga 47.1 per match, Serie A 26.3).

**3 of 11 metrics survive**: `shots`, `shot_distance_mean`, `box_shot_share`. All are built from
`shot`, the single most stably annotated type in the corpus (1.13× across these four leagues).

| Metric | Ligue 1 | La Liga | Premier League | Serie A |
|---|---|---|---|---|
| shots per team-match | **11.69** | 12.06 | 13.04 | **13.16** |
| mean shot distance (m) | 17.35 | **16.74** | **16.66** | 17.81 |
| share from inside the box | 0.608 | **0.634** | 0.618 | **0.567** |

Every figure carries a 95% interval resampled **by match** (400 draws); the two rows of a game
share an opponent and a game state, so resampling rows would narrow every interval.

**What separates, and what does not.** Of 6 league pairs: 4 separable on shot count, **5 on shot
distance**, 4 on box share. The Premier League and Serie A are *indistinguishable* on shot volume
(13.04 vs 13.16), as are La Liga and Ligue 1 (12.06 vs 11.69) — so the honest reading is two tiers,
not a ranking of four.

The coherent finding is **Serie A against La Liga**, separable on all three:

> Serie A took the **most** shots of the four leagues and took them from **furthest out**
> (17.81 m) and **least often from inside the box** (56.7%). La Liga took **fewer** shots but from
> **closest** (16.74 m) and **most often inside the box** (63.4%).

Two different routes to a shot, visible on the only three metrics that survive an annotation gate.

**PPDA is not reported as a league comparison.** It is the metric the brief most wanted, and
`interception` — a third of its denominator — is the worst-drifting type on this axis. A PPDA
table across these four leagues would be measuring StatsBomb's per-league annotation as much as
pressing.

---

## 4. Axis 2 — the women's season panel, and its total gate failure

FA WSL 2018/19 → 2023/24, four complete seasons, 457 matches. This is the axis the brief's trend
questions would have to be answered on, since it is the only season panel that exists.

**It fails the gate completely. 0 of 11 metrics are comparable across these four seasons.**

Seven action types are outside the band:

| Type | 2018/19 | 2019/20 | 2020/21 | 2023/24 | max/min |
|---|---|---|---|---|---|
| `shot_freekick` | 0.90 | 0.80 | 0.72 | 0.48 | 1.85 |
| `shot_penalty` | 0.22 | 0.25 | 0.27 | 0.17 | 1.58 |
| **`interception`** | 24.09 | 22.02 | **34.02** | 28.88 | **1.54** |
| `freekick_crossed` | 12.12 | 11.09 | 10.71 | 8.52 | 1.42 |
| `keeper_punch` | 0.91 | 1.29 | 1.27 | 1.11 | 1.42 |
| `freekick_short` | 8.73 | 10.45 | 9.63 | 11.89 | 1.36 |
| `keeper_claim` | 3.70 | 3.49 | 3.85 | 4.72 | 1.35 |

`interception` jumps **1.54× between two adjacent seasons** (22.0 → 34.0, 2019/20 → 2020/21).
A step between neighbours is more suggestive of a specification change than a gradual drift is of
tactical evolution — but the gate cannot prove that, and neither can this document.

Materiality shows the damage is uneven, which is why it is reported:

| Metric | Worst-affected component | Verdict |
|---|---|---|
| `set_piece_shot_share` | **69.9%** | ruined |
| `ppda` | **30.9%** | seriously compromised |
| `shots`, `shot_distance_mean`, `box_shot_share` | 3.7% | marginal |
| all pass metrics | 1.1% | marginal |

**The pre-registered rule is applied as written.** A materiality threshold would let the shot and
pass metrics through at ~1–4%, and that is a defensible design — but adopting it *now*, having seen
which types flagged and which metrics it would rescue, is exactly the post-hoc selection the
pre-registration exists to prevent. It is recorded here as a candidate rule for a future run,
pre-registered before that run rather than after this one.

So the headline stands:

> **The only longitudinal league dataset in public football event data cannot support a single
> trend claim under this project's own comparability standard.**

WSL 2019/20 carries a second caveat regardless: 87 matches rather than 132 because COVID curtailed
the season. The record is complete as played; the season is not comparable in length or in
competitive context, which is why every metric here is a per-match rate.

---

## 5. Axis 3 — tournaments, as before/after pairs

Two time points is a comparison, not a trend, and no line is drawn through them.

| Pair | Metrics separable |
|---|---|
| World Cup 2018 → 2022 | 5 of 11 |
| Euro 2020 → 2024 | 3 of 11 |
| Women's World Cup 2019 → 2023 | 2 of 11 |
| Women's Euro 2022 → 2025 | **0 of 11** |

The Women's Euro pair is the cleanest gate result anywhere in this module — only `shot_penalty`
flags — and it separates on nothing. Two editions of the same tournament three years apart are
indistinguishable on every metric measured here. That is a real, if unexciting, finding, and it is
the right kind of null: a well-measured one.

---

## 6. Comparisons this corpus cannot support

Stated because they are the obvious things to try, and each would produce a plausible number.

- **Men versus women.** The men's leagues here are all 2015/16; the women's are 2018–2024. A
  gender difference is fully confounded with era. The temptation is real — women's competitions
  show a higher box-shot share (0.656 vs 0.618) — but the WSL's own box share moves from 0.606 to
  **0.734** across its four seasons, which is larger than the gender gap and points the same way.
  Era is the more parsimonious explanation and this corpus cannot separate them.
- **League versus tournament.** Shot rates are close (12.90 vs 12.63 per team-match), but
  the league sample is dominated by 2015/16 men's football and the tournament sample by 2018–2025
  international football. Same confound.
- **Anything over time in men's league football.** One season exists.

---

## 7. What later modules should take from this

- **The population baseline is the 2015/16 four-league table in §3**, on the three gate-surviving
  metrics. A team can be placed against it honestly.
- **`ppda` and `set_piece_shot_share` are not comparison-safe** on any axis measured here. They
  remain useful *within* one competition-season, where annotation is constant; they are not a way
  to compare a team to another competition.
- **A team-versus-population claim must name its reference competition.** "Above the league-wide
  norm" is not meaningful across this corpus; "above the 2015/16 Premier League norm" is.

## 8. Limitations

- Every metric is a direct count or distance. No xG, no xThreat — StatsBomb xG sits in this
  project's enrichment quarantine, and a fitted xThreat surface would make every cross-competition
  comparison partly a statement about the fitting corpus.
- `PROVIDER_COMPARABLE_TYPES`, the 14-type Wyscout intersection, is deliberately **not** applied:
  Module 0 is single-provider throughout, so the full StatsBomb vocabulary is used.
- Serie A contributes only its **StatsBomb 2015/16** partition. Reading the whole corpus would
  blend it with Wyscout 2017/18 and reintroduce the exact season/provider confound the Premier
  League corpus was added to escape.
- The 1.33 band, the 97% completeness threshold and the 8-team tournament floor are judgements,
  not measurements. They are stated so they can be argued with.
- Non-overlapping intervals are a conservative separability test: they imply significance but are
  not implied by it. For a descriptive comparison with no pre-registered hypothesis, that is the
  right direction to err.
