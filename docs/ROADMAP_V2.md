# Version 2: plan

> **Note of 2026-12-28.** Decisions taken on 2026-12-27 change the plan below:
>
> - v2 is about the coach's own team after the match; the opponent analysis moves to v3;
> - hypotheses H1b, H2b, H4, H5 and H6 are out of v2.0;
> - tracking comes first: its analysis is in [TRACKING_DATA.md](TRACKING_DATA.md);
> - phases of play will cross our own rules with SkillCorner's phases.

Version 1 answered "what can passing networks and event data support?" and closed with a corrected
set of results. Version 2 has two aims:

1. turn the validated part into a tool that a coach or an analyst can use without reading a paper;
2. test the one explanation v1 kept arriving at (*the limit is the relation, not the model*) with
   data that contains other relations: off-ball positions.

Sizes (S, M, L) are relative. Source facts were checked on the web on 2026-12-23; anything marked
"to verify" was not confirmed on a primary page.

## Rules that carry over from v1

- Every hypothesis, its metric and its decision rule are written down before the test fold is read.
- One configuration per arm, chosen on validation averaged over seeds.
- Resampling is by match; tests on chains are clustered by team-match; every null result reports
  its minimum detectable effect.
- A negative control for every family of tests, judged per block and not only on the total.
- Every report carries the commit that produced it, and a test compares the tables in the documents
  with the report files. Both were added while closing v1.
- New in v2: clustering results are given over several random seeds. In v1 the playbook's success
  claims moved between 11 and 47 with the seed.

## Data

| Source | Content | Licence | Use in v2 | Can it be in the public demo? |
|---|---|---|---|---|
| StatsBomb events, already local | 1,211 matches from 9 league seasons (women's leagues, Indian Super League) and 428 from 9 tournaments, never used for result prediction | StatsBomb user agreement | Independent test set for H1 and H2 | Aggregates and figures only, with the logo |
| StatsBomb 360 | 426 matches. Complete: World Cup 2022, Women's World Cup 2023, Euro 2020 and 2024, Women's Euro 2022 and 2025 (292 matches). The rest covers single clubs | Same | Pass choice beyond one tournament | Same |
| [IDSSE / Bassek et al.](https://doi.org/10.6084/m9.figshare.28196177) | 7 Bundesliga matches, 25 Hz tracking with official events, 2.6 GB | CC BY 4.0 | First tracking pipeline and public demo | **Yes**, with credit |
| [SkillCorner open data](https://github.com/SkillCorner/opendata) | 20 A-League matches (10 added in September 2026), 10 Hz broadcast tracking with derived events | MIT | External check of the tracking pipeline | **Yes**, with credit |
| [PFF FC World Cup 2022](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data) | 64 matches of tracking and events, by request form | No terms found | Same matches as our 360 data: how much does a freeze frame miss? | No, until terms are confirmed in writing |
| Metrica sample data | 3 anonymised matches | No licence | Parser tests only | No |
| football-data.co.uk, ClubElo | Results, odds, ratings for 2015/16 | Restrictive or not stated | Not planned as an input. Team strength is computed from our own results | No |

Known traps: StatsBomb issue #82 (360 frames do not join to events for 7 matches after the May 2026
export); `kloppy` drops SkillCorner's `is_detected` flag, so extrapolated positions look observed;
`kloppy` reads PFF tracking but not PFF events.

Consequence for the architecture: the repository stops shipping StatsBomb-derived event samples.
The public demo is built on IDSSE and SkillCorner; the StatsBomb analysis runs locally, on data
each user downloads.

## Phase 0. Foundations (M)

- `kloppy` as the reading layer for every new source. `socceraction` stays only for the v1 corpora:
  1.5.3 dates from 2024 and blocks Python 3.13. `silly-kicks` claims to replace it; it has one
  maintainer and is eight months old, so adopt it only if its SPADL matches `socceraction` on a
  sample of our matches.
- One frame schema for 360 and tracking: players, team, visible area, `observed` flag.
- Split the environment: `app` (light), `core`, `train`.
- Download the 360 frames for the five complete tournaments that are missing. Their events are
  already local.

**Done when** one loader returns the same schema for StatsBomb 360, IDSSE and SkillCorner, and the
join rate between frames and events is reported per match.

## Phase 1. The opponent report (product, M)

One page per team, in Italian and English, exportable as PDF and CSV:

1. fingerprint against the league, for all 80 teams;
2. signature patterns that survive correction and hold over several clustering seeds, drawn on the pitch, with the matches and minutes to watch;
3. what changes when the team leads, trails or plays away, showing only team-specific effects;
4. key players by role, with similar players in the four leagues;
5. a "what we do not know" box.

- **Player search across leagues**: filters for league, role and minutes; side-by-side comparison;
  estimates shrunk towards the role average when minutes are few (empirical-Bayes
  offsets).
- **Unusual matches**: flags a match in which a team departs from its own habits, with a fixed
  false-alarm rate (calibrated tail probabilities), after adjusting for the opponent.

**Done when** someone without statistical training prepares a match from one page, and a test with
three to five such people is written up, including what they misread.

## Phase 2. A report that cannot invent numbers (M)

A language model writes the opponent report; a checker accepts a sentence only if it cites a row of
the evidence table and every number matches. Otherwise the sentence is replaced by a template.
A second guard blocks causal and advisory wording ("because",
"should press").

**Done when**, on a fixed set of teams, no published sentence contains an unsupported number, and
the share of sentences that fell back to the template is reported.

## Phase 3. Prediction: settle H1, then a stronger baseline (M)

- **H1b (confirmation).** The v1 pooled model, frozen, tested on matches never used for prediction:
  1,211 in leagues, plus 428 in tournaments with the score at 90 minutes. v1 estimated a difference
  of 0.0044 from B1. With the v1 variance, 1,211 matches detect 0.0053 and all 1,639 detect 0.0046,
  so the whole set is needed and power stays close to 80%. It is a transfer to other competitions,
  so a failure means "does not transfer", not "no effect in the original leagues"; both readings are
  declared now.
- **H2b (pass direction).** In v1, direction met its rule by a narrow margin (p = 0.049) on a second
  run over the same 99 matches. Repeat the comparison on the H1b matches, with the interval over
  matches as the only criterion.
- **H4 (baseline).** An in-game model of future goals (Robberechts et al., 2021) with team strength
  computed from earlier matches only, against B1 and B2.
- **H5 (time to next goal).** Competing risks: home goal, away goal, none.
- The app shows a band over the seeds and a calibrated probability (three-class
  temperature scaling).

**Done when** H1b, H2b, H4 and H5 are reported whatever their sign.

## Phase 4. Pass choice on six tournaments (L)

- Extend Module 5 from 64 to 292 matches from complete tournaments. Test on a tournament that was
  never used in training. Men's and women's tournaments are reported separately and pooled.
- **Donor control**: swap the freeze frame with that of a similar pass.
  If the result does not get worse, the model is not using the frame.
- **Intended target.** v1 could only bound the value of 360 data, because a failed pass records the
  interception point. Tracking gives the direction and speed of the ball at the kick, so on IDSSE
  the target can be estimated without the outcome.
- **Creativity**: distance between the chosen and the expected pass, given success. Shown only if
  it is stable between two halves of a player's matches.
- Reference to beat: `un-xPass`. It pins an old PyTorch, so port the model, not the package.

**Done when** completion, choice and value are reported per tournament with the donor control.

## Phase 5. Other relations: the scientific question of v2 (L)

v1 found that everything reproducible about a player in a passing network is their position
(Spearman between reliability and position purity +0.75). The claim to test:

> **H6.** With off-ball relations, a role representation can be reproducible across matches *and*
> less dependent on nominal position than any point on the v1 frontier.

- Heterogeneous graph: `passes to`, `marks`, `covers space for`, `runs with`. Reference
  designs are HGT and HAN, with an ablation by relation. No reusable code exists yet.
- Sample size is the main risk. 7 + 20 matches can test the pipeline and within-match stability, not
  a season. PFF's 64 matches would triple the sample, if the terms allow it.
- **Corner kicks**: recurring set-ups and delivery zones per team, from events in v2.0 and with
  off-ball positions where frames exist.

**Done when** H6 is answered on the v1 frontier plot, with its minimum detectable effect.

## Phase 6. Public release (S)

- Hosted app on the two sources with a clear licence.
- Attribution, logos, licence for the code, model cards, one-command local set-up for the rest.

## Order and dependencies

Phase 0 comes first. Phases 1 and 3 need no new data and can run in parallel. Phase 2 needs 1,
phase 4 needs 0, phase 5 needs 0 and the intended-target work of phase 4. Phase 6 can follow
phase 1 as soon as the app runs on IDSSE and SkillCorner.

First release, **v2.0** = phases 0, 1, 3 and 6. **v2.1** = phases 2 and 4. **v2.2** = phase 5.

## Not planned

- A larger GNN on the same passing graphs: 123 times the parameters moved accuracy by -0.003.
- Suggested counter-tactics: no source records whether a counter-tactic would have worked.
- Another weighting of pass edges: four were tried in v1.
- Player ratings from 27 tracking matches: too few, and they would read as judgements on people.

## Decisions for the owner

1. Who v2.0 is for: a coach, a scout, or a technical reader. The plan assumes a coach.
2. Whether to ask PFF for written terms and StatsBomb about the committed demo bundle.
3. Licence for the code.
4. Language model for phase 2: a local model or an API.
