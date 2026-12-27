# Version 1: results

This document states what version 1 supports, what the final review changed, and what remains
uncertain. The tables are written by `scripts/render_tables.py` from the committed reports; a test
fails if they differ.

## What the final review corrected

The review of December 2026 reread the code against the data. All 370 tests passed, and the
following errors were still there.

| Error | Effect | What changed |
|---|---|---|
| A possession chain kept the opponent's touches, in mirrored coordinates. 45% of the chains used were affected | Distorted chain shape and position | Chains contain only the team in possession |
| Tests in the playbook treated chains as independent, although chains of one match resemble each other | Too many claims | Variance is grouped by team and match |
| Claims such as "at home they use this more" were compared with the same team away, but every team changes at home | A league-wide effect was read as a team habit | A second test compares the change with the rest of the league |
| A failed pass "ends" where it was intercepted | The completion model could see part of the outcome | Results are given as a lower and an upper bound |
| The value of the players' own choices used almost no weight when the choice was unknown | The human baseline looked twice as good as it was | All policies are compared on the same decisions |
| Recent form was ordered by matchweek, so a postponed match revealed a later result | Affected only B2 | Ordered by kick-off date |
| Goals in first-half stoppage time were missing at half-time, and one window mixed both halves | Out-of-date score at two checkpoints | A match clock that keeps each half separate |
| Penalty shoot-outs counted as shots and goals | Tournament rates in the league baseline | Excluded |
| Team centralisation was divided by half of its true maximum | Values above 1 were possible | Corrected; standardised comparisons do not change |

Smaller fixes: conflicting first names no longer match across providers (3 of 244 pairs removed);
rebuilding one provider no longer deletes the other's team names; an incomplete download now fails;
a control run can no longer overwrite a real report.

Checked and left as it was: shuffling the order of training graphs between epochs did not help
(three seeds, test accuracy 0.878 without and 0.874 with shuffling).

## Team playbook

1,517 matches, 80 teams, eight kinds of possession. "Survive correction" means a false-discovery
rate of 5% over all 5,760 declared comparisons. The last row is a second test, added after the first
results were known.

<!-- table:playbook -->
| Kind of claim | Survive correction | Shuffled teams, mean | Shuffled teams, max | Verdict |
| --- | --- | --- | --- | --- |
| Signature: uses a pattern more or less than other teams | 148 | 2.1 | 5 | supported |
| Success: reaches a shot more or less often | 29 | 17.1 | 26 | supported |
| Condition: changes with score, venue or substitutions | 85 | 13.7 | 30 | supported |
| Condition, beyond the league-wide effect | 0 | 0.2 | 3 | not supported |
<!-- /table -->

- **Signatures are solid.** Teams differ in the kinds of possession they use, far beyond what
  shuffled names produce.
- **Success rates are fragile.** The count is close to the shuffled maximum, and it moves between 11
  and 47 when the clustering starts from another random seed. Do not use a single claim of this kind.
- **Reactions to score, venue and substitutions are common to the league.** None is shown to be
  specific to a team. This is not for lack of sensitivity to large effects: a change of 12 points
  added to one team on purpose was detected.

The clustering seed also moves the other counts: signatures between 121 and 152, claims about
conditions between 60 and 85, team-specific claims between 0 and 1 (six seeds).

## Tactical patterns

Premier League 2015/16, k = 8, test matches only.

<!-- table:patterns -->
| Representation | Shot rate, best cluster | Shot rate, all chains | Lift | Chains in the cluster |
| --- | --- | --- | --- | --- |
| Hand-made features | 77.7% | 16.0% | 4.86 | 193 |
| GRU encoder | 58.6% | 16.0% | 3.66 | 509 |
<!-- /table -->

With eight clusters or fewer the hand-made features find the most dangerous group better than the
learned encoder. With ten or twelve the encoder is ahead (lift 5.6 and 5.7 against 4.9). Before the
chains were corrected the encoder lost at every size. Eight clusters had been fixed earlier, so the
main table keeps that value.

Part of the lift is built in: the shot is itself an
action of the chain. When the features stop before the shot, the best cluster still reaches a shot
in about 73 to 75% of cases against 13%, but the second and third clusters lose most of their
advantage.

## Result prediction

Log-loss over 16 moments of each match. Intervals and significance resample whole matches.

<!-- table:prediction -->
| Log-loss, lower is better | Premier League (10 seeds) | Serie A, across seasons (3 seeds) | Serie A, within season (3 seeds) |
| --- | --- | --- | --- |
| Class frequencies | 1.0913 | 1.0758 | 1.0268 |
| B0: score and minutes left | 0.7969 | 0.7485 | 0.7099 |
| B1: B0 + shots, passes, xT | 0.7916 | 0.7060 | 0.7275 |
| B2: B1 + form and network (boosting) | 0.7760 | 0.7649 | 0.7197 |
| GNN + Transformer, starting from B1 | 0.8054 ± 0.0273 | 0.7340 ± 0.0115 | 0.7495 ± 0.0264 |
| GNN minus B1 | +0.0138, significant in 0 of 10 seeds | +0.0280, significant in 2 of 3 seeds | +0.0219, significant in 0 of 3 seeds |
<!-- /table -->

- **The graph model does not beat B1 on any split.** Trained on one Serie A season and tested on
  another from a different provider, it is worse, significantly so in 2 of 3 seeds.
- **No model is significantly better than B1.** B2 has the lowest loss in the Premier League
  (difference from B1 -0.016, interval -0.115 to +0.069) but is significantly worse across seasons
  (+0.059, interval +0.031 to +0.086).
- **Pass direction** as an extra input lowered the loss of the graph model in 9 of 10 seeds, by 0.021
  on average (p = 0.065). The rule fixed in advance asked for p below 0.05, so pass volume stays the
  default.
- One league has 50 test matches. The interval of a single loss is about 0.3 wide, which is why the
  four leagues were combined.

### Four leagues together

<!-- table:pool -->
| Training data | Test matches | Class frequencies | B1 | B2 | GNN | GNN minus B1 | Significant seeds | Smallest detectable difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Four leagues, pass volume | 199 | 1.0480 | 0.7209 | 0.7001 | 0.7165 | -0.0044 [-0.0144, +0.0044] | 1 of 10 | 0.0131 |
| La Liga and Ligue 1, pass volume | 99 | 1.0387 | 0.6958 | 0.7030 | 0.7005 | +0.0047 [-0.0060, +0.0151] | 1 of 10 | 0.0155 |
| La Liga and Ligue 1, volume and direction | 99 | 1.0387 | 0.6958 | 0.7030 | 0.6935 | -0.0023 [-0.0107, +0.0054] | 0 of 10 | 0.0116 |
| Control: shuffled results | 199 | 1.0533 | 1.0704 | 1.0627 | 1.0738 | +0.0034 [-0.0099, +0.0157] | 0 of 2 | 0.0187 |
<!-- /table -->

1,517 matches, ten seeds per row (two for the control). Hypotheses and rules were written before any
pooled result existed.

- **H1, does the graph beat B1 with more data? Not shown.** The difference is -0.0044 and its
  interval includes zero. The test could only have detected 0.013 or more, so a small advantage is
  not excluded.
- **H2, does pass direction help the graph model? The rule is met, narrowly.** The loss falls by
  0.0070 and improves in 7 of 10 seeds, p = 0.049. Two cautions. The experiment was run twice on the
  same 99 matches, and the first run, before the match clock was corrected, gave p = 0.084. The p-value
  compares seeds; resampling matches instead gives an interval that includes zero (-0.0160 to
  +0.0009). Even with direction, the graph model is not significantly better than B1. Treat it as a
  candidate for version 2 and not as a confirmed result.
- **The simple model with recent form (B2) has the lowest loss on the four leagues**, 0.700, but it is
  not significantly better than B1 (-0.021, interval -0.046 to +0.002) or than the graph model. On La
  Liga and Ligue 1 alone it loses that lead.
- **The control behaves as it should.** With shuffled results the graph model is worse than class
  frequencies (1.074 against 1.053).

## Passes with 360 data

World Cup 2022, 64 matches.

<!-- table:completion -->
| Gain from 360 data (log-loss) | Lower bound: before the pass only | Upper bound: with the recorded end point |
| --- | --- | --- |
| Group stage | -0.0086 [-0.0114, -0.0056], AUC 0.624 | -0.0572 [-0.0639, -0.0492], AUC 0.886 |
| Knock-out stage | -0.0081 [-0.0106, -0.0060], AUC 0.631 | -0.0508 [-0.0545, -0.0477], AUC 0.895 |
<!-- /table -->

The lower bound uses only what exists before the pass, so it ignores the target the passer has in
mind. The upper bound uses the recorded end point, which for a failed pass is where the ball was
stopped: an opponent is within one metre of it in 5.7% of failed passes and 0.35% of completed ones.
The gain is significant at both ends, so 360 data does help; its size is not known.

<!-- table:policy -->
| Policy | Same choice as the player, group | Value x1000, group | Same choice, knock-out | Value x1000, knock-out |
| --- | --- | --- | --- | --- |
| Nearest team-mate | 44.6% | -1.75 | 46.8% | -1.63 |
| Most advanced team-mate | 23.9% | -1.97 | 24.3% | -1.90 |
| What players did | 100.0% | -1.20 | 100.0% | -1.18 |
| Uniform choice | 32.3% | -1.54 | 32.2% | -1.53 |
| Highest estimated value | 37.3% | -0.34 | 36.7% | -0.72 |
| Model, events only | 47.5% | -1.63 | 48.1% | -1.62 |
| Model, 360 data only | 54.8% | -1.22 | 52.7% | -1.24 |
| Model, events and 360 data | 61.4% | -1.16 | 61.3% | -1.19 |
<!-- /table -->

A model that sees the 360 frame picks the same team-mate as the player far more often than any
simple rule. The option with the highest estimated value does not describe how people pass. The
value columns depend on our own value model and on decisions whose chosen option could be
identified (54% in the group stage), so they rank policies and do not measure goals.

## Player roles and team fingerprint

The conclusions did not change in the review. Removing the wrongly matched players leaves 236 of 239
for the cross-season check and raises the similarity of the true matches slightly (from 0.80 to 0.82
for the main embedding, seed 0). Full analysis: [MODULE2_TEAM_ROLES.md](MODULE2_TEAM_ROLES.md).

- A graph embedding of passes describes position well. Pass direction adds about 2.6 points of
  accuracy over pitch position; pass volume adds about 1.
- The learned roles match the four basic positions 87% of the time. Among 25 representations, the
  more reproducible one is, the more it follows position (Spearman +0.75).
- No measure of a player's importance in the network predicts how differently the team plays without
  them.

## League baseline

23 competition-seasons, 3,220 matches. Four men's leagues share one complete season, so trends over
time cannot be measured for men's football. Three of eleven metrics can be compared across the four
leagues. Leaving out
shoot-outs moves the shot figures of the tournaments (Copa América 2024: 12.3 to 11.7 shots per team and
match) and not those of the leagues. Details: [MODULE0_LEAGUE_BASELINE.md](MODULE0_LEAGUE_BASELINE.md).

## Withdrawn claims

- "290 tactical claims survive correction": the count relied on mixed chains and on tests that were
  too optimistic.
- "Teams change their patterns with score, venue or substitutions" as a statement about individual
  teams.
- "360 data improves completion by 0.057 in log-loss": this is an upper bound.
- "The hand-made features beat the encoder at every number of clusters": true up to eight, not above.
- "The graph model is the best on the main corpus": withdrawn earlier and confirmed here.

## Limits

- One season per men's league. Nothing here is about current teams.
- Event data says where the ball went, not what the other 20 players did.
- No human has yet reviewed the pattern sheets, so the pattern names are descriptions and not expert
  judgements.
- `shot_involvement`, an experimental player metric, counts a defender who touches the ball during an
  opponent's shot. This is by definition, not an error, but it is not a measure of attack.
- StatsBomb's terms do not allow redistribution of data or commercial use:
  [ATTRIBUTION.md](../ATTRIBUTION.md).
