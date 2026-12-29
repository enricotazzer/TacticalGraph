# Tracking data: what it can tell a coach

Version 2 starts from positions, not from events. Before building any view for a coach, this
document measures what the open tracking matches contain. The figures come from
[`reports/tracking_audit.json`](reports/tracking_audit.json), written by
`scripts/audit_tracking.py`; the tables are generated from it. The figures in
[Highlights](#highlights) are the exception, as that section says.

## What there is

| Source | Matches | Frames per second | How positions are obtained | Licence |
|---|---|---|---|---|
| IDSSE (Bassek et al. 2025), Bundesliga and 2. Bundesliga | 7 | 25 | optical tracking in the stadium | CC BY 4.0 |
| SkillCorner open data, A-League | 20 | 10 | from the broadcast picture, with estimates for players it does not see | MIT |

27 matches can be read and none is excluded. The description of how positions are obtained comes
from the providers; this project did not measure it. None of these matches comes with video.

## How it was measured

The thresholds below are a choice of this project, fixed before the data were opened. They do not
come from the literature. The percentages are always shown, so that the reader can see how much a
verdict depends on its threshold.

- **In play.** IDSSE: the provider's ball status. SkillCorner: the frames inside a phase of the
  provider's `phases_of_play.csv`, which is derived from events.
- **Present player.** Finite coordinates and, where the source says so, observed rather than
  estimated. IDSSE does not say, so every row counts. The same rule applies to the ball: a ball the
  provider estimated counts as absent.
- **Expected players.** Per team, the median number of outfield rows, observed or estimated, over
  300-second blocks of a period, on the frames with at least one player row. A sending off is
  therefore not missing data, and an empty frame is.
- **Stretch of play and possession.** A stretch is a run of in-play frames within one period.
  Possession is the last known team inside the stretch.

| Analysis | Unit | The unit is usable if |
|---|---|---|
| shape | in-play frame | each team misses at most 2 outfield players |
| distances | in-play frame | each team misses at most 1 outfield player |
| transitions | change of possession | at least 90% of the frames in the next 10 s are usable for shape and have the ball |
| phases | in-play frame | usable for shape, ball present, possession known |

A change of possession counts when the new team keeps the ball for at least 1 s. Its window stops
at the end of the stretch, and a window under 3 s is not counted.

A match is **reliable** for an analysis with at least 80% usable units, **limited** from 50%, and
**excluded** below. It cannot be better than limited if fewer than 95% of the frames are present,
or if more than 1% of the player displacements exceed 12 m/s, measured over 0.2 s between two
present positions of the same player. A source gets the best verdict reached by at least 80% of its
matches.

Choices made where the definitions left room:

- Ball, possession and observed players are measured on the in-play frames; frames present and
  moves over the speed limit on the whole match. Expected players also use the frames out of play.
- The first owner of a stretch is its first known team, without the 1 s minimum.
- A team with no rows at all in a block would be expected to have no players, and so would look
  complete. A new source needs this checked first.

## Results

The verdict of a source without an observed flag says that the data are there, not that they are
precise.

<!-- table:tracking_verdicts -->
| Source | Analysis | Source verdict | Matches reliable / limited / excluded | Median usable share | Range | With estimated positions: median (range) | What the verdict measures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IDSSE | shape | reliable | 7 / 0 / 0 | 100.0% | 100.0% to 100.0% | 100.0% (100.0% to 100.0%) | presence of the data, not its precision (no observed flag) |
| IDSSE | distances | reliable | 7 / 0 / 0 | 100.0% | 100.0% to 100.0% | 100.0% (100.0% to 100.0%) | presence of the data, not its precision (no observed flag) |
| IDSSE | transitions | reliable | 7 / 0 / 0 | 100.0% | 100.0% to 100.0% | 100.0% (100.0% to 100.0%) | presence of the data, not its precision (no observed flag) |
| IDSSE | phases | reliable | 7 / 0 / 0 | 100.0% | 100.0% to 100.0% | 100.0% (100.0% to 100.0%) | presence of the data, not its precision (no observed flag) |
| SkillCorner | shape | excluded | 0 / 1 / 19 | 26.6% | 9.9% to 52.9% | 98.4% (95.8% to 99.7%) | players observed by the provider |
| SkillCorner | distances | excluded | 0 / 0 / 20 | 10.8% | 2.2% to 30.7% | 98.4% (95.8% to 99.7%) | players observed by the provider |
| SkillCorner | transitions | excluded | 0 / 0 / 20 | 3.4% | 0.0% to 26.6% | 98.8% (95.6% to 100.0%) | players observed by the provider |
| SkillCorner | phases | excluded | 0 / 1 / 19 | 25.8% | 9.7% to 51.3% | 98.0% (95.4% to 99.2%) | players observed by the provider |
<!-- /table -->

Each match:

<!-- table:tracking_quality -->
| Source | Match | Teams | Frames present | In play, min | Ball present | Possession known | Moves over the speed limit | Players observed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IDSSE | J03WOH | Fortuna Düsseldorf - SSV Jahn Regensburg | 100.0% | 48.0 | 100.0% | 100.0% | 0.014% | n/a |
| IDSSE | J03WOY | Fortuna Düsseldorf - F.C. Hansa Rostock | 100.0% | 50.9 | 100.0% | 100.0% | 0.011% | n/a |
| IDSSE | J03WPY | Fortuna Düsseldorf - 1. FC Nürnberg | 100.0% | 54.3 | 100.0% | 100.0% | 0.013% | n/a |
| IDSSE | J03WQQ | Fortuna Düsseldorf - FC St. Pauli | 100.0% | 56.2 | 100.0% | 100.0% | 0.013% | n/a |
| IDSSE | J03WR9 | Fortuna Düsseldorf - 1. FC Kaiserslautern | 100.0% | 56.9 | 100.0% | 100.0% | 0.013% | n/a |
| IDSSE | J03WMX | 1. FC Köln - FC Bayern München | 100.0% | 56.9 | 100.0% | 100.0% | 0.000% | n/a |
| IDSSE | J03WN1 | VfL Bochum 1848 - Bayer 04 Leverkusen | 100.0% | 45.6 | 100.0% | 100.0% | 0.000% | n/a |
| SkillCorner | 1874553 | Brisbane FC - Adelaide United | 100.0% | 54.6 | 93.9% | 98.8% | 0.001% | 65.0% |
| SkillCorner | 1886347 | Auckland FC - Newcastle | 100.0% | 53.4 | 93.6% | 99.7% | 0.001% | 66.1% |
| SkillCorner | 1899585 | Auckland FC - Wellington P FC | 100.0% | 49.5 | 89.7% | 98.4% | 0.002% | 62.8% |
| SkillCorner | 1925299 | Brisbane FC - Perth Glory | 100.0% | 59.5 | 92.5% | 98.2% | 0.000% | 62.6% |
| SkillCorner | 1927964 | Western Sydney - Wellington P FC | 100.0% | 61.9 | 93.6% | 99.8% | 0.001% | 67.1% |
| SkillCorner | 1953632 | CC Mariners - Melbourne City | 100.0% | 54.7 | 91.6% | 99.6% | 0.000% | 70.7% |
| SkillCorner | 1959846 | Melbourne V FC - Western United | 100.0% | 49.7 | 95.1% | 99.5% | 0.001% | 64.4% |
| SkillCorner | 1986691 | Western Sydney - Auckland FC | 100.0% | 52.7 | 89.6% | 99.5% | 0.001% | 66.6% |
| SkillCorner | 1996436 | Auckland FC - Macarthur FC | 100.0% | 45.1 | 94.2% | 99.4% | 0.004% | 66.8% |
| SkillCorner | 1996435 | Sydney FC - Adelaide United | 100.0% | 53.6 | 91.9% | 99.0% | 0.000% | 73.3% |
| SkillCorner | 2006229 | Melbourne City - Macarthur FC | 100.0% | 54.3 | 93.9% | 99.3% | 0.002% | 72.1% |
| SkillCorner | 2006363 | Melbourne V FC - CC Mariners | 100.0% | 54.3 | 94.2% | 99.8% | 0.001% | 58.1% |
| SkillCorner | 2007448 | Perth Glory - Brisbane FC | 100.0% | 48.7 | 92.9% | 97.9% | 0.005% | 60.4% |
| SkillCorner | 2007721 | Auckland FC - CC Mariners | 100.0% | 55.7 | 94.1% | 99.9% | 0.000% | 68.9% |
| SkillCorner | 2010085 | Melbourne City - CC Mariners | 100.0% | 54.1 | 94.4% | 99.5% | 0.002% | 59.8% |
| SkillCorner | 2011166 | Wellington P FC - Melbourne V FC | 100.0% | 45.2 | 95.0% | 99.4% | 0.012% | 59.2% |
| SkillCorner | 2013725 | Western United - Sydney FC | 100.0% | 51.9 | 92.3% | 99.6% | 0.005% | 61.7% |
| SkillCorner | 2015213 | Western United - Auckland FC | 100.0% | 50.7 | 92.6% | 99.5% | 0.002% | 61.9% |
| SkillCorner | 2016236 | Western United - Adelaide United | 100.0% | 54.4 | 91.6% | 99.1% | 0.009% | 54.0% |
| SkillCorner | 2017461 | Melbourne V FC - Auckland FC | 100.0% | 47.7 | 92.8% | 99.6% | 0.003% | 58.4% |

Usable share (with estimated positions) and verdict:

| Source | Match | Shape | Distances | Transitions | Phases |
| --- | --- | --- | --- | --- | --- |
| IDSSE | J03WOH | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| IDSSE | J03WOY | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| IDSSE | J03WPY | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| IDSSE | J03WQQ | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| IDSSE | J03WR9 | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| IDSSE | J03WMX | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| IDSSE | J03WN1 | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable | 100.0% (100.0%) reliable |
| SkillCorner | 1874553 | 30.3% (98.2%) excluded | 13.8% (98.2%) excluded | 3.0% (98.8%) excluded | 29.9% (97.5%) excluded |
| SkillCorner | 1886347 | 32.5% (98.3%) excluded | 13.0% (98.3%) excluded | 7.7% (99.4%) excluded | 32.2% (98.0%) excluded |
| SkillCorner | 1899585 | 23.8% (97.3%) excluded | 8.3% (97.3%) excluded | 5.8% (99.4%) excluded | 22.6% (96.5%) excluded |
| SkillCorner | 1925299 | 18.5% (98.2%) excluded | 6.0% (98.2%) excluded | 0.6% (99.4%) excluded | 17.5% (96.9%) excluded |
| SkillCorner | 1927964 | 34.3% (98.6%) excluded | 19.3% (98.6%) excluded | 6.9% (99.4%) excluded | 34.0% (98.5%) excluded |
| SkillCorner | 1953632 | 46.0% (98.1%) excluded | 30.3% (98.1%) excluded | 10.5% (98.7%) excluded | 45.0% (98.0%) excluded |
| SkillCorner | 1959846 | 29.4% (99.0%) excluded | 12.7% (99.0%) excluded | 3.6% (98.8%) excluded | 29.1% (98.6%) excluded |
| SkillCorner | 1986691 | 31.7% (95.8%) excluded | 12.6% (95.8%) excluded | 3.1% (95.6%) excluded | 30.9% (95.4%) excluded |
| SkillCorner | 1996436 | 38.2% (99.7%) excluded | 16.6% (99.7%) excluded | 11.3% (100.0%) excluded | 37.3% (99.2%) excluded |
| SkillCorner | 1996435 | 52.9% (98.3%) limited | 30.7% (98.3%) excluded | 26.6% (99.0%) excluded | 51.3% (98.1%) limited |
| SkillCorner | 2006229 | 47.6% (98.6%) excluded | 26.6% (98.6%) excluded | 13.1% (98.8%) excluded | 47.1% (98.0%) excluded |
| SkillCorner | 2006363 | 15.1% (98.8%) excluded | 4.3% (98.8%) excluded | 1.0% (99.0%) excluded | 15.0% (98.7%) excluded |
| SkillCorner | 2007448 | 20.7% (98.4%) excluded | 7.2% (98.4%) excluded | 4.4% (97.8%) excluded | 20.5% (97.0%) excluded |
| SkillCorner | 2007721 | 40.8% (99.2%) excluded | 23.2% (99.2%) excluded | 11.8% (98.8%) excluded | 40.0% (99.2%) excluded |
| SkillCorner | 2010085 | 14.4% (98.9%) excluded | 5.4% (98.9%) excluded | 0.0% (98.7%) excluded | 13.5% (98.5%) excluded |
| SkillCorner | 2011166 | 14.3% (98.7%) excluded | 2.8% (98.7%) excluded | 0.0% (99.3%) excluded | 14.1% (98.4%) excluded |
| SkillCorner | 2013725 | 22.0% (97.4%) excluded | 8.4% (97.4%) excluded | 0.0% (97.5%) excluded | 21.6% (97.1%) excluded |
| SkillCorner | 2015213 | 22.0% (99.0%) excluded | 8.9% (99.0%) excluded | 1.2% (98.8%) excluded | 21.6% (98.6%) excluded |
| SkillCorner | 2016236 | 9.9% (98.5%) excluded | 2.2% (98.5%) excluded | 0.0% (99.0%) excluded | 9.7% (97.6%) excluded |
| SkillCorner | 2017461 | 16.2% (97.4%) excluded | 5.6% (97.4%) excluded | 1.9% (98.1%) excluded | 15.8% (97.0%) excluded |
<!-- /table -->

In the second table each cell is the usable share, then in brackets the same share with estimated
positions counted as present, then the verdict. The bracketed figure carries no verdict: it tells
scarce data apart from a strict rule.

**Measured.** IDSSE is usable on every unit of every match, and its largest share of moves over the
speed limit is 0.014%. In SkillCorner the provider observes between 54% and 73% of the player rows
in play. The median usable share is 27% for shape, 11% for distances, 3% for transitions and 26% for
phases. With estimated positions the medians are 98% for shape and distances, 99% for transitions
and 98% for phases.

**Inferred.** The low SkillCorner verdicts come from players the provider does not observe, not from
gaps in the files. That follows from the two sets of percentages; it says nothing about how close
the estimated positions are to the truth.

## Framing (SkillCorner)

IDSSE has neither a camera polygon nor an observed flag, so this section has no IDSSE figures. All
measures here use the in-play frames only. The area in view is sampled once a second on a 1 m grid,
limited to the pitch, and its mean ignores the samples without a polygon.

<!-- table:tracking_framing -->
| Match | Pitch in view, mean | Samples without a polygon | Stretches without observed players | Total, s | Longest, s | Share of play | Frames with no player row | Frames with estimates only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1874553 | 26.9% | 180 of 3281 | 50 | 162.4 | 14.3 | 5.0% | 567 | 1057 |
| 1886347 | 28.8% | 176 of 3207 | 41 | 157.1 | 17.6 | 4.9% | 536 | 1035 |
| 1899585 | 28.0% | 193 of 2972 | 43 | 171.4 | 18.6 | 5.8% | 755 | 959 |
| 1925299 | 27.2% | 168 of 3577 | 37 | 148.2 | 20.6 | 4.1% | 601 | 881 |
| 1927964 | 31.9% | 223 of 3720 | 57 | 204.9 | 15.8 | 5.5% | 501 | 1548 |
| 1953632 | 35.2% | 217 of 3283 | 54 | 190.2 | 15.9 | 5.8% | 576 | 1326 |
| 1959846 | 29.4% | 131 of 2977 | 42 | 119.9 | 14.0 | 4.0% | 286 | 913 |
| 1986691 | 29.5% | 293 of 3168 | 46 | 273.9 | 23.6 | 8.7% | 1301 | 1438 |
| 1996436 | 30.1% | 132 of 2707 | 41 | 112.3 | 8.3 | 4.2% | 59 | 1064 |
| 1996435 | 32.3% | 160 of 3217 | 39 | 147.4 | 23.9 | 4.6% | 496 | 978 |
| 2006229 | 34.9% | 168 of 3249 | 43 | 144.3 | 16.2 | 4.4% | 395 | 1048 |
| 2006363 | 25.1% | 176 of 3269 | 49 | 164.4 | 12.8 | 5.0% | 386 | 1258 |
| 2007448 | 28.7% | 184 of 2928 | 40 | 168.7 | 20.6 | 5.8% | 459 | 1228 |
| 2007721 | 32.1% | 144 of 3336 | 40 | 132.8 | 12.5 | 4.0% | 230 | 1098 |
| 2010085 | 27.0% | 135 of 3249 | 37 | 121.0 | 15.9 | 3.7% | 321 | 889 |
| 2011166 | 24.8% | 125 of 2715 | 28 | 102.4 | 22.8 | 3.8% | 320 | 704 |
| 2013725 | 29.5% | 216 of 3115 | 44 | 189.5 | 16.0 | 6.1% | 779 | 1116 |
| 2015213 | 30.1% | 184 of 3041 | 51 | 162.6 | 16.9 | 5.3% | 270 | 1356 |
| 2016236 | 24.5% | 267 of 3268 | 60 | 238.5 | 18.1 | 7.3% | 472 | 1913 |
| 2017461 | 25.5% | 194 of 2859 | 43 | 168.6 | 22.5 | 5.9% | 714 | 972 |

SkillCorner, observed player rows by fixed part of the pitch:

| Channel \ third | left | middle | right |
| --- | --- | --- | --- |
| top | 81.8% (n 618902) | 67.5% (n 1704125) | 80.9% (n 654340) |
| centre | 59.5% (n 2086347) | 57.6% (n 3023056) | 60.1% (n 2138567) |
| bottom | 75.0% (n 729480) | 61.4% (n 1968555) | 74.6% (n 724944) |

SkillCorner, observed player rows by role:

| Role | Own team in possession | Other team in possession |
| --- | --- | --- |
| GK | 16.8% (n 617337) | 19.1% (n 617337) |
| DEF | 62.7% (n 2537665) | 57.6% (n 2569787) |
| MID | 79.6% (n 1504511) | 81.6% (n 1491530) |
| FWD | 64.8% (n 2131194) | 77.2% (n 2112053) |
<!-- /table -->

The parts of the pitch are fixed: left and right are the two ends of the pitch coordinates, top and
bottom the two touchlines. Nothing is mirrored by the direction of attack, so none of them is a
defensive or attacking third, and both teams and both halves are together. A player is placed where
his row puts him, **also when that position is estimated**; a position off the pitch goes to the
nearest part. The table by role leaves out the frames with unknown possession.

**Measured.** The mean area in view per match is between 24.5% and 35.2% of the pitch. Goalkeepers
are observed in 17% of their rows when their team has the ball and in 19% when it does not.

### Stretches without any observed player

A stretch here is at least 1 s of play in which the provider detects no player at all; the ball does
not count, and a stoppage or the end of a period ends it. There are 885 of them in the 20 matches,
3280.5 s in total, 5.2% of the time in play, and the longest lasts 23.9 s. In them 10024 frames have
no player row and 22781 have only estimated rows.

**Measured:** the provider detects no player. **Inferred:** probably because the broadcast was not
showing the pitch, for instance during a replay or a close-up. The cause cannot be shown without
the video. "In play" on SkillCorner is derived from events and can include dead ball, so some of
this time may not be play at all. These frames count as not usable in the shares that carry a
verdict. In the bracketed shares, those with only estimated rows count the estimates as present.

## Demo matches

A demo shows one team over several matches of one source. For each team with at least 3 matches in
a source, the table proposes 4 of them (or 3): first those with more reliable verdicts, then the
higher mean of the four usable shares, then the match id. The choice is the project owner's.

<!-- table:tracking_demos -->
| Source | Team | Matches available | Proposed matches | Reliable verdicts | Mean usable share |
| --- | --- | --- | --- | --- | --- |
| IDSSE | Fortuna Düsseldorf | 5 | J03WOH (home, SSV Jahn Regensburg); J03WOY (home, F.C. Hansa Rostock); J03WPY (home, 1. FC Nürnberg); J03WQQ (home, FC St. Pauli) | 16 of 16 | 100.0% |
| SkillCorner | Melbourne City | 3 | 2006229 (home, Macarthur FC); 1953632 (away, CC Mariners); 2010085 (home, CC Mariners) | 0 of 12 | 25.0% |
| SkillCorner | Auckland FC | 7 | 2007721 (home, CC Mariners); 1996436 (home, Macarthur FC); 1886347 (home, Newcastle); 1986691 (away, Western Sydney) | 0 of 16 | 23.9% |
| SkillCorner | Adelaide United | 3 | 1996435 (away, Sydney FC); 1874553 (away, Brisbane FC); 2016236 (away, Western United) | 0 of 12 | 21.7% |
| SkillCorner | CC Mariners | 4 | 1953632 (home, Melbourne City); 2007721 (away, Auckland FC); 2006363 (away, Melbourne V FC); 2010085 (away, Melbourne City) | 0 of 16 | 19.8% |
| SkillCorner | Wellington P FC | 3 | 1927964 (away, Western Sydney); 1899585 (away, Auckland FC); 2011166 (home, Melbourne V FC) | 0 of 12 | 15.5% |
| SkillCorner | Brisbane FC | 3 | 1874553 (home, Adelaide United); 2007448 (away, Perth Glory); 1925299 (home, Perth Glory) | 0 of 12 | 14.4% |
| SkillCorner | Western United | 4 | 1959846 (away, Melbourne V FC); 2015213 (home, Auckland FC); 2013725 (home, Sydney FC); 2016236 (home, Adelaide United) | 0 of 16 | 12.6% |
| SkillCorner | Melbourne V FC | 4 | 1959846 (home, Western United); 2017461 (home, Auckland FC); 2006363 (home, CC Mariners); 2011166 (away, Wellington P FC) | 0 of 16 | 11.3% |
<!-- /table -->

Fortuna Düsseldorf is the only IDSSE candidate. All its matches have the same verdicts and shares,
so the four proposed are simply the first by match id: these measures do not tell its matches apart. No SkillCorner match
has a reliable verdict, so the SkillCorner proposals rest on the mean usable share alone.

## What a coach can and cannot read

These are conclusions drawn from the measures above, not measures themselves.

| Source | Can read | Cannot read |
|---|---|---|
| IDSSE | where the players and the ball are during play; the data needed for shape, distances between lines, transitions and phases | how precise a single position is: there is no quality flag per player. Anything about another team over several matches: only one team repeats |
| SkillCorner | where the observed players are | from observed players, on most of the time in play: the shape of a whole team (19 of the 20 matches) and the distances between its lines (all 20). Where the unobserved players are, goalkeepers above all |

The provider's phases of play were not evaluated here, so the table does not say whether they can be
read.

Using SkillCorner's estimated positions would raise the usable shares, but it would show a coach a
model's guess as if it were seen. Any view that uses them has to mark them.

## Highlights

The local viewer lists the actions of a match around its shots, goals and set pieces. The figures of
this section do not come from the audit JSON: they were counted on the 27 matches with
`tracking/events.py` and `tracking/highlights.py`, and no script writes them to a report.

**Where the events come from.** IDSSE: the DFL event file, which has `xG` for each shot.
SkillCorner: shots are the possessions that end with one; goals come from the interruption after a
possession and from the phases of play that lead to a goal; corners, free kicks and penalties are
rebuilt from the interruptions and placed at the start of the phase that restarts play.

**How an action is formed.** A shot or a goal starts when the team won the ball, between 5 and 20 s
before it (10 s before when the team does not have the ball at that instant or it is out of play),
and ends 5 s after. A corner, a free kick or a penalty starts 2 s before the kick and ends 2 s after
the possession, between 8 and 20 s after the kick. A possession goes on through a loss shorter than
3 s inside one stretch of play: an opposing possession that short, or frames that give the ball to
neither team, do not interrupt it. A free kick is listed if it is taken within 35 m of the goal, or
if the same team shoots within 10 s. A corner, a free kick or a penalty taken less than 3 s before
the last frame of the period is left out, unless the same team shoots or scores from that instant
on. Overlapping actions of one team become one, up to 40 s. These seconds and metres are choices of
this project: no source sets them. The percentage of an action is the share of its in-play frames
usable for distances.

**What was measured.**

- IDSSE: all 19 goals are listed. 9 of 208 actions have an approximate time, and one of them has no
  frame in play, so it has no usable share.
- SkillCorner: 64 of 66 goals are listed. The other two cannot be derived from the files.
- SkillCorner: **370 of 658 actions have a usable share of 0%** (IDSSE: 0 of 208).
- SkillCorner corners: in 33 of 186 the ball is not within 6 m of a corner flag at any time within
  3 s of the listed instant.
- SkillCorner: the first possession after the kick belongs to the opponent in 31 of 186 corners and
  in 23 of the 94 listed free kicks. The team taking it has no possession at all within 8 s in 13
  corners and 24 free kicks.
- SkillCorner: for 59 set pieces, counted before the free kick filter (50 free kicks, 8 corners,
  1 penalty), the phase taken as the restart starts more than 60 s after the possession that was
  interrupted.

**What is inferred.** The times of some SkillCorner corners and free kicks are probably wrong. The
counts above do not prove it for any single one: the ball is often estimated or missing, a set piece
can be lost at once, and a long gap can be a real stoppage. No time could be checked, because there
is no video.

**Limits.** Approximate times are marked in the viewer for IDSSE; a rebuilt SkillCorner time is not
marked, whatever its doubt. SkillCorner can miss penalties and goals. Only IDSSE has `xG`. There is
no video of any action.

## Limits

- 27 matches are not a championship: nothing here compares a team with a league.
- IDSSE has no quality flag per player.
- The precision of the positions SkillCorner estimates cannot be measured without a reference.
- There is no video for these matches.
- Fortuna Düsseldorf plays at home in all its matches here.
- The speed check only counts moves over 12 m/s: it does not find small position errors.

## Reproduce

See [REPRODUCE.md](REPRODUCE.md). Attribution of the two sources is in
[ATTRIBUTION.md](../ATTRIBUTION.md).
