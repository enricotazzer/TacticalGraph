# Data attribution

## StatsBomb Open Data

Source: <https://github.com/statsbomb/open-data>

StatsBomb's user agreement, as this project reads it: publications using the data must credit
StatsBomb as the source and show the StatsBomb logo; the data may not be redistributed; and it
may not be used commercially. The agreement in that repository is the authority, not this
summary.

## Wyscout public dataset

Pappalardo, L. et al. (2019), "A public data set of spatio-temporal match events in soccer
competitions", *Scientific Data*. Data published on figshare under CC BY 4.0.

## IDSSE tracking data

Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025), "An integrated dataset of spatiotemporal
and event data in elite soccer", *Scientific Data* 12, 195,
<https://doi.org/10.1038/s41597-025-04505-y>. Data on figshare,
<https://doi.org/10.6084/m9.figshare.28196177>, under CC BY 4.0.

## SkillCorner open data

Source: <https://github.com/SkillCorner/opendata>, MIT licence. SkillCorner asks to be credited.

Neither tracking source is stored in the repository. `docs/reports/tracking_audit.json` holds
measures derived from them, with match ids and team names.

## What `demo_data/` contains

`demo_data/` holds tables derived from these sources: passing networks, player and team summaries
per match, model outputs, match results and names. It is not a copy of the raw releases, but it is
not free of their content either.

Samples of event-level data (single possessions, single passes, freeze frames) are **not** in the
repository. `scripts/export_demo_bundle.py` builds them locally and git ignores them; without them
the app hides the views that browse single events.

**Check both licences yourself before deploying this app publicly** or publishing anything
built on it. This file is not legal advice and grants no rights.

This file covers data only. It is not a licence for the project's code.
