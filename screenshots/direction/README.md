# Bluff wind DIRECTION screenshots (iKitesurf archive)

Sent by the user 2026-12-20, the evening the direction route was found.

**Why these exist.** The good/bad label is speed only — `labels_from_truth()` counts minutes
at or above 16.7 mph and never looks at direction — so a day that blew 20 mph from the south is
labelled GOOD and was unrideable. No Bluff direction is stored in any truth file, in any season.

**How to get them.** wx.ikitesurf.com → Bluff → Archive Data → set the chart-variable dropdown
(default "Wind") to **"Wind Direction"** → `View Month`. One screenshot gives a 5x7 grid of day
cells, each a full 0–360 trace. There is no CSV export; the ⋮ menu offers only "Save Archive".

**Resolution matters.** These are 3456x2234 (retina). A month-view day cell is about 283 px wide
for ~288 readings, so the trace is one pixel per reading and extractable. The direction *arrows*
on the ordinary Wind chart are NOT usable — 289 readings in ~790 px, about 2.7 px per arrow.

**Controls already verified by eye, for the reader to reproduce:**
- `2026-07-16` — erratic overnight, then locks flat at ~300–305° from about 08:30 and holds.
  Matches its wind record (2 mph at 08:28, 27 mph at 13:18).
- `2026-07-07` — steady ~300–310° all day. Matches 30 mph HI at 17:37.

**What is still needed:** a reader. Grid detection, axis calibration, 0/360 wrap handling, and
validation against the two controls above before a single label moves. Do NOT read these by eye
into the truth files — the whole point is that a wrong direction would re-score six seasons.

**Priority days** are in `direction_suspect_days.csv` (44 labelled-good days with a wrong-quarter
signal at 9am). The worst three: 2022-09-18, 2026-07-22, 2026-04-11 — the last is on the user's
own list of the model's biggest misses.
