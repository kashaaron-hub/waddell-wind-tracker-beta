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


## 2021 added 2026-12-20 — the direction archive is complete

`direction-2021-03.png` ... `direction-2021-09.png`, Mar-Sep 2021, names verified by OCR
of the title inside each screenshot. With these, direction covers all six seasons the
truth files cover. The earlier files keep their hash names; `read_month.py` identifies a
month from the title at read time, so renaming them is cosmetic.

**March 2021 is partial and that is the station's record, not the capture:** the grid is
blank Mar 1-11 and the trace begins around Mar 12. The Feb 28 2021 day view reports
"Total observation count 0". The Bluff record starts mid-March 2021.

## CORRECTION, same day: direction really does change during the day

An earlier note here said morning direction instability is the vane spinning at low wind.
That is true of SOME days and it was overstated into a rule. The 2021 day views show the
other kind plainly:

* **2021-08-29** sits at roughly 150-170 degrees (SSE) all morning, then climbs through
  180 and 270 between about 2pm and 4pm and holds near 300 for the evening. Wind HI 12 mph
  at 4:42 PM.
* **2021-08-01** sits near 120 degrees until about 2pm, then rises steadily to about 290
  by 6pm.

These are **ordered, monotonic rotations**, not noise: a southerly or easterly morning
veering to the NW sea breeze, sometimes completing as late as 4pm. The vane-noise case
looks completely different - full-scale spikes between 0 and 360 within minutes, at
1-3 mph.

**So a reader must distinguish two things that both look like "the direction moved":**
1. **Noise** - large excursions at low wind speed. Discard; it carries no information.
2. **A real veer** - a smooth or stepped, largely one-way rotation, often SE/S to NW,
   which is exactly the transition a rider cares about.

**This kills the simple imputation rule.** "Carry the post-onset direction across the
day" would have written 300 degrees over the whole of 2021-08-29, including a morning that
was genuinely 160. Any fill-in must be bounded by the measured veer, and the honest
version of the user's own observation is narrower than first recorded: **direction is
steady once the NW sea breeze is established - not from the moment the wind merely picks
up.**
