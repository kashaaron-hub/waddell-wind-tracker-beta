# Bluff STATION PRESSURE screenshots (iKitesurf archive)

Sent by the user 2026-12-20, immediately after the direction reader was validated.

**Why these matter.** The model has **no Waddell-local pressure at all.** Every pressure
column in `f9_lag2` is a gradient between inland airports or an offshore buoy; nothing
measures the barometer at the beach itself. These month views are the only record of it
we have, and there is no CSV export.

**Filenames are the month**, e.g. `pressure-2024-05.png` is May 2024. Every name was
verified by OCR of the title printed in the screenshot itself, not by eye: 35 of 35 match.

**Coverage: Mar-Sep for 2021, 2022, 2023, 2024, 2025 and 2026 - 42 months. COMPLETE
across all six seasons the truth files cover.** All 42 names verified by OCR, 42 of 42.

**March 2021 is partial, and that is the station's own record, not a capture problem.**
The month grid is blank from Mar 1 to Mar 11 and the trace begins around Mar 12; the day
view for Feb 28 2021 reports "Total observation count 0" with no pressure row at all.
So the Bluff barometer record starts in mid-March 2021. Any 2021 feature must tolerate
about eleven missing days at the start of the season rather than treat them as zeros.

**Geometry, same as the direction month views** (`training/screenshots/direction/read_month.py`
reads those): 3456x2234, 6 or 5 week rows, 7 day cells per row, each row carrying its own
axis. The axis here is **millibars, not degrees** - the row labels read ...990/1000/1010/
1020/1030... - so a pressure reader must take the scale from the row's own tick labels
rather than assuming a fixed span. Do NOT reuse the direction reader's 0-360 calibration.

**The day view carries the same quantity as daily HI/LO** in its Summary table
(e.g. 2024-05: 1019 mb at 12:28 PM, 1017 mb at 5:53 AM), which is a free cross-check on
any extraction: a correctly read month cell must bracket that day's HI and LO.

**Nothing has been extracted from these yet, and nothing should be read by eye into any
table.** Local pressure is an untested candidate, and the project's rule is that a
candidate is judged by the scoreboard against a column-matched noise floor, not by a
story about why it ought to work. The hypothesis worth testing is a *local* diurnal
pressure signal that the inland-minus-coast gradients cannot see.
