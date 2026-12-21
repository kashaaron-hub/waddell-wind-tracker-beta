# Wind day views for the two recoverable missing truth days

`2022-04-06` and `2022-07-04` were the only two summer days in six seasons where the
truth was absent and a re-read could actually recover it. Everything else missing is a
sensor blackout. The user sent these 2026-12-20; both days have a full record, 288
observations each.

**Both label BAD, and that was certain before any pixel was read.** The day view's
Summary gives the daily maximum average wind - **6 mph on 2022-07-04, 9 mph on
2022-04-06** - and the good-day rule needs 120 minutes at or above **16.7 mph** between
10:00 and 19:00. A day whose maximum is 9 cannot have a single qualifying minute.

The traces were still extracted rather than asserted, because the truth file stores a
series and not a label, and because the extraction then has a free check against the
printed maximum:

| day | extracted max | Summary Wind HI |
|---|---|---|
| 2022-07-04 | 5.3 mph | 6 mph |
| 2022-04-06 | 8.9 mph | 9 mph |

Both within about 0.7 mph, which is the line-centre convention plus the site's rounding.
Written into `ikitesurf_bluff_2021_2025.json` with `src: dayview-2026-12-20`, resampled
to 288 slots over a 24h span: **1,053 -> 1,055 days.**

**Consequence for `check_tables.py`:** the two days now have truth and no feature row, so
the coverage FAIL goes from 109 to 111. That is correct - they join queue item 7's set
rather than indicating new drift.

**The summer truth record is now complete to the limit of what the source holds.**
