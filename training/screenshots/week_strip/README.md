# Week-strip reader for iKitesurf month views (2026-12-15)

**Use this, not `read_month.py`.** Scripts are kept as run (paths point at the run's scratch
folders), in the order below.

## What the month view really is

- **Each row is one continuous week-long chart**, drawn once at a fixed pixel scale. The day
  boxes, white gaps and day-number labels are laid over it and move with the browser window;
  the chart underneath does not. A box is therefore *not* a day.
  - Natural size (browser at 100%): **338.7 px per day**, Sunday 00:00 at about 1.5 px right
    of the first box. The strip is 2341 px wide, so it ends Saturday ~21:50.
  - The strip is drawn at 1.0x, 0.9x, 0.85x or 1.085x depending on window and zoom. If the
    last box is narrower than the others the strip's end is visible and scale = grid width /
    2341. Otherwise fit it against a capture of the same month whose end is visible (`scale.py`).
  - In a narrow window at 1.0x the boxes are 300 px on a 308 px pitch: each box then shows
    about 21 h and drifts 2.2 h per column, so the "Saturday" box is mostly Friday.
- **Rows auto-scale.** Gridlines are every 10 mph or every 20 mph; the labels left of the row
  say which (30/20/10, 40/30/20/10, 50..10, or 40/20, 60/40/20). About 1 row in 7 is 20-mph.
- **Rows shown**: 5 if the 1st falls Sun-Wed, else 6. The first row always starts on the
  Sunday on or before the 1st.
- An empty box is **no data**, not a calm day.
- The selected (yellow) day cannot be read; it is covered by the previous month's view unless
  the 1st is a Sunday.
- Near zero wind the average line hides under the gust/lull lines; take their midpoint.

How P was pinned: the full-day chart below the grid has an exact clock axis. Matching a
Saturday's full-day chart against the strip gives 338.5-339.0; the slope of Bluff-vs-Half
Moon Bay timing across weekday columns is zero at about 338.5.

## Order

1. `scan.py`, `grid.py` — find month views among the screenshots.
2. `ocr2.py` — month title and selected day (tesseract). `readall.month_of` turns them into a month.
3. `rd2.py` — geometry (own row/column finder; `read_month.find_grid` drops the top row on
   some captures) and per-box pixel traces for average, gust, lull.
4. `axis.py` — OCR the row labels; `db.row_step` turns them into 10 or 20.
5. `scale.py` — strip scale per capture.
6. `series.py` — strip coordinates -> 288 five-minute values per day. `merge.py` — median across captures.
7. `gbuild.py new` then `gate.py new` — the station gate (below). `big.py`/`strip.py` are the
   full-day-chart and strip-matching helpers used to pin P.
8. `file_truth.py`, `build_F.py`, `build_T.py` — file into the truth JSON and rebuild the tables.

## The station gate (run before filing, every time)

Leave-one-year-out station estimate of Bluff mph at each half hour (`training/nowcast/build.py`
features), compared with the new reading:

- every month's median ratio must sit in 0.81-1.20;
- flag any day that fits a neighbouring day's stations (+-1, 2, 7 days) at least 5 mph better.

2026-12-15 run: 1,057 days, all 36 months 0.86-1.20, 3 days flagged (2022-05-25, 2025-09-04,
2026-08-27) and each matches an independent reading, so they are real weather the stations
missed. Station error against the new reading is 2.21 mph median, against the previous
stored reading 2.50.

One capture was left out by hand: `Screenshot 2026-12-15 at 11.54.08 AM` is titled September
2026 but disagrees with the three other September 2026 captures on most days.
