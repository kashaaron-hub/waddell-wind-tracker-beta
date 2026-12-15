# Training tables

- `f9b.pkl` — 9am table built from the **nowcast** HRRR run (optimistic: that run is not
  published in time for a 9am call). Used for feature screening only.
- `f9_lag2.pkl` — the same table built from the **lag2** HRRR run, i.e. the data actually
  available at the 9am call. **This is the table the shipped model trains on**
  (`training/summer_model/train_shadow.py --table f9_lag2.pkl`), so judge candidate features
  here, not on f9b. Added 2026-12-13, having been rebuilt and lost twice.
- `f10/f11/f12.pkl` — the 10:00, 11:00 and 12:30 window tables.
- `F.pkl`, `T.pkl` — hourly truth and window targets.

Rebuilding f9_lag2.pkl: `python training/summer_model/shared_build.py --out f9_lag2.pkl --hrrr-tag lag2`
then copy `marine_layer_ft` and `inv_9am` across from f9b.pkl by date. That patch step is
needed because the Oakland balloon history is **not in this repo and not reachable from the
workspace** — no export workflow writes it. Until one does, f9_lag2.pkl cannot be rebuilt
from scratch, which is why it is stored here.

## 2026-12-15 — rebuilt on corrected truth

- **`good` relabelled from the truth files** in f9b, f9_lag2, f10, f11, f12 (Apr–Sep rows). 55 of 975 summer
  rows had a stale label: `shared_build.py` copies `good` from `f9b.pkl` ("truth labels as used so far"), so
  the truth fixes of 2026-12-02/11/12 reached the JSON but never these tables. Changed days: 2022-09 (5),
  2024-04 (9), 2024-08 (13), 2024-09 (14), 2026-04 (6), eight others. **After any truth fix, relabel.**
- `F.pkl` and `T.pkl` rebuilt from the truth files: 975 → 1,081 days. `T.pkl` gains
  `{window}_gust`, `{window}_lull`, `{window}_spread`.
- `S.pkl` (new) — half-hourly `avg`, `gust`, `lull`, `spread`, keyed like F.pkl by `date`,`h`. Kept out of
  `F.pkl` on purpose: the window scoreboard takes every F column except date/h/t/truth/year as a feature,
  so truth-derived columns there would leak.
- 109 summer days have truth but no row in the f9–f12 tables (features never built for them).
