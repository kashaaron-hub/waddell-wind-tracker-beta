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
