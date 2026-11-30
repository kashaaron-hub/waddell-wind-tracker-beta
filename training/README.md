# Training scripts (offline)
Not used by the live tracker; kept so every model can be rebuilt.

Inputs: Bluff truth on the `truth` branch (iKitesurf screenshots read by `screenshots/`), station / buoy / HRRR / fog history on the `data` branch (Export Station Data, HRRR History, Fog History workflows). The scripts were run with these copied to /tmp (`/tmp/dat` = data branch files, `/tmp/truthbr` = truth branch, uploads = screenshots).

- `screenshots/` — pixel reader for iKitesurf month charts (average, gust and lull lines; wide and narrow layouts).
- `summer_model/` — morning (9–12) good-day model and its feature tables (f9b–f12).
- `nowcast/` — live "Now at the Bluff" model → `backend/waddell/nowcast_model.joblib` (build → train2 → small; final fit in the commit message).
- `windows/` — wind-zone timing analysis, zone transition table (`backend/waddell/zone_transitions.json`) and per-call, per-window zone models.
