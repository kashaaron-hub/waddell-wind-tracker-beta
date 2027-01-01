The week-ahead forecast behind the Week tab. Results: project doc `week-ahead-2027-01-01.md`.

**Live:** `backend/waddell/week.py` (inputs, download, forecast), `backend/week_ahead.py` (the workflow step), `web/week.js`.
Each day's forecast is logged to `history/week-YYYY-MM.jsonl` on the `status` branch; rows with `filled_in` were made later from the same runs.

**Retrain or test a change:** `train_week.py fit TABLE` scores every season on models that never saw it and prints log loss by day out.
TABLE is `/mnt/project-files/week-ahead/train_table.pkl` (inputs and results, October 2021 on), so no download is needed. `--write` saves the bundle.
Use scikit-learn 1.9.1, as in `backend/requirements.txt`. A change ships only if it beats the printed numbers of the version it replaces.

**New raw forecasts:** `pull.py`, `pull_ec.py` (April to September), `pull_w.py`, `pull_ecw.py` (October to March); need `eccodes`. Set AWS=1 for ECMWF in 2023.

**Research scripts, 2027-01-01** (nothing live imports them; paths at the top of each): `table.py`, `ev.py`, `blend.py`, `attr.py`, `pull_nbm.py`,
`afd.py`, `small.py`, `ret.py`, `drought.py`, `replay.py`, `start_time.py`, and the preview's `preview_data.py`, `preview_tides.mjs`, `wavepull.py`, `pv_wave.py`.
