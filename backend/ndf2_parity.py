"""Does the LIVE evening path give the model the same inputs it was trained on?

Fetches past days through ndf2.fetch_eve (what the tracker calls) and compares every feature with the
same day built from the data-branch CSV (what training read). Needs network: run in Actions.
    python ndf2_parity.py --csv-dir /tmp/dat --dates 2026-07-15,2025-05-10
"""
import argparse, csv, math
from datetime import date
from waddell import ndf2

ap = argparse.ArgumentParser(); ap.add_argument("--csv-dir", required=True); ap.add_argument("--dates", required=True)
a = ap.parse_args(); bad = 0
for ds in a.dates.split(","):
    d = date.fromisoformat(ds)
    E = {}
    for r in csv.DictReader(open(f"{a.csv_dir}/{d.year}_hrrr.csv")):
        if r["date"] == ds and r["kind"] == "eve":
            E[("eve", r["valid_pt"], r["point"])] = {k: float(r[k]) if r[k] else None for k in ("spd_kt", "dir_deg", "mslp_mb", "t_f")}
    live = ndf2.features(ndf2.fetch_eve(d)[0], d); train = ndf2.features(E, d)
    diff = {k: (live.get(k), train[k]) for k in train if not (live.get(k) == train[k] or (live.get(k) is not None and math.isclose(live[k], train[k], abs_tol=1e-6)))}
    p = ndf2.predict(live); bad += bool(diff)
    print(ds, "features", len(live), "different", len(diff), dict(list(diff.items())[:4]), "|", p["status"], p["chance"], "| from csv", ndf2.predict(train)["chance"])
raise SystemExit(1 if bad else 0)
