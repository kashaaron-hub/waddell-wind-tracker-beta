"""Generate the per-check figures the page quotes, from all six corrected seasons.

Writes `backend/waddell/check_figures.json`. Every number here used to be hand-written in
`models.py` and `summaries.py` from the 2026 tuning season -- "right 83% of 2026 days",
"good today -> 75% next day", "43% of June days were good in 2026" -- and was still on the
page a season later, after the truth fixes of 2026-12-15 had overtaken it. That is the same
failure as the `backtest_2026_may_aug` string fixed on 2026-12-14, so these go the same way
as `accuracy.json`: generated, never typed.

Usage: python training/check_figures.py --ml /tmp/ml --out backend/waddell/check_figures.json

Sources, all on the `truth` branch under training_tables/: `f9_lag2.pkl` (the 9am table),
`f12.pkl` (the noon table, which carries prev_good) and `F.pkl` (half-hourly station readings
with the Bluff truth beside them).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# The live buoy test is `speed >= 8 kt and direction in 260-335 deg`. The 9am table stores the
# speed and the NW component but not the direction, and the component alone cannot tell a 290 deg
# wind from a 340 deg one. cos(55 deg) is the widest sector the component can express, so the
# figure is for `>= 8 kt with the NW component at least 0.57 of the speed` -- the same test to
# within the few days that sit on the north edge of the sector.
BUOY_MIN_KT = 8.0
BUOY_NW_FRAC = np.cos(np.radians(55))


def _pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x) * 100, 1)


def buoy_nw_rule(f9):
    """How often the 9am buoy-46012 NW test alone calls the day right.

    46012 was offline through 2023-25 (queue item 11), so this covers three seasons, not six.
    The figure says which seasons so the page cannot imply otherwise.
    """
    s = f9[f9["46012_spd"].notna() & f9["46012_nw"].notna() & f9["good"].notna()]
    if len(s) < 100:
        return None
    pred = (s["46012_spd"] >= BUOY_MIN_KT) & (s["46012_nw"] >= BUOY_NW_FRAC * s["46012_spd"])
    good = s["good"] == 1
    return {"right_pct": _pct((pred == good).mean()),
            "good_when_passes_pct": _pct(good[pred].mean()) if pred.any() else None,
            "days": int(len(s)),
            "seasons": sorted(int(y) for y in s["date"].dt.year.unique()),
            "note": "buoy 46012 was offline 2023-25, so this is three seasons"}


def gradient(f9, F):
    """SFO-SAC pressure difference on good and bad days, at the 9am call and at 3pm."""
    at15 = F[F.h == 15.0].assign(grad15=lambda d: d["KSFO_p"] - d["KSAC_p"])[["date", "grad15"]]
    m = f9[["date", "good", "grad"]].merge(at15, on="date", how="inner").dropna(subset=["good"])
    out = {"days": int(len(m))}
    for when, col in (("09", "grad"), ("15", "grad15")):
        for lab, sel in (("good", m["good"] == 1), ("bad", m["good"] == 0)):
            v = m.loc[sel, col].mean()
            out[f"{lab}_{when}_mb"] = None if np.isnan(v) else round(float(v), 1)
    return out


def inversion(f9):
    """Balloon inversion strength at 9am on good and bad days."""
    s = f9.dropna(subset=["inv_9am", "good"])
    out = {"days": int(len(s))}
    for lab, sel in (("good", s["good"] == 1), ("bad", s["good"] == 0)):
        v = s.loc[sel, "inv_9am"].mean()
        out[f"{lab}_f"] = None if np.isnan(v) else round(float(v), 1)
    return out


def hmb_lead(F):
    """How far Half Moon Bay leads the Bluff, as the lag that maximises their correlation."""
    piv = F.pivot_table(index="date", columns="h", values=["KHAF_nw", "truth"])
    hours = sorted({h for _, h in piv.columns})
    best, best_r, n_best = None, -2.0, 0
    for lag in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        xs, ys = [], []
        for h in hours:
            if ("KHAF_nw", h) in piv and ("truth", h + lag) in piv:
                a, b = piv[("KHAF_nw", h)], piv[("truth", h + lag)]
                k = a.notna() & b.notna()
                xs += list(a[k]); ys += list(b[k])
        if len(xs) < 1000:
            continue
        r = float(np.corrcoef(xs, ys)[0, 1])
        if r > best_r:
            best, best_r, n_best = lag, r, len(xs)
    return {"lead_hours": best, "corr": round(best_r, 3), "pairs": n_best}


def season(f12):
    """Good-day rate by month and day-to-day persistence, over all six seasons.

    These are not only display: WWF-NDF-1's chance is built from them, and it was built from
    2026 alone (MONTH_BASE, P_AFTER_GOOD, P_AFTER_BAD).
    """
    d = f12.dropna(subset=["good"])
    by_month = {int(m): {"good_rate": _pct(g["good"].mean()), "days": int(len(g))}
                for m, g in d.groupby(d["date"].dt.month)}
    p = d.dropna(subset=["prev_good"])
    return {"month": by_month,
            "after_good_pct": _pct(p.loc[p["prev_good"] == 1, "good"].mean()),
            "after_bad_pct": _pct(p.loc[p["prev_good"] == 0, "good"].mean()),
            "persistence_days": int(len(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", default="/tmp/ml")
    ap.add_argument("--out", default="backend/waddell/check_figures.json")
    a = ap.parse_args()

    def load(name):
        d = pd.read_pickle(os.path.join(a.ml, name))
        d["date"] = pd.to_datetime(d["date"])
        return d
    f9, f12, F = load("f9_lag2.pkl"), load("f12.pkl"), load("F.pkl")

    out = {"measured_on": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"),
           "seasons": sorted(int(y) for y in f9["date"].dt.year.unique()),
           "note": "Generated by training/check_figures.py from the corrected truth -- "
                   "do not hand-edit. Figures cover all six seasons unless a block says otherwise.",
           "buoy_nw": buoy_nw_rule(f9),
           "gradient": gradient(f9, F),
           "inversion": inversion(f9),
           "hmb_lead": hmb_lead(F),
           "season": season(f12)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
