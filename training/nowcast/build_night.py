"""Live Bluff wind estimate for the hours the day models do not cover: before 8 AM (10 AM in season) and after sunset.

    git archive origin/data | tar -x -C /tmp/dat
    git archive origin/truth ikitesurf_bluff_2021_2025.json ikitesurf_bluff_2026.json ikitesurf_bluff_winter_2021_2026.json | tar -x -C /tmp/truthbr
    python training/nowcast/build_night.py [--save]

One model per half of the year, trained on all 24 hours. Used at night, the April-September day model reads 2 mph high.
Every year is scored by a model that never saw it. Speed only: no rideable call is made at night.
"""
import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as R

KT = 1.15078
LAG = {"46042": 35, "46026": 35, "KHAF": 15, "KMRY": 15, "KSFO": 15, "KOAK": 15, "KSQL": 15}     # minutes a reading takes to arrive
COLS = ["h"] + [f"{s}_{k}" for s in LAG for k in (("spd", "nw", "x", "nw_m60") if s in ("46042", "46026", "KHAF", "KMRY") else ("spd", "nw", "x"))]
DAY = {"winter": (8, 17), "season": (10, 19.5)}
P = {"winter": dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0, random_state=0),
     "season": dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend", "waddell", "nowcast_night.joblib")


def truth(folder):
    T, summer = {}, lambda d: 4 <= int(d[5:7]) <= 9
    for f, want in (("2021_2025", True), ("2026", True), ("winter_2021_2026", False)):
        T.update({d: v for d, v in json.load(open(f"{folder}/ikitesurf_bluff_{f}.json")).items() if summer(d) == want})
    rows = []
    for d, v in T.items():
        if not (v or {}).get("mph"):
            continue
        m = np.array([np.nan if x is None else x for x in v["mph"]], float)
        h = np.arange(len(m)) / len(m) * (v.get("span_h") or 24)
        for k in np.arange(0, 24, 0.5):
            s = m[(h >= k - 0.25) & (h < k + 0.25)]
            if np.isfinite(s).any():
                rows.append((d, k, np.nanmean(s)))
    G = pd.DataFrame(rows, columns=["date", "h", "mph"])
    day = pd.to_datetime(G.date)
    G["t"] = (day + pd.to_timedelta(G.h, "h")).dt.tz_localize("America/Los_Angeles", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    G["half"] = np.where(day.dt.month.between(4, 9), "season", "winter")
    G["year"] = np.where((G.half == "winter") & (day.dt.month < 7), day.dt.year - 1, day.dt.year)      # a winter is named for its autumn
    return G.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)


def station(folder, s):
    a = s.startswith("K")
    x = pd.concat([pd.read_csv(f) for f in glob.glob(f"{folder}/20*_{s}.csv")])
    num = lambda c: pd.to_numeric(x[c], errors="coerce")
    o = pd.DataFrame({"t": pd.to_datetime(x["valid" if a else "observed_at"], utc=True).astype("datetime64[ns, UTC]"),
                      "s": num("sknt" if a else "speed_kt"), "d": num("drct" if a else "direction_deg")})
    return o.dropna(subset=["s"]).sort_values("t").drop_duplicates("t")


def table(G, folder):
    F = G.copy()
    for s, lag in LAG.items():
        x = station(folder, s)
        for back, suf in ((0, ""), (60, "_m60")):
            q = pd.DataFrame({"t": F.t - pd.Timedelta(minutes=lag + back), "i": F.index}).sort_values("t")
            j = pd.merge_asof(q, x, on="t", tolerance=pd.Timedelta("70min")).sort_values("i")
            r = np.radians(j.d.values - 315)
            F[f"{s}_nw{suf}"] = j.s.values * np.cos(r)
            if not back:
                F[f"{s}_spd"], F[f"{s}_x"] = j.s.values, j.s.values * np.sin(r)
    return F[F.KHAF_spd.notna()].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/dat"); ap.add_argument("--truth", default="/tmp/truthbr"); ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    F, out = table(truth(a.truth), a.data), {}
    for half, (lo, hi) in DAY.items():
        q = F[F.half == half]
        fit = lambda tr: R(**P[half]).fit(tr[COLS], tr.mph)
        one = lambda y: pd.Series(fit(q[q.year != y]).predict(q.loc[q.year == y, COLS]).clip(0), q.index[q.year == y])
        e = pd.concat(joblib.Parallel(n_jobs=4)(joblib.delayed(one)(y) for y in sorted(q.year.unique()))).reindex(q.index)
        n = (q.h < lo) | (q.h > hi); b, e = q.mph[n], e[n]; err, windy = (e - b).abs(), b >= 10
        t = {"half_hours": int(n.sum()), "years": int(q.year.nunique()), "mph_med_err": round(float(err.median()), 1), "within5": round(float((err <= 5).mean() * 100)),
             "windy_half_hours": int(windy.sum()), "windy_med_err": round(float(err[windy].median()), 1), "windy_within5": round(float((err[windy] <= 5).mean() * 100)),
             "windy_bias": round(float((e - b)[windy].mean()), 1)}
        print(half, t)
        out[half] = {"mph_model": fit(q), "features": COLS, "test": t, "test_kind": "held out: each year predicted by the others", "trained": f"Bluff, all hours, {len(q):,} half-hours"}
    if a.save:
        joblib.dump(out, OUT, compress=3); print("saved", os.path.getsize(OUT))


if __name__ == "__main__":
    main()
