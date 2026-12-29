"""Live Bluff wind estimate for October to March, from past winter Bluff readings.

    git archive origin/data | tar -x -C /tmp/dat
    git archive origin/truth ikitesurf_bluff_winter_2021_2026.json | tar -x -C /tmp/truthbr
    python training/nowcast/build_winter.py [--save]

Why: the April-September estimate reads 2 mph high in winter and misses strong south wind (caught 34% of rideable
half-hours when Half Moon Bay was southerly, against 68% here). Ano Nuevo's own sensor cannot stand in either: at 8 AM it
showed rideable on 1 of the 21 mornings when the Bluff was (training/anonuevo_vs_bluff.py). Every winter is scored by a model
that never saw it, with its red and green lines set inside the other winters.
"""
import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as C
from sklearn.ensemble import HistGradientBoostingRegressor as R

RIDE, ZCUTS, KT = 16.7, (16.7, 19.0, 25.0), 1.15078
P = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0, random_state=0)
LAG = {"46042": 35, "46026": 35, "KHAF": 15, "KMRY": 15}        # minutes a reading takes to arrive
COLS = ["h"] + [f"{s}_{k}" for s in LAG for k in ("spd", "nw", "x", "nw_m60")]
RED_MISS, GREEN_RIGHT = 0.03, 0.85
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend", "waddell", "nowcast_winter.joblib")


def truth(path):
    rows = []
    for d, v in json.load(open(path)).items():
        if not (v or {}).get("mph") or 4 <= int(d[5:7]) <= 9:
            continue
        m = np.array([np.nan if x is None else x for x in v["mph"]], float)
        h = np.arange(len(m)) / len(m) * (v.get("span_h") or 24)
        for k in np.arange(8, 17.01, 0.5):
            s = m[(h >= k - 0.25) & (h < k + 0.25)]
            if np.isfinite(s).any():
                rows.append((pd.Timestamp(d) + pd.Timedelta(hours=k), k, np.nanmean(s)))
    G = pd.DataFrame(rows, columns=["pt", "h", "mph"])
    G["t"] = G.pt.dt.tz_localize("America/Los_Angeles").dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    G["winter"] = np.where(G.pt.dt.month >= 7, G.pt.dt.year, G.pt.dt.year - 1)
    return G.sort_values("t").reset_index(drop=True)


def station(folder, s):
    x = pd.concat([pd.read_csv(f) for f in glob.glob(f"{folder}/20*_{s}.csv")])
    a = s.startswith("K")
    t = pd.to_datetime(x["valid" if a else "observed_at"], utc=True).astype("datetime64[ns, UTC]")
    num = lambda c: pd.to_numeric(x[c], errors="coerce")
    o = pd.DataFrame({"t": t, "s": num("sknt" if a else "speed_kt"), "d": num("drct" if a else "direction_deg")})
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


def cuts(p, r):
    u = np.unique(np.round(p, 3))
    lo = max([c for c in u if (p[r] < c).mean() <= RED_MISS], default=0.0)
    return float(lo), float(next((c for c in u if c >= 0.3 and r[p >= c].mean() >= GREEN_RIGHT), 1.01))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/dat"); ap.add_argument("--truth", default="/tmp/truthbr/ikitesurf_bluff_winter_2021_2026.json")
    ap.add_argument("--save", action="store_true"); a = ap.parse_args()
    F = table(truth(a.truth), a.data)
    y, b = F.winter.values, F.mph.values
    r, z = b >= RIDE, np.array([sum(v >= c for c in ZCUTS) for v in b])
    W, n = sorted(set(y)), len(F)
    ride = lambda tr, te: 1 - C(**P).fit(F.loc[tr, COLS], z[tr]).predict_proba(F.loc[te, COLS])[:, 0]
    jobs = [(i, j) for i in W for j in W]                       # winter j scored without i and j
    out = dict(zip(jobs, joblib.Parallel(n_jobs=4)(joblib.delayed(ride)((y != i) & (y != j), y == j) for i, j in jobs)))
    p, e, red, grn = (np.full(n, np.nan) for _ in range(4))
    for i in W:
        te = y == i; p[te] = out[i, i]
        e[te] = R(**P).fit(F.loc[~te, COLS], b[~te]).predict(F.loc[te, COLS])
        q = np.concatenate([out[i, j] for j in W if j != i]); rr = np.concatenate([r[y == j] for j in W if j != i])
        red[te], grn[te] = cuts(q, rr)
    err, south = np.abs(e - b), (F.KHAF_nw < 0).values & (F.KHAF_spd >= 4).values
    near = np.abs(e - RIDE) <= 2
    ok = (p >= 0.5) == r
    pct = lambda v: round(float(np.mean(v) * 100), 1)
    top = {"half_hours": n, "winters": len(W), "mph_med_err": round(float(np.median(err)), 1), "within5": pct(err <= 5),
           "red_miss": pct(p[r] < red[r]), "red_right": pct(~r[p < red]), "green_right": pct(r[p >= grn]), "decided": pct((p < red) | (p >= grn)),
           "est_rideable_right": pct(r[e >= RIDE]), "est_rideable_caught": pct(e[r] >= RIDE), "mean_err_when_bluff_20plus": round(float((e - b)[b >= 20].mean()), 1),
           "south_med_err": round(float(np.median(err[south])), 1), "south_rideable_caught": pct(e[south & r] >= RIDE)}
    band = [{"band_mph": 2, "share_in_band": pct(near), "in_band_right": pct(ok[near]), "outside_right": pct(ok[~near])}]
    print(json.dumps(top, indent=1), band)
    print({int(i): (round(float(np.median(err[y == i])), 1), pct(e[(y == i) & r] >= RIDE)) for i in W})
    if a.save:
        lo, hi = cuts(p, r)
        joblib.dump({"model": C(**P).fit(F[COLS], z), "mph_model": R(**P).fit(F[COLS], b), "features": COLS, "red_below": lo, "green_from": hi,
                     "trained": f"Bluff October-March 2021-26, {n:,} half-hours, 8:00-17:00", "test": top, "band": band,
                     "test_kind": "held out: each winter predicted by the others, cutoffs nested inside the training winters"}, OUT, compress=3)
        print("saved", os.path.abspath(OUT), lo, hi)


if __name__ == "__main__":
    main()
