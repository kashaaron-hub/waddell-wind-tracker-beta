"""Does the MBARI OA2 buoy, 1.5 miles off Ano Nuevo, improve the LIVE Bluff estimate? (queue item 25, 2026-12-29)

NOWCAST ONLY. OA2 is blank in 2023, 2024 and nearly all of 2025, so it must never enter the 9am table.
Scored on 2021, 2022 and 2026, each season held out. Two ways of training: on the other two OA2 seasons, and on all
five other seasons (OA2 blank where it is blank, which is how it would ship). Compared with random columns blank in
the same seasons, and with days (not half-hours) resampled, because half-hours in one day are not independent.

    python training/nowcast/build.py                       # /tmp/nc/F.pkl
    python training/nowcast/oa2_test.py --oa2 /tmp/oa2     # folder with <year>_oa2.csv from the data branch
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_nowcast import C, P, R, RIDE, auc, thresholds, zone  # noqa: E402

YEARS = (2021, 2022, 2026)
PC = {**P, "max_iter": 200}


def load(folder):
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/*_oa2.csv"))])
    x["t"] = pd.to_datetime(x.observed_at, utc=True); x["spd"] = pd.to_numeric(x.speed_ms, errors="coerce") * 1.943844
    x["dir"] = pd.to_numeric(x.direction_deg, errors="coerce")
    x = x.dropna(subset=["spd", "dir"]).sort_values("t").drop_duplicates("t")
    x["nw"] = x.spd * np.cos(np.radians(x.dir - 315)); x["x"] = x.spd * np.sin(np.radians(x.dir - 315)); return x[["t", "spd", "dir", "nw", "x"]]


def attach(F, o, lag):
    """The latest OA2 report at least `lag` minutes old and at most 90 minutes older than that, plus the one an hour before."""
    F = F.copy()
    for back, s in ((0, ""), (60, "_m60")):
        q = pd.DataFrame({"t": F.t - pd.Timedelta(minutes=lag + back), "i": np.arange(len(F))}).sort_values("t")
        q["t"] = q.t.astype("datetime64[ns, UTC]"); oo = o.assign(t=o.t.astype("datetime64[ns, UTC]"))
        j = pd.merge_asof(q, oo, on="t", direction="backward", tolerance=pd.Timedelta(minutes=90)).sort_values("i")
        for c in (("spd", "nw", "x") if not back else ("nw",)): F[f"OA2_{c}{s}"] = j[c].values
    return F


def oof(F, cols, how):
    p, e, y = np.full(len(F), np.nan), np.full(len(F), np.nan), F.year.values; red, grn = p.copy(), p.copy()
    fit = lambda tr: (C(**PC).fit(F.loc[tr, cols], F.loc[tr, "z"]), R(**PC).fit(F.loc[tr, cols], F.loc[tr, "truth"]))
    for Y in YEARS:
        tr = (y != Y) & (np.isin(y, YEARS) if how == "three" else True); te = y == Y; c, r = fit(tr)
        p[te] = 1 - c.predict_proba(F.loc[te, cols])[:, 0]; e[te] = r.predict(F.loc[te, cols]); ip = np.full(len(F), np.nan)
        for Z in np.unique(y[tr]):
            a = tr & (y != Z); b = y == Z; ip[b] = 1 - C(**PC).fit(F.loc[a, cols], F.loc[a, "z"]).predict_proba(F.loc[b, cols])[:, 0]
        red[te], grn[te] = thresholds(ip[tr], F.ride.values[tr].astype(bool))
    return p, e, red, grn


def figs(F, o, m):
    p, e, r, g = (x[m] for x in o); T = F.truth.values[m]; y = T >= RIDE
    return dict(auc=auc(p, y), err=np.median(np.abs(e - T)), mae=np.abs(e - T).mean(), red_miss=100 * (p[y] < r[y]).mean(), green_right=100 * y[p >= g].mean(), decided=100 * ((p < r) | (p >= g)).mean(), right=100 * ((p >= .5) == y).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--F", default="/tmp/nc/F.pkl"); ap.add_argument("--oa2", default="/tmp/oa2"); ap.add_argument("--seeds", type=int, default=6); a = ap.parse_args()
    import joblib
    F = pd.read_pickle(a.F).sort_values(["date", "h"]).reset_index(drop=True); o = load(a.oa2)
    for s in ("46042", "KHAF", "46026"):
        F[f"{s}_nwmax"] = F.groupby("date")[f"{s}_nw"].cummax(); F[f"{s}_nwmean"] = F.groupby("date")[f"{s}_nw"].transform(lambda x: x.expanding().mean())
    F["ride"], F["z"] = (F.truth >= RIDE).astype(int), F.truth.map(zone)
    base = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend", "waddell", "nowcast_model.joblib"))["features"]
    Fs = {l: attach(F, o, l) for l in (35, 60, 120)}; G = Fs[60]; new = [c for c in G if c.startswith("OA2_")]; T3 = np.isin(F.year, YEARS)
    print("OA2 present by season:", G.groupby("year").OA2_spd.apply(lambda v: round(v.notna().mean(), 2)).to_dict())
    d = G[T3 & G.OA2_spd.notna()]; print("\nHow closely each sensor follows the Bluff (correlation of NW wind with Bluff mph, same half-hours)")
    print("  ", {k: round(d[k].corr(d.truth), 3) for k in ("OA2_spd", "OA2_nw", "46042_nw", "46012_nw", "46026_nw", "KHAF_nw", "KSFO_nw") if k in d})
    print("   by season:", d.groupby("year").apply(lambda q: round(q.OA2_nw.corr(q.truth), 2)).to_dict())
    q = np.degrees(np.arctan2(d.OA2_x, d.OA2_nw)) + 315; sec = (((q % 360) + 22.5) // 45 % 8).astype(int).map(dict(enumerate("N NE E SE S SW W NW".split())))
    print(d.assign(sec=sec, off=d.truth / 1.15078 - d.OA2_spd).groupby("sec").agg(n=("truth", "size"), rideable=("ride", "mean"), bluff_mph=("truth", "median"), oa2_kt=("OA2_spd", "median"), corr=("off", "std")).round(2).rename(columns={"corr": "gap_spread_kt"}).to_string())
    rng = np.random.default_rng(0); has = G.OA2_spd.notna().values; jobs = {}
    for how in ("three", "five"):
        jobs[how, "base"] = (F, base, how)
        for l, x in Fs.items(): jobs[how, f"+OA2, {l} min old"] = (x, base + new, how)
    for s in range(a.seeds):
        x = F.copy(); n = [f"_n{i}" for i in range(len(new))]
        for c in n: x[c] = np.where(has, rng.normal(size=len(F)), np.nan)
        jobs["five", f"random {s}"] = (x, base + n, "five")
    out = dict(zip(jobs, Parallel(n_jobs=4)(delayed(oof)(*v) for v in jobs.values())))
    est = out["five", "base"][1]; masks = {"all": T3, "within 3 mph of the line (by our own estimate)": T3 & (np.abs(est - RIDE) <= 3), "within 3 mph of the line (true wind)": T3 & (np.abs(F.truth.values - RIDE) <= 3)}
    for lab, m in masks.items():
        print(f"\n{lab}: {m.sum()} half-hours"); print(pd.DataFrame({" ".join(k): figs(F, v, m) for k, v in out.items()}).T.round(3).to_string())
    for lab, m in list(masks.items()):
        ds = F.date.values; u = np.unique(ds[m]); by = {k: np.where(m & (ds == k))[0] for k in u}; D = []
        A, B = out["five", "base"], out["five", "+OA2, 60 min old"]; y = F.ride.values.astype(bool); T = F.truth.values
        for _ in range(200):
            i = np.concatenate([by[k] for k in rng.choice(u, len(u))]); D.append((auc(B[0][i], y[i]) - auc(A[0][i], y[i]), np.abs(B[1][i] - T[i]).mean() - np.abs(A[1][i] - T[i]).mean()))
        q5 = np.percentile(D, [5, 95], axis=0); print(f"{lab}: OA2 minus base, days resampled: AUC {q5[0,0]:+.3f}..{q5[1,0]:+.3f}, mean error {q5[0,1]:+.2f}..{q5[1,1]:+.2f} mph")
    for Y in YEARS: m = F.year.values == Y; print(Y, "AUC base/OA2", round(figs(F, out["five", "base"], m)["auc"], 3), round(figs(F, out["five", "+OA2, 60 min old"], m)["auc"], 3), " mean err", round(figs(F, out["five", "base"], m)["mae"], 2), round(figs(F, out["five", "+OA2, 60 min old"], m)["mae"], 2))
