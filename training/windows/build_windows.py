"""Rebuild the window-model bundle from stored tables, with honest held-out scoring.

    python training/windows/build_windows.py --ml /tmp/ml             # score only
    python training/windows/build_windows.py --ml /tmp/ml --save      # also write the bundle

Why this exists. `train_calls.py` cannot be run from the repo: it reads `f12_shared.pkl`, a
nowcast out-of-fold file and raw iKitesurf JSON from scratch directories that are on no branch,
so the shipped `summer_windows.joblib` cannot be reproduced or rebuilt -- and it was built on the
stale truth corrected on 2026-12-15. This script builds the same bundle shape from inputs that
are stored on the `truth` branch (`f9_lag2.pkl`, `f12.pkl`, `F.pkl`, `T.pkl`) so the artifact is
reproducible, and it reports the numbers honestly.

Honest means: every figure comes from a season predicted by a model trained only on the other
five, and the red/green cutoffs for that season are drawn from a nested leave-one-year-out run
inside the five training seasons -- the same discipline as training/scoreboard.py and
training/windows/scoreboard_windows.py. The bundle's own model is then fit on all six seasons
(that is what ships), but its stored `test` block is the held-out figure, never the in-sample one.

Live compatibility. The live path (`summer_ml._predict_call`) can only supply the day features of
`features(inp, d, 12)` and the `now_*` features of `nowcast.features`, so the column set is
restricted to those. Anything in the table that the tracker cannot see at the call is dropped,
for the same reason `scoreboard.py --live-features` exists.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from scoreboard import PARAMS  # noqa: E402
# Pinned 2026-12-21. `scoreboard.PARAMS` moved to l2 = 20 when the 9am model was re-regularised
# (see more-days-rejected-2026-12-21.md). This artifact's published held-out figures were measured
# at l2 = 1 and nothing has re-measured it, so it keeps the value it was built and scored with.
# Re-tuning it is a separate candidate with its own scoreboard run, not a side effect of that one.
PARAMS = dict(PARAMS, l2_regularization=1.0)

CALLS = {"morning": 9.0, "midday": 12.5, "afternoon": 15.0, "evening": 17.0}
WINS = ["midday", "afternoon", "evening"]
CALL_WINDOWS = {"morning": WINS, "midday": WINS,
                "afternoon": ["afternoon", "evening"], "evening": ["evening"]}
RED_TARGET, GREEN_TARGET = 0.06, 0.94
EDDY_RED_TARGET = 0.10
ZN = ("none", "light", "normal", "nuking")

# Day features the tracker cannot see reliably at the call (kept in step with train_calls.DROP
# and scoreboard.NOT_LIVE).
DROP_DAY = {"date", "year", "good", "month", "prev_good", "doy_x",
            "inv_9am", "band_ratio", "band_diff",
            "KWVI_spd", "KWVI_nw", "KWVI_south", "KSQL_nw", "wt_sf", "wt_sc"}

# now_* features the live nowcast can produce (nowcast.features: BUOYS/ASOS x fields).
NOW_BUOYS = ("46042", "46026")
NOW_ASOS = ("KHAF", "KSFO", "KMRY", "KSQL", "KPAO", "KOAK")
NOW_RUNNING = ("46042", "46026", "KHAF")


def now_live_columns():
    cols = []
    for b in NOW_BUOYS:
        cols += [f"now_{b}_spd", f"now_{b}_nw", f"now_{b}_x", f"now_{b}_gsp"]
    for s in NOW_ASOS:
        cols += [f"now_{s}_spd", f"now_{s}_nw", f"now_{s}_x", f"now_{s}_t"]
    for n in NOW_RUNNING:
        cols += [f"now_{n}_nw_m60", f"now_{n}_nwmax", f"now_{n}_nwmean"]
    return cols


def live_features(F, hour):
    """Station readings at the call plus the running NW mean/max, named as the live path names them."""
    F = F.sort_values(["date", "h"])
    sofar = F[F.h <= hour]
    agg = {}
    for st in NOW_RUNNING:
        col = f"{st}_nw"
        if col in F.columns:
            g = sofar.groupby("date")[col]
            agg[f"now_{st}_nwmean"] = g.mean()
            agg[f"now_{st}_nwmax"] = g.max()
    at = F[F.h == hour].set_index("date")
    cols = [c for c in at.columns if c not in {"date", "h", "t", "truth", "year"}
            and at[c].dtype != object]
    out = pd.concat([at[cols].add_prefix("now_"), pd.DataFrame(agg)], axis=1)
    return out[[c for c in now_live_columns() if c in out.columns]]


def thresholds(ride_p, ride, miss=RED_TARGET, green=GREEN_TARGET):
    """red: highest cut missing <= `miss` of rideable windows; green: lowest cut >= `green` right."""
    u = np.unique(ride_p)
    ok = [c for c in u if (ride_p[ride] < c).mean() <= miss]
    lo = float(max(ok)) if ok else 0.0
    hi = next((float(c) for c in u if c >= 0.3 and ride[ride_p >= c].mean() >= green), 1.01)
    return lo, hi


def fit_loyo(X, z, years):
    """Out-of-fold 4-class probabilities: every season predicted by the other five."""
    P = np.zeros((len(z), 4))
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        m = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], z[tr])
        P[np.ix_(te, m.classes_.astype(int))] = m.predict_proba(X[te])
    return P


def nested_cutoffs(X, z, years, ride):
    """Per-season cutoffs drawn from a nested LOYO inside that season's five training seasons."""
    red = np.zeros(len(z)); grn = np.zeros(len(z)); red_e = np.zeros(len(z))
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        Pi = fit_loyo(X[tr], z[tr], years[tr])
        rp, ri = 1 - Pi[:, 0], ride[tr]
        lo, hi = thresholds(rp, ri)
        red[te], grn[te] = lo, hi
        red_e[te] = lo
    return red, grn, red_e


def score(ride_p, ride, red, grn):
    g, r = ride_p >= grn, ride_p < red
    return {"days": int(len(ride)), "rideable": float(ride.mean() * 100),
            "red_miss": float(r[ride].mean() * 100),
            "green_right": float(ride[g].mean() * 100) if g.any() else np.nan,
            "n_green": int(g.sum()), "decided": float((g | r).mean() * 100),
            "right": float(((ride_p >= 0.5) == ride).mean() * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", default="/tmp/ml")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--heldout-csv", default="", help="reuse the held-out scores from an earlier "
                    "--out run instead of repeating the nested cutoff fits (same inputs only)")
    ap.add_argument("--per-day", default="", help="also write the OUT-OF-FOLD per-day window "
                    "predictions (date, call, window, rideable_pct, zone, status). These are what "
                    "a replay must use: the shipped bundle trained on all six seasons, so asking "
                    "it about a stored day is in-sample and flatters every layout built on it.")
    ap.add_argument("--bundle", default=os.path.join(HERE, "..", "..", "backend", "waddell",
                                                     "summer_windows.joblib"))
    a = ap.parse_args()

    def load(name):
        d = pd.read_pickle(f"{a.ml}/{name}")
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        return d
    F, T, f9, f12 = load("F.pkl"), load("T.pkl"), load("f9_lag2.pkl"), load("f12.pkl")
    f9 = f9.set_index("date"); f12 = f12.set_index("date")
    eddy_days = set(f9.index[(f9.KHAF_south > 0.5) | (f9["46042_nw"] < 0)])

    prior = {}
    if a.heldout_csv:
        pc = pd.read_csv(a.heldout_csv)
        prior = {(r["call"], r["window"]): r for _, r in pc.iterrows()}

    bundle = {"calls": {}, "built": "build_windows.py", "truth": "corrected 2026-12-15"}
    rows = []
    per_day = []
    for call, hour in CALLS.items():
        day = f9 if call == "morning" else f12
        daycols = [c for c in day.columns if c not in DROP_DAY and day[c].dtype != object]
        X_all = (day[daycols] if call == "morning"
                 else day[daycols].join(live_features(F, hour), how="inner"))
        X_all = X_all.loc[:, [c for c in X_all.columns
                              if X_all[c].notna().mean() > 0.2 and X_all[c].nunique() > 1]]
        idx = X_all.index
        years = pd.to_datetime(idx).year.values
        Tw = T.set_index("date").reindex(idx)
        bundle["calls"][call] = {"hour": hour, "columns": list(X_all.columns), "windows": {}}

        for w in CALL_WINDOWS[call]:
            ok = Tw[w].notna().values
            Xv = X_all.values[ok]
            z = Tw[w].values[ok].astype(int)
            yrv = years[ok]
            ride = z >= 1
            ed = np.array([d in eddy_days for d in idx[ok]])

            P = fit_loyo(Xv, z, yrv)
            rp = 1 - P[:, 0]
            if (call, w) in prior:
                r0 = prior[(call, w)]
                s = {k: (float(r0[k]) if k in r0 else None)
                     for k in ("days", "rideable", "red_miss", "green_right", "n_green",
                               "decided", "right")}
                if int(s["days"]) != int(len(ride)):
                    raise SystemExit(f"--heldout-csv day count differs for {call}/{w}: "
                                     f"{s['days']} vs {len(ride)}; rescore instead of reusing")
            else:
                red, grn, _ = nested_cutoffs(Xv, z, yrv, ride)
                s = score(rp, ride, red, grn)
            rows.append({"call": call, "window": w, "model": "rebuild (held out)", **s})

            if a.per_day:
                # rp is the out-of-fold rideable probability already computed above and, until
                # now, thrown away. The window chips on the page need exactly this.
                red_d, grn_d, _ = nested_cutoffs(Xv, z, yrv, ride)
                st = np.where(rp < red_d, "red", np.where(rp >= grn_d, "green", "orange"))
                zone = P.argmax(axis=1)
                for i, dt in enumerate(idx[ok]):
                    per_day.append({"date": dt, "call": call, "window": w,
                                    "rideable_pct": round(float(rp[i]) * 100),
                                    "zone": int(zone[i]), "status": str(st[i]),
                                    "actual_zone": int(z[i])})

            # artifact: cutoffs from the pooled out-of-fold run, model fit on all six seasons
            lo, hi = thresholds(rp, ride)
            okc = ([c for c in np.unique(rp[ed]) if (rp[ed & ride] < c).mean() <= EDDY_RED_TARGET]
                   if (ed & ride).sum() >= 10 else [])
            red_eddy = float(max(okc)) if okc else lo
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005,
                                     y_max=0.995).fit(rp, ride.astype(int))
            m = HistGradientBoostingClassifier(**PARAMS).fit(Xv, z)
            bundle["calls"][call]["windows"][w] = {
                "model": m, "classes": m.classes_.tolist(),
                "red_below": lo, "green_from": hi, "red_below_eddy": red_eddy,
                "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()],
                "test": {k: (None if isinstance(v, float) and np.isnan(v) else v)
                         for k, v in s.items()},
                "test_kind": "held out: season predicted by the other five, cutoffs nested",
            }
            print(f"done {call}/{w}: red miss {s['red_miss']:.1f}% greens right "
                  f"{s['green_right']:.1f}% decided {s['decided']:.1f}%", flush=True)

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 170)
    print()
    print(out.round(1).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)
    if a.per_day:
        pd.DataFrame(per_day).to_csv(a.per_day, index=False)
        print(f"wrote {a.per_day}: {len(per_day)} out-of-fold per-day window predictions")
    if a.save:
        joblib.dump(bundle, a.bundle, compress=3)
        print("saved", os.path.getsize(a.bundle) // 1024, "KB ->", a.bundle)


if __name__ == "__main__":
    main()
