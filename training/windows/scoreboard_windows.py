"""Scoreboard for the window models: the shipped bundle against a retrain, on corrected truth.

Same discipline as training/scoreboard.py -- each season predicted by a model trained only on
the other five, red/green cutoffs drawn from the other five only, scored on the app's targets
in priority order. Run it before changing any window model.

    python training/windows/scoreboard_windows.py --ml /path/to/training_tables --out report.csv

Reproducible inputs only: `f9_lag2.pkl` / `f12.pkl` (day level), `F.pkl` (live station readings
at any half-hour) and `T.pkl` (window targets), all on the `truth` branch under training_tables/.
`train_calls.py` cannot be run here at all -- it reads f12_shared.pkl, the nowcast out-of-fold
file and the raw iKitesurf JSON from scratch directories that are on no branch. That is the same
failure as the lag2 table (see model-scoreboard.md); this script exists so the window models can
be scored from what is actually stored.

The shipped bundle is scored on days it was trained on, so it is flattered. A retrain has to beat
it anyway for the change to be worth making.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scoreboard import PARAMS, thresholds  # noqa: E402
# Pinned 2026-12-21. `scoreboard.PARAMS` moved to l2 = 20 when the 9am model was re-regularised
# (see more-days-rejected-2026-12-21.md). This artifact's published held-out figures were measured
# at l2 = 1 and nothing has re-measured it, so it keeps the value it was built and scored with.
# Re-tuning it is a separate candidate with its own scoreboard run, not a side effect of that one.
PARAMS = dict(PARAMS, l2_regularization=1.0)

CALLS = {"morning": 9.0, "midday": 12.5, "afternoon": 15.0, "evening": 17.0}
WINDOWS = {"midday": (12, 14), "afternoon": (14, 17), "evening": (17, 19.5)}
CALL_WINDOWS = {"morning": list(WINDOWS), "midday": list(WINDOWS),
                "afternoon": ["afternoon", "evening"], "evening": ["evening"]}
RED_TARGET, GREEN_TARGET = 0.06, 0.94


def live_features(F, hour):
    """Station readings at the call, plus the running NW mean/max the shipped bundle expects."""
    F = F.sort_values(["date", "h"])
    sofar = F[F.h <= hour]
    agg = {}
    for st in ("KHAF", "46042", "46026"):
        col = f"{st}_nw"
        if col in F.columns:
            g = sofar.groupby("date")[col]
            agg[f"now_{st}_nwmean"] = g.mean()
            agg[f"now_{st}_nwmax"] = g.max()
    at = F[F.h == hour].set_index("date")
    cols = [c for c in at.columns if c not in {"date", "h", "t", "truth", "year"}
            and at[c].dtype != object]
    return pd.concat([at[cols].add_prefix("now_"), pd.DataFrame(agg)], axis=1)


def loyo(X, y, years):
    pr = np.zeros(len(y))
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        m = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr])
        pr[te] = m.predict_proba(X[te])[:, 1]
    return pr


def loyo_cutoffs(X, y, years):
    """Cutoffs drawn from the training seasons only, never the season being graded."""
    red = np.zeros(len(y)); grn = np.zeros(len(y))
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        inner = np.zeros(int(tr.sum()))
        sy = years[tr]; Xi, yi = X[tr], y[tr]
        for y2 in np.unique(sy):
            itr, ite = sy != y2, sy == y2
            m = HistGradientBoostingClassifier(**PARAMS).fit(Xi[itr], yi[itr])
            inner[ite] = m.predict_proba(Xi[ite])[:, 1]
        r, g = thresholds(inner, yi, miss=RED_TARGET, green=GREEN_TARGET)
        red[te], grn[te] = r, g
    return red, grn


def score(pr, y, red, grn):
    g, r = pr >= grn, pr < red
    return {"days": len(y), "base": y.mean() * 100,
            "red_miss": r[y == 1].mean() * 100,
            "green_right": y[g].mean() * 100 if g.any() else np.nan,
            "n_green": int(g.sum()), "decided": (g | r).mean() * 100,
            "right": ((pr >= 0.5) == y).mean() * 100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", default="/tmp/ml", help="directory holding the training tables")
    ap.add_argument("--bundle", default="backend/waddell/summer_windows.joblib")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    def load(name):
        d = pd.read_pickle(f"{a.ml}/{name}")
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")   # tables disagree on dtype
        return d
    F, T, f9, f12 = load("F.pkl"), load("T.pkl"), load("f9_lag2.pkl"), load("f12.pkl")
    shipped = joblib.load(a.bundle)["calls"] if os.path.exists(a.bundle) else {}

    rows = []
    for call, hour in CALLS.items():
        day = f9 if call == "morning" else f12
        day = day.set_index("date")
        daycols = [c for c in day.columns if c not in {"year", "good", "prev_good"}
                   and day[c].dtype != object]
        # F.pkl starts at 10:00, so there are no live rows for the 9am call -- and none are
        # needed: f9_lag2.pkl *is* the 9am feature table, station readings included.
        X_all = (day[daycols] if call == "morning"
                 else day[daycols].join(live_features(F, hour), how="inner"))
        idx = X_all.index
        years = pd.to_datetime(idx).year.values
        Tw = T.set_index("date").reindex(idx)

        for w in CALL_WINDOWS[call]:
            y = (Tw[w] >= 1).astype(int).values          # rideable in that window
            ok = ~np.isnan(Tw[w].values)
            Xk = X_all.loc[:, [c for c in X_all.columns
                               if X_all[c].notna().mean() > 0.2 and X_all[c].nunique() > 1]]
            Xv, yv, yrv = Xk.values[ok], y[ok], years[ok]
            pr = loyo(Xv, yv, yrv)
            red, grn = loyo_cutoffs(Xv, yv, yrv)
            rows.append({"call": call, "window": w, "model": "retrain",
                         **score(pr, yv, red, grn)})

            spc = shipped.get(call, {})
            sp = spc.get("windows", {}).get(w)
            need = spc.get("columns", [])
            if sp is not None and set(need) <= set(Xk.columns):
                p = sp["model"].predict_proba(Xk[need].values[ok])
                classes = list(sp["classes"])
                pz = p[:, [i for i, c in enumerate(classes) if c >= 1]].sum(1)
                rows.append({"call": call, "window": w, "model": "shipped*",
                             **score(pz, yv, sp["red_below"], sp["green_from"])})
            print(f"done {call}/{w}", flush=True)

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\n* shipped was trained on ALL of these days and has no held-out season, so its row is\n"
          "  memorization, not skill -- near-100% decided is the tell. It is not a usable baseline;\n"
          "  the retrain rows are the only honest numbers here.\n")
    print(out.round(1).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
