"""Expected strength (mph) and a calibrated nuking chance for each window -- queue item 3.

    python training/windows/build_strength.py --ml /tmp/ml                 # score only
    python training/windows/build_strength.py --ml /tmp/ml --save          # add to the bundle

What this adds. The shipped window bundle answers one question per window: is it rideable.
This adds two numbers beside that answer -- how strong the window is expected to be, and the
chance it nukes (zone 3, median above 25 mph) -- as a *planning readout*, not a warning.
Nothing here is wired to the page; it writes `strength` blocks into
`summer_windows.joblib` that the live path does not yet read.

Honest means the same thing it means in build_windows.py: every figure is a season predicted
by a model trained only on the other five. The nuking calibrator is nested -- fitted on an
inner leave-one-year-out run inside the five training seasons, then applied to the held-out
season -- so the calibration figures are not fitted on the days they are scored against.

The bar. A new readout has no previous version to beat, so each one is scored against the
honest baseline a rider already has for free:
  * strength   -- the month's median window speed, learned from the training seasons only.
  * nuking     -- the month's nuking base rate, learned from the training seasons only.
A readout that cannot beat its own climatology is not worth showing.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from scoreboard import PARAMS  # noqa: E402
# Pinned 2026-12-21. `scoreboard.PARAMS` moved to l2 = 20 when the 9am model was re-regularised
# (see more-days-rejected-2026-12-21.md). This artifact's published held-out figures were measured
# at l2 = 1 and nothing has re-measured it, so it keeps the value it was built and scored with.
# Re-tuning it is a separate candidate with its own scoreboard run, not a side effect of that one.
PARAMS = dict(PARAMS, l2_regularization=1.0)
from build_windows import (CALLS, CALL_WINDOWS, DROP_DAY, live_features)  # noqa: E402

RPARAMS = {k: v for k, v in PARAMS.items() if k not in ("class_weight",)}
NUKE_CLASS = 3


def fit_loyo_proba(X, z, years):
    """Out-of-fold 4-class probabilities."""
    P = np.zeros((len(z), 4))
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        m = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], z[tr])
        P[np.ix_(te, m.classes_.astype(int))] = m.predict_proba(X[te])
    return P


def fit_loyo_reg(X, y, years):
    out = np.full(len(y), np.nan)
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        m = HistGradientBoostingRegressor(**RPARAMS).fit(X[tr], y[tr])
        out[te] = m.predict(X[te])
    return out


def month_climatology(months, values, years):
    """Per-day prediction = the median/mean of that month in the OTHER seasons only."""
    out = np.full(len(values), np.nan)
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        g = pd.Series(values[tr]).groupby(pd.Series(months[tr]).values).median()
        overall = np.nanmedian(values[tr])
        out[te] = [g.get(m, overall) for m in months[te]]
    return out


def month_rate(months, flag, years):
    out = np.full(len(flag), np.nan)
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        g = pd.Series(flag[tr].astype(float)).groupby(pd.Series(months[tr]).values).mean()
        overall = float(flag[tr].mean())
        out[te] = [g.get(m, overall) for m in months[te]]
    return np.clip(out, 1e-4, 1 - 1e-4)


def nested_isotonic(X, z, years):
    """Out-of-fold nuking probability, calibrated by an isotonic fitted inside the training years."""
    raw = np.zeros(len(z))
    cal = np.zeros(len(z))
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        m = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], z[tr])
        p_te = m.predict_proba(X[te])
        cls = list(m.classes_.astype(int))
        raw[te] = p_te[:, cls.index(NUKE_CLASS)] if NUKE_CLASS in cls else 0.0
        # inner LOYO inside the five training seasons -> what the calibrator is fitted on
        Pi = fit_loyo_proba(X[tr], z[tr], years[tr])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.002, y_max=0.998)
        iso.fit(Pi[:, NUKE_CLASS], (z[tr] == NUKE_CLASS).astype(int))
        cal[te] = iso.predict(raw[te])
    return raw, cal


def auc(p, y):
    y = np.asarray(y).astype(bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(p).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p, y, bins=10):
    """Expected calibration error on equal-count bins -- the thing isotonic is meant to fix."""
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    e, n = 0.0, len(p)
    for b in range(bins):
        s = q == b
        if s.sum() == 0:
            continue
        e += s.sum() / n * abs(np.mean(np.asarray(p)[s]) - np.mean(np.asarray(y)[s]))
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", default="/tmp/ml")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--bundle", default=os.path.join(HERE, "..", "..", "backend", "waddell",
                                                     "summer_windows.joblib"))
    a = ap.parse_args()

    def load(name):
        d = pd.read_pickle(f"{a.ml}/{name}")
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        return d
    F, T, f9, f12 = load("F.pkl"), load("T.pkl"), load("f9_lag2.pkl"), load("f12.pkl")
    f9, f12 = f9.set_index("date"), f12.set_index("date")

    bundle = joblib.load(a.bundle) if a.save else None
    rows = []
    for call, hour in CALLS.items():
        day = f9 if call == "morning" else f12
        daycols = [c for c in day.columns if c not in DROP_DAY and day[c].dtype != object]
        X_all = (day[daycols] if call == "morning"
                 else day[daycols].join(live_features(F, hour), how="inner"))
        X_all = X_all.loc[:, [c for c in X_all.columns
                              if X_all[c].notna().mean() > 0.2 and X_all[c].nunique() > 1]]
        idx = X_all.index
        years = pd.to_datetime(idx).year.values
        months = pd.to_datetime(idx).month.values
        Tw = T.set_index("date").reindex(idx)

        for w in CALL_WINDOWS[call]:
            ok = (Tw[w].notna() & Tw[w + "_mph"].notna()).values
            Xv, yrv, mov = X_all.values[ok], years[ok], months[ok]
            z = Tw[w].values[ok].astype(int)
            mph = Tw[w + "_mph"].values[ok].astype(float)
            nuke = z == NUKE_CLASS

            # --- strength ---
            pred = fit_loyo_reg(Xv, mph, yrv)
            clim = month_climatology(mov, mph, yrv)
            rideable = z >= 1
            err = np.abs(pred - mph)
            cerr = np.abs(clim - mph)
            # --- nuking chance ---
            raw, cal = nested_isotonic(Xv, z, yrv)
            base = month_rate(mov, nuke, yrv)
            rows.append({
                "call": call, "window": w, "days": int(ok.sum()),
                "mph_med_err": float(np.median(err)),
                "clim_med_err": float(np.median(cerr)),
                "mph_med_err_ride": float(np.median(err[rideable])),
                "clim_med_err_ride": float(np.median(cerr[rideable])),
                "nuke_rate": float(nuke.mean() * 100),
                "nuke_auc": auc(cal, nuke),
                "ece_raw": ece(raw, nuke), "ece_cal": ece(cal, nuke),
                "ece_base": ece(base, nuke),
                "brier_raw": float(np.mean((raw - nuke) ** 2)),
                "brier_cal": float(np.mean((cal - nuke) ** 2)),
                "brier_base": float(np.mean((base - nuke) ** 2)),
            })
            print(f"done {call}/{w}: mph err {rows[-1]['mph_med_err']:.1f} "
                  f"(clim {rows[-1]['clim_med_err']:.1f})  nuke AUC {rows[-1]['nuke_auc']:.3f} "
                  f"ECE {rows[-1]['ece_raw']:.3f}->{rows[-1]['ece_cal']:.3f} "
                  f"(base {rows[-1]['ece_base']:.3f})", flush=True)

            if a.save:
                reg = HistGradientBoostingRegressor(**RPARAMS).fit(Xv, mph)
                clf = HistGradientBoostingClassifier(**PARAMS).fit(Xv, z)
                praw = clf.predict_proba(Xv)[:, list(clf.classes_.astype(int)).index(NUKE_CLASS)]
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.002, y_max=0.998)
                iso.fit(praw, nuke.astype(int))
                bundle["calls"][call]["windows"][w]["strength"] = {
                    "mph_model": reg,
                    "nuke_calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()],
                    "nuke_class": NUKE_CLASS,
                    "test": {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                             for k, v in rows[-1].items() if k not in ("call", "window")},
                    "test_kind": "held out: season predicted by the other five, "
                                 "nuking calibrator nested inside the training seasons",
                    "display": "planning readout, not a warning; not wired to the page",
                }

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print()
    print(out.round(3).to_string(index=False))
    print("\nstrength beats climatology on median error:",
          int((out.mph_med_err < out.clim_med_err).sum()), "of", len(out))
    print("calibrated nuking beats the month base rate on ECE:",
          int((out.ece_cal < out.ece_base).sum()), "of", len(out))
    print("isotonic improves ECE over raw:", int((out.ece_cal < out.ece_raw).sum()),
          "of", len(out))
    if a.out:
        out.to_csv(a.out, index=False)
    if a.save:
        joblib.dump(bundle, a.bundle, compress=3)
        print("saved", os.path.getsize(a.bundle) // 1024, "KB ->", a.bundle)


if __name__ == "__main__":
    main()
