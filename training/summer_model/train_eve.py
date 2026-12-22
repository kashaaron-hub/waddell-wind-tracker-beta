"""Train WWF-NDF-2, the evening next-day model, and save backend/waddell/ndf2.joblib.

    python training/summer_model/eve_table.py --truth /tmp/tr --out /tmp/ml/eve.pkl
    python training/summer_model/train_eve.py --table /tmp/ml/eve.pkl

Approved by the user 2026-12-22 to replace WWF-NDF-1's heuristic as the evening call, with NDF-1
kept logging alongside. Scored in claude/evening-model-2026-12-22.md; perturbation test in
training/eve_perturb.py.

Three deliberate differences from train_shadow.py, each for a reason rather than an oversight:
  * NO EDDY RED LINE. The 9am bundle carries one because `KHAF_south` and `46042_nw` are observed at
    9am on the day itself. The evening before cannot see tomorrow's eddy, so inventing an eddy rule
    from last evening's readings would be a new rule with no measurement behind it. Left out.
  * Regularisation is pinned to scoreboard.PARAMS (l2 = 1, the user's 12-21 decision), not re-tuned
    here. Re-tuning for the evening model is a separate candidate with its own scoreboard run, the
    same way the window and strength builders are pinned.
  * Cutoffs are pooled across all six seasons, as train_shadow pools them and for the same reason:
    at deploy time there is no held-out year. The honest per-fold figures live in eve_scoreboard.py.
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from scoreboard import PARAMS, base_features, score, thresholds  # noqa: E402
from wx_groups import fcst13, load  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "backend", "waddell", "ndf2.joblib")
MISS, GREEN_RIGHT = 0.06, 0.94      # same policy as the 9am call, unchanged


def oof(df, cols, y0=None):
    """Held-out chances, and for each held-out year the chances made inside the other five."""
    g, yrs = df.good.values, df.year.values
    out, inner = np.zeros(len(df)), {}
    fit = lambda m: HistGradientBoostingClassifier(**PARAMS).fit(df.loc[m, cols], g[m])
    for y in np.unique(yrs):
        out[yrs == y] = fit(yrs != y).predict_proba(df.loc[yrs == y, cols])[:, 1]
        p = np.full(len(df), np.nan)
        for y2 in np.unique(yrs[yrs != y]):
            p[yrs == y2] = fit((yrs != y) & (yrs != y2)).predict_proba(df.loc[yrs == y2, cols])[:, 1]
        inner[y] = p
    return out, inner


def entry(df, o, extra):
    pr, inner = o
    g, yrs = df.good.values.astype(int), df.year.values
    red, grn = thresholds(pr, g, miss=MISS, green=GREEN_RIGHT)              # deploy: all seasons
    r, k = np.zeros(len(df)), np.zeros(len(df))                              # quoted: held-out cutoffs
    for y in np.unique(yrs):
        tr = yrs != y
        r[~tr], k[~tr] = thresholds(inner[y][tr], g[tr], miss=MISS, green=GREEN_RIGHT)
    test = {a: float(b) for a, b in score(pr, g, (r, k), np.ones(len(df), bool)).items() if a != "days"}
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995).fit(pr, g)
    return {**extra, "red_below": float(red), "green_from": float(grn), "test": test,
            "l2": float(PARAMS["l2_regularization"]), "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/eve.pkl")
    ap.add_argument("--dat", default="/tmp/dat")
    a = ap.parse_args()
    df = pd.read_pickle(a.table).reset_index(drop=True)
    df["date"] = df.date.astype(str)
    hrrr = [c for c in base_features(df, exclude=["prev_good"]) if c.startswith("e_")] + ["doy"]
    # the early call: the same features, read from the 5am run instead of last night's
    early = fcst13(load(a.dat, "lag4_hrrr_x", "run9"))
    early.columns = [c[1:] if c.startswith("me_") else c for c in early.columns]
    edf = df[["date", "year", "good", "doy"]].merge(early, on="date", how="left")
    assert set(hrrr) <= set(edf.columns)
    V, O = {}, {}
    for name, d, cols in (("hrrr", df, hrrr), ("hrrr_vis", df, hrrr + ["ex_vi_off", "ex_vi_coast"]), ("early", edf, hrrr)):
        O[name] = oof(d, cols)
        V[name] = entry(d, O[name], {"model": HistGradientBoostingClassifier(**PARAMS).fit(d[cols], d.good), "columns": cols})
    mem = ["hrrr", "hrrr_vis"]
    mean = (np.mean([O[m][0] for m in mem], 0), {y: np.mean([O[m][1][y] for m in mem], 0) for y in O["hrrr"][1]})
    V["blend"] = entry(df, mean, {"members": mem, "columns": sorted(set(V["hrrr_vis"]["columns"]))})
    for n, v in V.items():
        print(f"{n:9s} {len(v['columns']):3d} inputs", {k: round(x, 3) for k, x in v["test"].items()}, f"red< {v['red_below']:.3f} green>= {v['green_from']:.3f}", flush=True)
    joblib.dump({"trained_on": f"{df.date.min()}..{df.date.max()} ({len(df)} days, Apr-Sep)",
                 "policy": {"miss": MISS, "green_right": GREEN_RIGHT},
                 "no_eddy_rule": "the evening before cannot observe tomorrow's eddy; see module docstring",
                 "variants": V, "default_variant": "blend"}, OUT, compress=3)
    print("saved", os.path.abspath(OUT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
