"""Similar-years engine for the 9am call: training years that look like this season so far count more.

    python training/summer_model/train_analog.py --table /tmp/ml/f9_lag2.pkl

How it works (tested 2026-12-07, each month predicted from that season's earlier months only):
- Season profile = mean of a few inputs the app sees live (Monterey water temp, HRRR afternoon NW forecast, SFO−SAC
  gradient, coastal fog at 9am, Sacramento temperature, offshore–Salinas HRRR gradient, marine layer) from April 1 up
  to the end of last month.
- Each training year's weight = exp(−d²/2), d = rms distance between profiles in std units. April: equal weights.
- Result vs equal weights: right 87.5% → 88.5%, log loss 0.323 → 0.304; better or equal in 5 of 6 years.
  El Niño index alone did not help; adding it did not beat the local inputs.
Saves backend/waddell/summer_analog.joblib: training table, year profiles, thresholds, calibration.
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as C
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoreboard import base_features, PARAMS  # noqa: E402

# Pinned 2026-12-21. `scoreboard.PARAMS` moved to l2 = 20 when the 9am model was re-regularised
# (see more-days-rejected-2026-12-21.md). This artifact's published held-out figures were measured
# at l2 = 1 and nothing has re-measured it, so it keeps the value it was built and scored with.
# Re-tuning it is a separate candidate with its own scoreboard run, not a side effect of that one.
PARAMS = dict(PARAMS, l2_regularization=1.0)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "backend", "waddell", "summer_analog.joblib")
SIM = ["wt_mry", "h_fc_nw_mean", "grad", "fog_coast_09", "sac_t", "h_grad_off_sal", "marine_layer_ft"]
NOT_LIVE = ["inv_9am", "KWVI_spd", "KWVI_nw", "KWVI_south", "KSQL_nw", "wt_sf", "wt_sc", "band_ratio", "band_diff"]
SIGMA = 1.0


def profiles(df):
    """{year: {month m: mean of SIM over April 1 .. end of month m−1}} for m = 5..9."""
    out = {}
    for y, d in df.groupby("year"):
        out[int(y)] = {m: d[d.m < m][SIM].mean().tolist() for m in range(5, 10)}
    return out


def weights(prof, years, current, m, sigma=SIGMA):
    """Weight per training year from the distance between its profile (month m) and the current season's profile."""
    if m < 5 or current is None:
        return {y: 1.0 for y in years}
    V = np.array([prof[y][m] for y in years] + [current], float)
    Z = np.nan_to_num((V - np.nanmean(V, 0)) / (np.nanstd(V, 0) + 1e-9))
    d = np.sqrt(((Z[:-1] - Z[-1]) ** 2).mean(1))
    return {y: float(np.exp(-dd ** 2 / (2 * sigma * sigma))) for y, dd in zip(years, d)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--table", required=True); a = ap.parse_args()
    df = pd.read_pickle(a.table); df["m"] = pd.to_datetime(df.date).dt.month
    df = df[df.m.between(4, 9)].reset_index(drop=True)
    cols = base_features(df, exclude=NOT_LIVE + ["m"]); yrs = sorted(int(y) for y in df.year.unique())
    prof = profiles(df)
    # leave-one-year-out, month by month, exactly as live: the held-out year's profile uses only its earlier months
    pr = np.full(len(df), np.nan)
    for Y in yrs:
        tr_years = [y for y in yrs if y != Y]; trm = (df.year != Y).values
        for m in range(4, 10):
            te = ((df.year == Y) & (df.m == m)).values
            if not te.any():
                continue
            w = weights(prof, tr_years, prof[Y].get(m), m)
            mdl = C(**PARAMS).fit(df.loc[trm, cols], df.loc[trm, "good"], sample_weight=df.loc[trm, "year"].map(w).values)
            pr[te] = mdl.predict_proba(df.loc[te, cols])[:, 1]
    g = df.good.values.astype(int)
    u = np.unique(pr)
    red = max([c for c in u if (pr[g == 1] < c).mean() <= 0.06] or [0.0])
    grn = next((c for c in np.sort(u) if c >= 0.3 and g[pr >= c].mean() >= 0.94), 0.995)   # same cutoffs as train_shadow (MISS / GREEN_RIGHT)
    ed = ((df.KHAF_south > 0.5) | (df["46042_nw"] < 0)).values
    red_eddy = max([c for c in np.unique(pr[ed]) if (pr[ed & (g == 1)] < c).mean() <= 0.10] or [0.0])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995).fit(pr, g)
    test = {"right": float(((pr >= 0.5) == g).mean()), "red_miss": float(((pr < red) & (g == 1)).sum() / g.sum()),
            "green_right": float(g[pr >= grn].mean()), "decided": float(((pr < red) | (pr >= grn)).mean())}
    print("similar-years engine:", {k: round(v, 3) for k, v in test.items()}, "red<", round(red, 3), "green>=", round(grn, 3),
          "eddy red<", round(red_eddy, 3))
    table = df[["year", "m", "good"] + cols].astype("float32")
    joblib.dump({"table": table, "columns": cols, "sim": SIM, "profiles": prof, "sigma": SIGMA, "params": PARAMS,
                 "red_below": float(red), "green_from": float(grn), "red_below_eddy": float(red_eddy),
                 "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()], "test": test}, OUT, compress=3)
    print("saved", os.path.abspath(OUT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
