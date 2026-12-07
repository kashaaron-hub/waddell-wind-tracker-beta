"""Window models for every named call, on the shared live feature code, compared with the live lookup table.

    python training/windows/train_calls.py            # scoreboard only
    python training/windows/train_calls.py --save     # also writes backend/waddell/summer_windows.joblib

Calls (as of): 9:00 morning, 12:30 midday, 3:00 afternoon, 5:00 evening.
Inputs per call:
  9:00  shared 9am table (HRRR 7am run)                         /tmp/ml/f9_lag2.pkl
  later shared noon table (HRRR 9am run, fog to noon) + the live station features of the nowcast at the call time
        (now_*, /tmp/nc/oof2.pkl), i.e. what the live tracker has at that moment.
Target per window (midday 12–2, afternoon 2–5, evening 5–7:30): zone of the median Bluff average (none / light /
normal / nuking), from /tmp/win/T.pkl.
Baseline = the live lookup table (backend/waddell/zone_transitions.json) given the nowcast's out-of-sample zone guess
at the call time (what it gets live) and the calm-day prior. Note: the table itself was built on all years (in-sample).
"""
import argparse, json, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as C

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "backend"))
from waddell import zones as Z  # noqa: E402

KW = dict(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=25)
WINS = ["midday", "afternoon", "evening"]
CALLS = {"morning": (9.0, WINS), "midday": (12.5, WINS), "afternoon": (15.0, ["afternoon", "evening"]), "evening": (17.0, ["evening"])}
ZN = ["none", "light", "normal", "nuking"]
DROP = {"date", "year", "good", "month", "prev_good", "inv_9am", "band_ratio", "band_diff",
        "KWVI_spd", "KWVI_nw", "KWVI_south", "KSQL_nw", "wt_sf", "wt_sc"}          # not reliably available live


def zone_at(h):
    """True zone at hour h from the iKitesurf Bluff traces (median of ±15 min)."""
    A = json.load(open("/tmp/truthbr/ikitesurf_bluff_2021_2025.json")); A.update(json.load(open("/tmp/truthbr/ikitesurf_bluff_2026.json")))
    out = {}
    for k, v in A.items():
        if not v or not v.get("mph"):
            continue
        m = np.array([np.nan if x is None else x for x in v["mph"]], float); n = len(m)
        hr = np.arange(n) / n * v.get("span_h", 24.0)
        x = m[(hr >= h - 0.25) & (hr <= h + 0.25)]
        if len(x) and not np.isnan(x).all():
            mph = np.nanmedian(x)
            out[k] = 0 if mph < 16.7 else 1 if mph < 19 else 2 if mph < 25 else 3
    return out


def table(call):
    h, _ = CALLS[call]
    if call == "morning":
        f = pd.read_pickle("/tmp/ml/f9_lag2.pkl")
    else:
        f = pd.read_pickle("/tmp/ml/f12_shared.pkl")
        NC = pd.read_pickle("/tmp/nc/oof2.pkl"); Xs = json.load(open("/tmp/nc/X_small.json"))
        live = NC[NC.h == h][["date"] + [c for c in Xs if c != "doy"]].rename(columns={c: "now_" + c for c in Xs})
        f = f.merge(live, on="date", how="inner")
    T = pd.read_pickle("/tmp/win/T.pkl")
    d = f.merge(T, on="date", how="inner")
    d = d[pd.to_datetime(d.date).dt.month.between(4, 9)].reset_index(drop=True)
    X = [c for c in d.columns if c not in DROP and c not in WINS and not c.endswith("_mph") and d[c].dtype != object
         and d[c].notna().mean() > 0.2 and d[c].nunique() > 1]
    return d, X


def thresholds(ride_p, rideable):
    """red: highest cut that still misses ≤5% of rideable windows (tie-safe); green: lowest cut with ≥90% rideable."""
    u = np.unique(ride_p)
    ok = [c for c in u if (ride_p[rideable] < c).mean() <= 0.05]
    lo = max(ok) if ok else 0.0
    hi = next((c for c in u if c >= 0.3 and rideable[ride_p >= c].mean() >= 0.9), 1.01)
    return lo, hi


def score(P, z):
    ride_p = 1 - P[:, 0]; ride = z >= 1
    lo, hi = thresholds(ride_p, ride)
    g = ride_p >= hi
    Pz = P[:, 1:]; top = Pz.argmax(1) + 1
    nb = np.where(top == 1, 2, np.where(top == 3, 2, np.where(Pz[:, 0] > Pz[:, 2], 1, 3)))
    red = ride_p < lo
    return dict(days=len(z), rideable=ride.mean(), red_share=red.mean(), red_right=(~ride[red]).mean() if red.any() else np.nan,
                green_share=g.mean(), zone_pair=((z[g] == top[g]) | (z[g] == nb[g])).mean() if g.any() else np.nan,
                red_below=lo, green_from=hi)


def baseline(call, d, w, h):
    """Lookup table given the zone the live tracker would have: the nowcast's out-of-sample guess at the call time
    (morning: calm prior, as live)."""
    tab = Z._table().get(call, {})
    NC = pd.read_pickle("/tmp/nc/oof2.pkl"); NC = NC[NC.h == h]
    zt = dict(zip(NC.date, NC[["p_none", "p_light", "p_normal", "p_nuking"]].values.argmax(1)))
    P = []
    for k in d.date:
        nz = zt.get(k)
        if nz is None or nz == 0:
            p = Z.CALM_GOOD_RATE.get(call, 0.2)
            g, b = tab.get("none_good", {}).get(w, {}), tab.get("none_bad", {}).get(w, {})
            P.append([p * g.get(c, 0) + (1 - p) * b.get(c, 0) for c in ZN])
        else:
            r = tab.get(ZN[nz], {}).get(w, {})
            P.append([r.get(c, 0) for c in ZN])
    return np.array(P, float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save", action="store_true"); a = ap.parse_args()
    bundle = {"calls": {}}
    print("call       window     | model: red share / right, green share, zone pair on green | lookup table (nowcast zone)")
    for call, (h, wins) in CALLS.items():
        d, X = table(call)
        bundle["calls"][call] = {"hour": h, "columns": X, "windows": {}}
        for w in wins:
            e = d[d[w].notna()].reset_index(drop=True); z = e[w].astype(int).values
            P = np.zeros((len(e), 4))
            for y in sorted(e.year.unique()):
                tr, te = (e.year != y).values, (e.year == y).values
                m = C(**KW).fit(e.loc[tr, X], z[tr]); P[np.ix_(te, m.classes_.astype(int))] = m.predict_proba(e.loc[te, X])
            s = score(P, z); b = score(baseline(call, e, w, h), z)
            # eddy days: separate red line (≤10% of rideable eddy windows missed); no green on eddy days (2026-12-07)
            f9 = pd.read_pickle("/tmp/ml/f9_lag2.pkl"); eddy = set(f9[(f9.KHAF_south > 0.5) | (f9["46042_nw"] < 0)].date)
            ed = e.date.isin(eddy).values; rp = 1 - P[:, 0]; rr = z >= 1
            okc = [c for c in np.unique(rp[ed]) if (rp[ed & rr] < c).mean() <= 0.10] if (ed & rr).sum() >= 10 else []   # too few rideable eddy windows → main line
            red_eddy = float(max(okc)) if okc else float(s["red_below"])
            print(f"{call:10} {w:9}  | {s['red_share']:.0%} / {s['red_right']:.0%}, {s['green_share']:.0%}, {s['zone_pair']:.0%}"
                  f"   | {b['red_share']:.0%} / {b['red_right']:.0%}, {b['green_share']:.0%}, {b['zone_pair']:.0%}")
            from sklearn.isotonic import IsotonicRegression
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995).fit(1 - P[:, 0], (z >= 1).astype(int))
            m = C(**KW).fit(e[X], z)
            bundle["calls"][call]["windows"][w] = {"model": m, "classes": m.classes_.tolist(), "red_below": float(s["red_below"]),
                                                   "green_from": float(s["green_from"]), "red_below_eddy": red_eddy,
                                                   "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()],
                                                   "test": {k: float(v) for k, v in s.items()},
                                                   "lookup_table_test": {k: float(v) for k, v in b.items()}}
    if a.save:
        out = os.path.join(HERE, "..", "..", "backend", "waddell", "summer_windows.joblib")
        joblib.dump(bundle, out, compress=3); print("saved", os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
