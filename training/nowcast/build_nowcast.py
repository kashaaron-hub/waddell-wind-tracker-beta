"""Rebuild the 'Now at the Bluff' nowcast on corrected truth, with honest figures -- queue item 5.

    python training/nowcast/build.py                              # writes /tmp/nc/F.pkl
    python training/nowcast/build_nowcast.py --F /tmp/nc/F.pkl    # score only
    python training/nowcast/build_nowcast.py --F /tmp/nc/F.pkl --save

Why. The shipped `nowcast_model.joblib` says it was trained on "truth corrected 2026-12-06",
19,720 half-hours. The truth was corrected again on 2026-12-15 (the month-view re-read), and the
same build now yields 21,618 half-hours, so every figure on that panel is stale -- including the
red/green cutoffs, which were drawn from a pooled out-of-fold run rather than nested inside the
training seasons, so they were also optimistic.

Honest means what it means everywhere else here: each season is predicted by a model trained only
on the other five, and that season's cutoffs come from a nested leave-one-year-out run inside its
five training seasons. The artifact that ships is fit on all six; its stored figures are the
held-out ones.

The near-line problem (measured 2026-12-14: AUC 0.692 within 3 mph of the rideable line, confident
calls only 76% right) is measured here as a band on the *estimate*, so the size of a
"too close to tell" band can be chosen from numbers rather than guessed. Nothing is wired to the
page: the band table is written to nowcast_band.json for the display decision, which is the user's.
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as C
from sklearn.ensemble import HistGradientBoostingRegressor as R

RIDE = 16.7
# the four zones the panel speaks in, as waddell/zones.py orders them
ZCUTS = (16.7, 19.0, 25.0)
P = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
         l2_regularization=1.0)
RED_TARGET, GREEN_TARGET = 0.03, 0.92   # the policy the shipped panel was cut to


def thresholds(p, ride, miss=RED_TARGET, green=GREEN_TARGET):
    u = np.unique(np.round(p, 3))
    ok = [c for c in u if (p[ride] < c).mean() <= miss]
    lo = float(max(ok)) if ok else 0.0
    hi = next((float(c) for c in u if c >= 0.3 and ride[p >= c].mean() >= green), 1.01)
    return lo, hi


def zone(v):
    return int(sum(v >= c for c in ZCUTS))


def ride_p(model, X):
    """What the live path computes: 1 - P(none), over the four zone classes."""
    pr = model.predict_proba(X)
    cls = list(model.classes_.astype(int))
    return 1.0 - (pr[:, cls.index(0)] if 0 in cls else 0.0), pr, cls


def loyo(F, cols, years):
    """Out-of-fold ride probability, zone probabilities and mph estimate."""
    p = np.full(len(F), np.nan); e = np.full(len(F), np.nan)
    Z = np.zeros((len(F), 4))
    for y in np.unique(years):
        tr, te = years != y, years == y
        c = C(**P).fit(F.loc[tr, cols], F.loc[tr, "z"])
        r = R(**P).fit(F.loc[tr, cols], F.loc[tr, "truth"])
        pv, pr, cls = ride_p(c, F.loc[te, cols])
        p[te] = pv
        Z[np.ix_(te, np.array(cls))] = pr
        e[te] = r.predict(F.loc[te, cols])
    return p, e, Z


def nested_cutoffs(F, cols, years):
    red = np.zeros(len(F)); grn = np.zeros(len(F))
    for y in np.unique(years):
        tr, te = years != y, years == y
        sub = F[tr].reset_index(drop=True)
        pi, _, _ = loyo(sub, cols, sub.year.values)
        lo, hi = thresholds(pi, sub.ride.values.astype(bool))
        red[te], grn[te] = lo, hi
    return red, grn


def figures(p, ride, red, grn):
    g, r = p >= grn, p < red
    return {"half_hours": int(len(ride)),
            "red_miss": round(float(r[ride].mean() * 100), 2),
            "red_right": round(float((~ride[r]).mean() * 100), 2),
            "green_right": round(float(ride[g].mean() * 100), 2),
            "decided": round(float((g | r).mean() * 100), 2),
            "right": round(float(((p >= 0.5) == ride).mean() * 100), 2)}


def auc(p, y):
    y = np.asarray(y).astype(bool)
    if y.all() or not y.any():
        return float("nan")
    r = pd.Series(p).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--F", default="/tmp/nc/F.pkl")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "..", "..", "backend", "waddell",
                                                    "nowcast_model.joblib"))
    a = ap.parse_args()
    F = pd.read_pickle(a.F).reset_index(drop=True)
    # running NW max/mean within the day, as the live path computes them (nowcast.features)
    for s in ("46042", "KHAF", "46026"):
        F[f"{s}_nwmax"] = F.groupby("date")[f"{s}_nw"].cummax()
        F[f"{s}_nwmean"] = F.groupby("date")[f"{s}_nw"].transform(lambda x: x.expanding().mean())
    F = F.copy()
    F["ride"] = (F.truth >= RIDE).astype(int)
    F["z"] = F.truth.map(zone)
    old = joblib.load(a.model)
    cols = [c for c in old["features"] if c in F.columns]
    missing = [c for c in old["features"] if c not in F.columns]
    if missing:
        raise SystemExit(f"rebuilt table is missing shipped features: {missing}")
    print(f"{len(F)} half-hours, {len(cols)} features, seasons "
          f"{sorted(F.year.unique())}; shipped model says: {old['trained']}")

    years = F.year.values
    ride = F.ride.values.astype(bool)
    p, e, Z = loyo(F, cols, years)
    red, grn = nested_cutoffs(F, cols, years)
    new = figures(p, ride, red, grn)
    new["cutoff_red_mean"] = round(float(red.mean()), 3)
    new["cutoff_green_mean"] = round(float(grn.mean()), 3)
    new["auc"] = round(auc(p, ride), 4)
    new["mph_med_err"] = round(float(np.median(np.abs(e - F.truth.values))), 2)
    # zone pair, as the panel shows it: top zone plus its neighbour, among rideable zones
    zt = F.z.values
    pz = Z[:, 1:] / np.maximum(Z[:, 1:].sum(1, keepdims=True), 1e-9)
    top = pz.argmax(1) + 1
    nb = np.where(np.isin(top, (1, 3)), 2, np.where(pz[:, 0] > pz[:, 2], 1, 3))
    inpair = (zt == top) | (zt == nb)
    r_ok = zt >= 1
    new["zone_pair_right"] = round(float(inpair[r_ok].mean() * 100), 2)

    # the shipped model on the same corrected rows, at its own stored cutoffs. It trained on
    # these days (on stale labels), so this is favourable to the old model, not fair to the new.
    po, _, _ = ride_p(old["model"], F[old["features"]])
    oldfig = figures(po, ride,
                     np.full(len(F), old["red_below"]), np.full(len(F), old["green_from"]))
    oldfig["auc"] = round(auc(po, ride), 4)

    print("\n                       half_hours  red_miss  red_right  green_right  decided  right   auc")
    for name, f in (("shipped (in-sample)", oldfig), ("rebuild (held out)", new)):
        print(f"{name:>22}  {f['half_hours']:>9}  {f['red_miss']:>8.2f}  {f['red_right']:>9.2f}  "
              f"{f['green_right']:>11.2f}  {f['decided']:>7.2f}  {f['right']:>5.2f}  {f['auc']:.4f}")

    # --- the near-line band, on the out-of-fold estimate ---
    band = []
    for d in (0, 1, 2, 3, 4, 5):
        near = np.abs(e - RIDE) <= d if d else np.zeros(len(e), bool)
        far = ~near
        row = {"band_mph": d, "share_in_band": round(float(near.mean() * 100), 1),
               "in_band_right": (round(float(((p[near] >= 0.5) == ride[near]).mean() * 100), 1)
                                 if near.any() else None),
               "in_band_auc": round(auc(p[near], ride[near]), 3) if near.sum() > 50 else None,
               "outside_right": round(float(((p[far] >= 0.5) == ride[far]).mean() * 100), 1),
               "outside_auc": round(auc(p[far], ride[far]), 3)}
        band.append(row)
    bt = pd.DataFrame(band)
    print("\nnear-line band on the out-of-fold estimate (|est - 16.7| <= band):")
    print(bt.to_string(index=False))

    out = {"built": "training/nowcast/build_nowcast.py", "truth": "corrected 2026-12-15",
           "held_out": new, "shipped_in_sample": oldfig, "band": band}
    bp = os.path.join(os.path.dirname(os.path.abspath(a.model)), "nowcast_band.json")
    if a.save:
        c = C(**P).fit(F[cols], F.z)
        r = R(**P).fit(F[cols], F.truth)
        lo, hi = thresholds(p, ride)          # cutoffs from the pooled out-of-fold run
        joblib.dump({"model": c, "mph_model": r, "features": cols,
                     "red_below": lo, "green_from": hi,
                     "trained": (f"Bluff Apr-Sep 2021-26 (truth corrected 2026-12-15), "
                                 f"{len(F):,} half-hours; held out, each season predicted by the "
                                 f"other five with nested cutoffs: red missed "
                                 f"{new['red_miss']:.1f}% of rideable, green right "
                                 f"{new['green_right']:.0f}%, decided {new['decided']:.0f}%, "
                                 f"typical error {new['mph_med_err']:.1f} mph, zone pair right "
                                 f"{new['zone_pair_right']:.0f}%"),
                     "test": new, "test_kind": "held out: season predicted by the other five, "
                                               "cutoffs nested inside the training seasons",
                     "band": band}, a.model, compress=3)
        json.dump(out, open(bp, "w"), indent=1)
        print("\nsaved", a.model, "and", bp)
    else:
        print("\n(not saved; pass --save)")


if __name__ == "__main__":
    main()
