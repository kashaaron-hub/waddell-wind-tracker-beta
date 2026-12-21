"""Is the live model simply OVER-FIT? Choose regularisation nested inside each fold.

Built 2026-12-21, out of the more-days post-mortem. The 12-20 run credited +109 recovered
training days with a log-loss gain of -0.024. Two controls killed that attribution:

  * scrambling the labels of the recovered days keeps most of the gain (12 seeds, log loss
    0.300-0.336 against a baseline of 0.323) -- so extra ROWS, not their labels, were doing
    the work; and
  * on the original 975 days alone, `l2_regularization=20` reaches log loss 0.2889, BETTER
    than the candidate's 0.303, with no new data at all.

Both say the same thing the 12-20 calibration check said from the other side (over-confident
from 50% up, +0.130 in the 0.7-0.8 band): the live PARAMS over-fit, and adding rows -- real
or scrambled -- was acting as a regulariser.

**Picking l2 by looking at the leave-one-year-out score is selection on the test set**, and
the 12-20 best-of-search rule applies. So here the hyperparameter is chosen by an INNER
leave-one-year-out inside the training years only, per outer fold, and the outer year never
informs its own setting. Cutoffs stay nested as everywhere else.

    python training/nested_hp.py --table /tmp/ml/f9_base_dwp.pkl --live-features \
        --miss 0.06 --green 0.94
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from scoreboard import BAND, NOT_LIVE, PARAMS, base_features, check_live_inputs, day_types, score

# A deliberately small, coarse grid: one axis, log-spaced. A wide grid searched per fold
# would re-introduce the multiplicity the nesting is there to remove.
GRID = [1.0, 5.0, 20.0, 50.0]


def in_season(df, months="4-9"):
    lo, hi = map(int, months.split("-"))
    return df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)


def inner_loyo(tr, cols, params):
    """Out-of-fold probabilities inside the training years only."""
    pr = np.zeros(len(tr))
    for y in sorted(tr.year.unique()):
        a, b = (tr.year != y).values, (tr.year == y).values
        m = HistGradientBoostingClassifier(**params).fit(tr.loc[a, cols], tr.loc[a, "good"])
        pr[b] = m.predict_proba(tr.loc[b, cols])[:, 1]
    return pr


def run(df, cols, miss, green, grid=None, fixed=None, verbose=True):
    """Leave-one-year-out, with l2 chosen inside each fold (or held fixed)."""
    pr = np.zeros(len(df))
    red = np.zeros(len(df))
    grn = np.zeros(len(df))
    picks = {}
    for y in sorted(df.year.unique()):
        tr = df[df.year != y]
        te = (df.year == y).values
        if fixed is not None:
            best, inner = fixed, inner_loyo(tr, cols, dict(PARAMS, l2_regularization=fixed))
        else:
            scored = []
            for l2 in grid:
                ip = inner_loyo(tr, cols, dict(PARAMS, l2_regularization=l2))
                scored.append((log_loss(tr["good"], np.clip(ip, 1e-6, 1 - 1e-6)), l2, ip))
            scored.sort(key=lambda r: r[0])
            _, best, inner = scored[0]
        picks[int(y)] = best
        m = HistGradientBoostingClassifier(**dict(PARAMS, l2_regularization=best))
        m.fit(tr[cols], tr["good"])
        pr[te] = m.predict_proba(df.loc[te, cols])[:, 1]
        g = tr["good"].values
        red[te] = np.quantile(inner[g == 1], miss)
        grn[te] = next((t for t in np.arange(0.5, 0.995, 0.01)
                        if (g[inner >= t].mean() if (inner >= t).sum() else 0) >= green), 0.995)
        if verbose:
            print(f"  {y}: l2={best}", flush=True)
    return pr, red, grn, picks


def table(df, pr, red, grn, label):
    good = df.good.values.astype(int)
    rows = []
    for name, mask in {"overall": np.ones(len(df), bool), **day_types(df)}.items():
        s = score(pr, good, (red, grn), mask)
        s["group"] = name
        s["log_loss"] = log_loss(good[mask], np.clip(pr[mask], 1e-6, 1 - 1e-6), labels=[0, 1])
        rows.append(s)
    out = pd.DataFrame(rows)[["group", "days", "red_miss", "green_right", "decided",
                              "right", "log_loss"]]
    print(f"\n{label}")
    print(out.round(4).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--live-features", action="store_true")
    a = ap.parse_args()

    df = in_season(pd.read_pickle(a.table), a.months)
    cols = base_features(df, exclude=(NOT_LIVE + BAND) if a.live_features else [])
    if a.live_features:
        check_live_inputs(cols, strict=True)
    good = df.good.values.astype(int)
    years = df.year.values.astype(int)
    print(f"{len(df)} days, {len(cols)} features; grid {GRID}; "
          f"live l2 = {PARAMS['l2_regularization']}")

    print("\nbaseline (live PARAMS)")
    pb, rb, gb, _ = run(df, cols, a.miss, a.green, fixed=PARAMS["l2_regularization"])
    print("\ncandidate (l2 chosen by inner leave-one-year-out)")
    pc, rc, gc, picks = run(df, cols, a.miss, a.green, grid=GRID)

    tb = table(df, pb, rb, gb, "BASELINE — live PARAMS")
    tc = table(df, pc, rc, gc, "CANDIDATE — nested l2")
    print(f"\nl2 chosen per held-out year: {picks}")

    b, c = tb.iloc[0], tc.iloc[0]
    print(f"\ndeltas (overall): red miss {c.red_miss - b.red_miss:+.4f}, "
          f"greens right {c.green_right - b.green_right:+.4f}, "
          f"decided {c.decided - b.decided:+.4f}, right {c.right - b.right:+.4f}, "
          f"log loss {c.log_loss - b.log_loss:+.4f}")

    rows = []
    for y in sorted(set(years)):
        m = years == y
        sb = score(pb, good, (rb, gb), m)
        sc = score(pc, good, (rc, gc), m)
        rows.append({"year": int(y), "days": int(m.sum()),
                     "d_red_miss": sc["red_miss"] - sb["red_miss"],
                     "d_green": sc["green_right"] - sb["green_right"],
                     "d_decided": sc["decided"] - sb["decided"],
                     "d_log_loss": log_loss(good[m], np.clip(pc[m], 1e-6, 1 - 1e-6), labels=[0, 1])
                     - log_loss(good[m], np.clip(pb[m], 1e-6, 1 - 1e-6), labels=[0, 1])})
    j = pd.DataFrame(rows)
    print("\nper held-out year (candidate - baseline)")
    print(j.round(4).to_string(index=False))
    n = len(j)
    for k, v in (("log loss better", int((j.d_log_loss < 0).sum())),
                 ("red miss not worse", int((j.d_red_miss <= 1e-9).sum())),
                 ("greens right not worse", int((j.d_green >= -1e-9).sum()))):
        print(f"  {k:24s} {v}/{n}  {'PASS' if v / n >= 0.6 else 'FAIL'}")


if __name__ == "__main__":
    main()
