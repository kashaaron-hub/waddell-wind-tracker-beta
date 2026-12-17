"""How much does the scoreboard move when nothing is added? Measure it, then judge against it.

Adding ONE column of pure random noise to the 9am table changes every headline figure by
about as much as a real candidate does, because the extra column perturbs the binning and
the split choices in every fold. Measured on 12 seeds, 975 summer days, live features,
live cutoffs (baseline in brackets):

    red miss      0.056-0.064  (0.062)      greens right  0.931-0.952  (0.943)
    decided       0.758-0.782  (0.775)      right         0.874-0.888  (0.878)
    log loss      0.323-0.335  (0.328)

One of the twelve passed the whole rule. **A single-run PASS is therefore not evidence,
and neither is a single-run FAIL on a margin of a point or two.** A candidate has to beat
this spread, not the baseline.

Note the null mean log loss is 0.330, WORSE than the 0.328 baseline: a junk column costs
about 0.002. So a candidate's log loss belongs against the null mean, not the baseline --
comparing to the baseline understates a real gain by that much.

Usage:
  python training/null_check.py --table /tmp/ml/f9_lag2.pkl --seeds 12 \
      --live-features --miss 0.06 --green 0.94
  python training/null_check.py ... --judge red=0.056,grn=0.948,dec=0.778,rgt=0.885,ll=0.319
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoreboard as S  # noqa: E402

KEYS = ("red", "grn", "dec", "rgt", "ll")
LABEL = {"red": "red miss", "grn": "greens right", "dec": "decided",
         "rgt": "right", "ll": "log loss"}
# Lower is better for these; higher is better for the rest.
LOWER_BETTER = {"red", "ll"}


def one_run(df, cols, seed, miss, green, n_cols=1):
    d = df.copy()
    rs = np.random.RandomState(seed)
    names = [f"_noise{i}" for i in range(n_cols)]
    for nm in names:
        d[nm] = rs.normal(size=len(d))
    c = cols + names
    good = d.good.values.astype(int)
    pr = S.loyo(d, c)
    th = S.loyo_cutoffs(d, c, miss, green)
    s = S.score(pr, good, th, np.ones(len(d), bool))
    return {"red": s["red_miss"], "grn": s["green_right"], "dec": s["decided"],
            "rgt": s["right"], "ll": log_loss(good, pr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--cols", type=int, default=1,
                    help="noise columns per run; match the candidate's column count")
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.05)
    ap.add_argument("--green", type=float, default=0.90)
    ap.add_argument("--live-features", action="store_true")
    ap.add_argument("--drop", default="",
                    help="candidate columns to remove before measuring the floor. The null "
                         "baseline must NOT contain the candidate: if it does, this measures "
                         "candidate+noise against candidate and the gain vanishes silently "
                         "(2026-12-17).")
    ap.add_argument("--judge", default="",
                    help="candidate figures to place against the null, e.g. red=0.056,ll=0.319")
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    drop = [c for c in a.drop.split(",") if c]
    missing = [c for c in drop if c not in df.columns]
    if missing:
        raise SystemExit(f"--drop names columns the table does not have: {missing}")
    df = df.drop(columns=drop)
    excl = (S.NOT_LIVE + S.BAND) if a.live_features else []
    cols = S.base_features(df, exclude=excl)
    if drop:
        print(f"dropped {len(drop)} candidate column(s) before measuring the floor: "
              f"{', '.join(drop)}")

    good = df.good.values.astype(int)
    pr = S.loyo(df, cols)
    th = S.loyo_cutoffs(df, cols, a.miss, a.green)
    s = S.score(pr, good, th, np.ones(len(df), bool))
    base = {"red": s["red_miss"], "grn": s["green_right"], "dec": s["decided"],
            "rgt": s["right"], "ll": log_loss(good, pr)}

    runs = [one_run(df, cols, seed, a.miss, a.green, a.cols)
            for seed in range(1, a.seeds + 1)]
    print(f"{len(df)} days, {len(cols)} features, {a.seeds} null seeds, "
          f"{a.cols} noise column(s) per run")
    print(f"{'':14s} {'baseline':>9s} {'null mean':>10s} {'sd':>8s} {'null range':>16s}")
    null = {}
    for k in KEYS:
        v = np.array([r[k] for r in runs])
        null[k] = v
        print(f"{LABEL[k]:14s} {base[k]:9.4f} {v.mean():10.4f} {v.std(ddof=1):8.4f}"
              f" {v.min():7.3f}-{v.max():.3f}")

    if a.judge:
        cand = {p.split("=")[0]: float(p.split("=")[1]) for p in a.judge.split(",") if p}
        print("\ncandidate against the null:")
        for k, x in cand.items():
            v = null[k]
            z = (x - v.mean()) / v.std(ddof=1)
            if x < v.min() or x > v.max():
                good_side = (x < v.min()) if k in LOWER_BETTER else (x > v.max())
                verdict = "OUTSIDE null, " + ("better" if good_side else "WORSE")
            else:
                verdict = "inside null -- not evidence"
            print(f"  {LABEL[k]:14s} {x:7.3f}  z {z:+5.2f}  {verdict}")


if __name__ == "__main__":
    main()
