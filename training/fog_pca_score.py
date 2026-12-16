"""Score the fog-field PCA candidate with the PCA refitted inside every fold.

The 2026-12-14 rejection was measured with a throwaway script that was never committed,
so the verdict could not be reproduced -- and it had to be, because the labels it was
measured on turned out to be 5% wrong (see claude/reread-2026-12-15.md). This is that
script, kept.

Why it cannot be a plain `scoreboard.py --add`: the components are fitted across days.
Handing `scoreboard.py` a precomputed `fpc*` column lets the held-out year help define
the feature it is then scored with, which is exactly the false PASS the standing rule
warns about. Here the PCA is fitted on the training years of each fold and the held-out
year is only transformed -- including inside the nested run that sets the cutoffs.

Usage:
  python training/fog_pca_score.py --table /tmp/ml/f9_lag2.pkl --data /tmp/dat \
      --live-features --miss 0.06 --green 0.94
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fog_pca  # noqa: E402
import scoreboard as S  # noqa: E402


def fold_pca(Xtr, Xte, n, drop_first=True):
    """Fit on the training days only; transform both."""
    mu = Xtr.mean(0)
    p = PCA(n_components=n).fit(Xtr - mu)
    a, b = p.transform(Xtr - mu), p.transform(Xte - mu)
    return (a[:, 1:], b[:, 1:]) if drop_first else (a, b)


def loyo_pca(df, cols, X, n):
    pr = np.zeros(len(df))
    for y in df.year.unique():
        tr, te = (df.year != y).values, (df.year == y).values
        Ztr, Zte = fold_pca(X[tr], X[te], n)
        A = np.hstack([df.loc[tr, cols].values, Ztr])
        B = np.hstack([df.loc[te, cols].values, Zte])
        m = HistGradientBoostingClassifier(**S.PARAMS).fit(A, df.loc[tr, "good"])
        pr[te] = m.predict_proba(B)[:, 1]
    return pr


def loyo_cutoffs_pca(df, cols, X, n, miss, green):
    red = np.zeros(len(df))
    grn = np.zeros(len(df))
    for y in df.year.unique():
        tr = (df.year != y).values
        sub = df.loc[tr].reset_index(drop=True)
        Xs = X[tr]
        inner = np.zeros(len(sub))
        for y2 in sub.year.unique():
            itr, ite = (sub.year != y2).values, (sub.year == y2).values
            Ztr, Zte = fold_pca(Xs[itr], Xs[ite], n)
            A = np.hstack([sub.loc[itr, cols].values, Ztr])
            B = np.hstack([sub.loc[ite, cols].values, Zte])
            m = HistGradientBoostingClassifier(**S.PARAMS).fit(A, sub.loc[itr, "good"])
            inner[ite] = m.predict_proba(B)[:, 1]
        r, g = S.thresholds(inner, sub.good.values.astype(int), miss=miss, green=green)
        te = (df.year == y).values
        red[te], grn[te] = r, g
    return red, grn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--data", required=True, help="checkout of the data branch")
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.05)
    ap.add_argument("--green", type=float, default=0.90)
    ap.add_argument("--live-features", action="store_true")
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)

    dates, Xall = fog_pca.day_fields(a.data)
    idx = {d: i for i, d in enumerate(dates)}
    keep = df.date.map(lambda d: d in idx).values
    dropped = int((~keep).sum())
    df = df[keep].reset_index(drop=True)
    X = Xall[[idx[d] for d in df.date]]

    excl = (S.NOT_LIVE + S.BAND) if a.live_features else []
    cols = S.base_features(df, exclude=excl)
    good = df.good.values.astype(int)

    base = S.loyo(df, cols)
    tb = S.loyo_cutoffs(df, cols, a.miss, a.green)
    cand = loyo_pca(df, cols, X, a.n)
    tc = loyo_cutoffs_pca(df, cols, X, a.n, a.miss, a.green)

    rows = []
    groups = {"overall": np.ones(len(df), bool), **S.day_types(df)}
    groups.update({f"year {y}": (df.year == y).values for y in sorted(df.year.unique())})
    for name, m in groups.items():
        for label, pr, th in (("old", base, tb), ("new", cand, tc)):
            rows.append({"group": name, "model": label, **S.score(pr, good, th, m)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(f"{len(df)} days with a fog field ({dropped} dropped), "
          f"features: old {len(cols)}, new {len(cols)} + {a.n - 1} components")
    print(out.round(3).to_string(index=False))
    print(f"log loss old {log_loss(good, base):.3f} new {log_loss(good, cand):.3f}")
    passed, why = S.verdict(out, miss=a.miss, green=a.green)
    print("PASS" if passed else "FAIL", why)


if __name__ == "__main__":
    main()
