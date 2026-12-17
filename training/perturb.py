"""Leave-one-column-out variants of a mean-of-columns feature (the 2026-12-17 rule).

A candidate has to beat the noise floor AND survive a perturbation that changes
nothing physical. Froude cleared the floor at z = +4.66 and still died here: rebuilt
on an upstream wind correlated 0.9988 its whole gain vanished, because the gain lived
in a hard 0.5-1.0 threshold that flips on one day in seven.

For a feature that is the mean of several station columns, the natural perturbation is
to drop one station at a time: same quantity, slightly noisier estimate. A real signal
degrades gradually and never reverses sign; an artifact is a coin flip.

    python training/perturb.py --raw /tmp/ml/dew_raw.pkl --base /tmp/ml/f9_lag2.pkl \
        --cols dwp_KSAC,dwp_KMOD,dwp_KLVK,dwp_KSJC,dwp_KSNS --name dwp_valley \
        --out-prefix /tmp/ml/f9_dwp_

then score each written table with scoreboard.py --add <name>, and read the spread of
the headline figure across variants against the column-matched null range.
"""
import argparse

import numpy as np
import pandas as pd


def variants(base, raw, cols, name):
    """Yield (label, table) for the full mean and each leave-one-column-out mean."""
    raw = raw.copy()
    raw["_k"] = raw["date"].astype(str)
    lut = {r["_k"]: [r[c] for c in cols] for _, r in raw.iterrows()}
    keys = base["date"].astype(str).tolist()

    def table(keep_idx):
        t = base.copy()
        t[name] = [np.nanmean([lut[k][i] for i in keep_idx]) if k in lut else np.nan
                   for k in keys]
        return t

    yield "full", table(range(len(cols)))
    for j, c in enumerate(cols):
        yield "no" + c.split("_")[-1], table([i for i in range(len(cols)) if i != j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="table holding the per-column values and date")
    ap.add_argument("--base", required=True, help="the feature table to add the mean to")
    ap.add_argument("--cols", required=True, help="comma-separated columns to average")
    ap.add_argument("--name", required=True, help="name of the averaged feature")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()

    base = pd.read_pickle(a.base)
    raw = pd.read_pickle(a.raw)
    cols = a.cols.split(",")
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise SystemExit(f"--cols names columns --raw does not have: {missing}")

    for label, t in variants(base, raw, cols, a.name):
        p = f"{a.out_prefix}{label}.pkl"
        t.to_pickle(p)
        print(f"{label:10s} coverage {t[a.name].notna().mean():.3f}  -> {p}")
    print(f"\nnow: for each table, scoreboard.py --add {a.name} --live-features "
          f"--miss 0.06 --green 0.94")


if __name__ == "__main__":
    main()
