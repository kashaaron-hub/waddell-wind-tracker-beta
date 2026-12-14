"""Compress the stored GOES fog grid into principal components (EOFs).

`fog.csv` on the `data` branch stores a full 8x10 grid at 0.1 degrees (column `grid`,
80 cells, ';'-separated) for every timestamp. Only four box averages reach the model.
This builds a per-day field -- the grid at 07:00 and 09:00 plus the 07->09 difference,
240 numbers -- and reduces it to leading components, so the model can read the shape of
the fog field instead of four hand-drawn boxes.

TESTED AND REJECTED 2026-12-14. See claude/model-scoreboard.md. Components 2-13
(PC1 is 0.95-correlated with the existing `g9_tot`, so it is dropped as redundant)
appeared to pass the scoreboard when the PCA was fitted across all six seasons, but
failed once the PCA was refitted inside each leave-one-year-out fold: red misses 6.1%
-> 6.3%, log loss 0.479 -> 0.493, accuracy held in only 3 of 6 years. The apparent gain
was the test year's own fog fields informing the components.

Kept for the method, and as the warning that goes with it: **any feature built by
fitting a transform across days must have that transform refitted per fold**, or the
scoreboard will report a gain that does not exist.

Usage: python training/fog_pca.py --data /path/to/data-branch --out fpc.pkl
"""
import argparse
import glob

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

HOURS = {"07": 7 * 60, "09": 9 * 60}
TOL_MIN = 30
CELLS = 80


def day_fields(data_dir):
    """Per-day fog field: grid at 07:00, at 09:00, and the 07->09 difference."""
    fog = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{data_dir}/*_fog.csv"))],
                    ignore_index=True)

    def vec(s):
        parts = str(s).split(";")
        if len(parts) != CELLS:
            return None
        try:
            return np.array([float(x) for x in parts])
        except ValueError:
            return None

    fog["v"] = fog["grid"].map(vec)
    fog = fog[fog.v.notna()]
    fog["mins"] = fog.time_pt.str[:2].astype(int) * 60 + fog.time_pt.str[3:5].astype(int)

    dates, rows = [], []
    for date, g in fog.groupby("date"):
        got = {}
        for key, target in HOURS.items():
            near = g.assign(dt=(g.mins - target).abs())
            near = near[near.dt <= TOL_MIN]
            if len(near):
                got[key] = near.sort_values("dt").v.iloc[0]
        if len(got) == len(HOURS):
            dates.append(date)
            rows.append(np.concatenate([got["07"], got["09"], got["09"] - got["07"]]))
    return dates, np.array(rows)


def components(X, n=13, drop_first=True):
    """Leading components of the fog field.

    Fit this on TRAINING days only -- see the rejection note above.
    `drop_first` leaves out PC1, which is near-identical to total fog cover.
    """
    p = PCA(n_components=n).fit(X)
    Z = p.transform(X)
    return (Z[:, 1:] if drop_first else Z), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="checkout of the data branch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=13)
    a = ap.parse_args()
    dates, X = day_fields(a.data)
    Z, p = components(X - X.mean(0), n=a.n)
    out = pd.DataFrame(Z, columns=[f"fpc{i + 2}" for i in range(Z.shape[1])])
    out.insert(0, "date", dates)
    out.to_pickle(a.out)
    print(f"{len(dates)} days, {X.shape[1]} cells, "
          f"{np.cumsum(p.explained_variance_ratio_)[-1]:.3f} variance in {a.n} components")


if __name__ == "__main__":
    main()
