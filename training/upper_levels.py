"""975 mb / surface wind ratio from the HRRR pressure-level export (queue item 9).

The forecaster's hand correction is about the wind ~1,000 ft up: when the air just
above the surface is already moving hard from the northwest, there is momentum to
mix down once the surface layer destabilises, and the model only ever sees the
surface. The 2026-12-16 probe established that 975 mb -- not 925 -- is the ~1,000 ft
level at Waddell (925 mb is about 2,650 ft).

Columns (2, deliberately -- match null_check --cols 2):
    p975_spd    wind speed at 975 mb over waddell_off, knots
    p975_ratio  that divided by the HRRR surface speed at the same point

Both come from `anl9` at lag=2, i.e. the 07:00 run's F02 valid 09:00, which is
published before the 9am call -- the same vintage the live h_* columns use.

The ratio is fixed arithmetic on one day's own inputs, so it is safe as a plain
--add under the 2026-12-14 per-fold rule.

    python training/upper_levels.py --table /tmp/ml/f9_lag2.pkl --data /tmp/dat \
        --out /tmp/ml/f9_p975.pkl
"""
import argparse
import glob
import os

import pandas as pd

FLOOR = 2.0   # knots; below this the surface wind is calm and the ratio is meaningless


def load_levels(data_dir, point="waddell_off", level=975, kind="anl9", valid="09:00"):
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*_hrrr_prs.csv"))):
        if "probe" in os.path.basename(f):
            continue
        d = pd.read_csv(f)
        d = d[(d.point == point) & (d.level_mb == level)
              & (d.kind == kind) & (d.valid_pt == valid)]
        frames.append(d[["date", "spd_kt"]])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    return out.rename(columns={"spd_kt": "p975_spd"}).drop_duplicates("date")


def add_upper(df, data_dir, surf_col="h_waddell_off_spd"):
    lv = load_levels(data_dir)
    key = pd.to_datetime(df["date"]).dt.date
    df = df.copy()
    df["p975_spd"] = key.map(dict(zip(lv.date, lv.p975_spd)))
    surf = df[surf_col].astype(float)
    df["p975_ratio"] = df["p975_spd"] / surf.where(surf >= FLOOR)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = add_upper(pd.read_pickle(a.table), a.data)
    df.to_pickle(a.out)
    print(df[["p975_spd", "p975_ratio"]].describe().round(3).to_string())
    cov = df["p975_spd"].notna()
    print("days with 975 mb:", int(cov.sum()), "of", len(df))
    print("by month:", df.loc[cov, "date"].astype(str).str[5:7].value_counts().sort_index().to_dict())
    print("written", a.out)


if __name__ == "__main__":
    main()
