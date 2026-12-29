"""Do yellow days run more often when Ano Nuevo (069PG) has held NW for a full hour by 9am?

Scored on the calls riders actually get: the held-out hybrid statuses, eddy rule included, that train_hybrid.py writes.
The 68% / 42% split of 2026-12-25 came from a four-season model with six buoy inputs dropped; that model is not live.
Year-stratified shuffle for the p-value. The CSV is the owner's download and is not on any branch.

    python training/anonuevo_line.py --status /tmp/ml/hybrid_status.pkl --table /tmp/ml/f9_live.pkl --csv waddell_morning_inputs_v2_2023_2026.csv
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    for x in ("status", "table", "csv"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--perms", type=int, default=4000)
    a = ap.parse_args()
    s = pd.read_pickle(a.status)[["date", "status"]].assign(date=lambda d: d.date.astype(str))
    t = pd.read_pickle(a.table)[["date", "year", "good"]].assign(date=lambda d: d.date.astype(str))
    c = pd.read_csv(a.csv)[["date", "anonuevo_nw_by_9am"]].rename(columns={"anonuevo_nw_by_9am": "nw"})
    y = s.merge(t, on="date").merge(c, on="date")
    y = y[(y.status == "orange") & y.nw.notna()]
    gap = lambda g: g[y.nw == 1].mean() - g[y.nw == 0].mean()
    rng = np.random.default_rng(0)
    null = [gap(y.groupby("year").good.transform(lambda v: rng.permutation(v.values))) for _ in range(a.perms)]
    print(y.groupby("nw").good.agg(["size", "sum", "mean"]).round(3).to_string())
    print(y.groupby(["year", "nw"]).good.agg(["size", "sum"]).unstack().to_string())
    print(f"gap {gap(y.good):.3f}, p = {np.mean(np.array(null) >= gap(y.good)):.3f} ({a.perms} shuffles within year)")


if __name__ == "__main__":
    main()
