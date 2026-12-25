"""Score the REPAIRED marine_layer_ft against the broken one in the live 9am model.

`marine_layer_ft` (a live input) collapses "inversion at the ground" and "no base found" into a
floor value: 290 of 975 in-season days read <= 50 ft where two independent extractions of the same
balloon put genuine surface inversions at 9-12% of days (claude/marine-layer-bug-2026-12-25.md).
The repaired column comes from the new export (`<year>_morning.csv`, backend/sounding_history.py):

    surface inversion -> 0 ft (the lid really is at the ground)
    ok                -> lowest_inversion_base_ft (top of the marine layer)
    no inversion      -> NaN (there is no lid; a state, not a depth)
    missing           -> NaN

ONE THING CHANGES: the values inside one existing column. Same column names, same count, same days,
same labels, same nested leave-one-year-out cutoffs -- so this is not an --add/--drop comparison and
scoreboard.main() cannot express it. Everything else is scoreboard's own machinery.

    python training/depth_repair.py                      # value swap only
    python training/depth_repair.py --status             # ... and add the sounding-status column
    python training/depth_repair.py --drop-depth         # drop the broken column instead of fixing it
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from scoreboard import (BAND, NOT_LIVE, base_features, day_types, loyo,  # noqa: E402
                        loyo_cutoffs, score, verdict)

STATUS_CODE = {"ok": 0, "surface inversion": 1, "no inversion": 2, "missing": 3}


def morning(dat="/tmp/dat", years=range(2021, 2027)):
    mo = pd.concat([pd.read_csv(f"{dat}/{y}_morning.csv") for y in years], ignore_index=True)
    mo["date"] = mo.date.astype(str)
    return mo


def repaired(mo):
    """marine_layer_ft as it should have been, per the definitions above."""
    d = pd.Series(np.nan, index=mo.index)
    ok = mo.sounding == "ok"
    d[ok] = mo.loc[ok, "lowest_inversion_base_ft"]
    d[mo.sounding == "surface inversion"] = 0.0
    return d


def load(table="/tmp/ml/f9_live.pkl", dat="/tmp/dat"):
    t = pd.read_pickle(table)
    t["date"] = t.date.astype(str)
    t = t[pd.to_datetime(t.date).dt.month.between(4, 9)].reset_index(drop=True)
    mo = morning(dat)
    mo["depth_fix"] = repaired(mo)
    mo["sounding_status"] = mo.sounding.map(STATUS_CODE)
    t = t.merge(mo[["date", "depth_fix", "sounding_status"]], on="date", how="left")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--dat", default="/tmp/dat")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--status", action="store_true", help="also give the new arm the status column")
    ap.add_argument("--drop-depth", action="store_true", help="new arm has no depth column at all")
    ap.add_argument("--seed-noise", type=int, default=0, help="unused; kept for symmetry with null_check")
    a = ap.parse_args()

    t = load(a.table, a.dat)
    cols = base_features(t, exclude=BAND + NOT_LIVE + ["depth_fix", "sounding_status"])
    assert "marine_layer_ft" in cols, "baseline has no marine_layer_ft"

    old = t[cols].copy()
    new = t[cols].copy()
    if a.drop_depth:
        new = new.drop(columns=["marine_layer_ft"])
    else:
        new["marine_layer_ft"] = t["depth_fix"].values
    if a.status:
        new["sounding_status"] = t["sounding_status"].values

    print(f"days {len(t)}  features old {old.shape[1]} new {new.shape[1]}")
    o, n = t.marine_layer_ft, t.depth_fix
    print(f"broken: blank {o.isna().sum()}, <=50ft {(o <= 50).sum()}  |  "
          f"repaired: blank {n.isna().sum()}, ==0ft {(n == 0).sum()}  |  "
          f"values changed on {int((o.fillna(-1) != n.fillna(-1)).sum())} of {len(t)} days")

    good = t.good.values.astype(int)
    fo = t[list(old.columns)].assign(**{c: old[c] for c in old})
    frames = {}
    for label, X in (("old", old), ("new", new)):
        d = t[["date", "year", "good"]].join(X)
        frames[label] = (d, list(X.columns))
    pr, th = {}, {}
    for label, (d, c) in frames.items():
        pr[label] = loyo(d, c)
        th[label] = loyo_cutoffs(d, c, a.miss, a.green)

    groups = {"overall": np.ones(len(t), bool), **day_types(t)}
    groups.update({f"year {y}": (t.year == y).values for y in sorted(t.year.unique())})
    rows = []
    for name, m in groups.items():
        for label in ("old", "new"):
            rows.append({"group": name, "model": label, **score(pr[label], good, th[label], m)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(out.round(3).to_string(index=False))
    ll = (log_loss(good, pr["old"]), log_loss(good, pr["new"]))
    print(f"log loss old {ll[0]:.4f} new {ll[1]:.4f}")
    passed, why = verdict(out, miss=a.miss, green=a.green)
    print("PASS" if passed else "FAIL", why)
    return out


if __name__ == "__main__":
    main()
