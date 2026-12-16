"""Recompute the `good` label (and `prev_good`) in the training tables from the truth traces.

`check_tables.py` says which rows disagree with the truth; this puts them right without a full
feature rebuild, which is blocked on the missing Oakland balloon export (queue item 16). It only
ever touches `good` and `prev_good` -- no feature column is read or written -- so the tables it
writes differ from their inputs in nothing else.

    python training/relabel.py --truth /tmp/tr --tables /tmp/ml [--write]

Without --write it reports what it would change and touches nothing.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_tables import LABEL_TABLES, label, truth_traces  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    want = {d: v for d, v in ((d, label(v)) for d, v in truth_traces(a.truth).items())
            if v is not None}
    total = 0
    for name in LABEL_TABLES:
        p = os.path.join(a.tables, name)
        if not os.path.exists(p):
            continue
        t = pd.read_pickle(p)
        key = pd.to_datetime(t["date"])
        iso = key.dt.strftime("%Y-%m-%d")
        new = iso.map(want)
        fix = new.notna() & (new.astype("Float64") != t["good"].astype("Float64"))
        changed = sorted(iso[fix])
        if fix.any():
            t.loc[fix, "good"] = new[fix].astype(t["good"].dtype)
        # prev_good is label(date - 1 day); only the day after a changed label can move
        pg = 0
        if "prev_good" in t.columns:
            lab = dict(zip(iso, t["good"]))
            prev = (key - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").map(lab)
            move = prev.notna() & (prev.astype("Float64") != t["prev_good"].astype("Float64"))
            pg = int(move.sum())
            if pg:
                t.loc[move, "prev_good"] = prev[move].astype(t["prev_good"].dtype)
        print(f"{name:<14} good: {len(changed)} changed{' ' + str(changed) if changed else ''}"
              f" · prev_good: {pg} changed")
        total += len(changed) + pg
        if a.write and (len(changed) or pg):
            t.to_pickle(p)
    print(("wrote" if a.write else "would change"), total, "values"
          + ("" if a.write else " -- rerun with --write"))


if __name__ == "__main__":
    main()
