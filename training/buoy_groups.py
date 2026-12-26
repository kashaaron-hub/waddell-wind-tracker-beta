"""Candidate tables for a buoy the model does not use, one group per table (the 12-15 rule).

Queue item 11a: NDBC **46092** (MBARI M1, mid-Monterey Bay) is live, has a 2021-2025 yearly
archive, and feeds no model. It is 27 miles south of Waddell and, unlike 46042 (offshore WNW of
Monterey), it sits *inside* the bay -- where southerly flow is the Ano Nuevo eddy's signature. So
it has a physical reason to work on a KIND of day rather than overall, which is why `subset_value`
on eddy days is part of its test and not an afterthought.

Columns are built by the same 9am-PT lookup `waddell.summer_ml.features` uses for every other
buoy (newest reading at or before 9am, no older than 90 minutes), so nothing here is a new
measurement convention.

    m1   46092_spd, 46092_nw      -- the shape every shipped buoy takes
    m1s  46092_spd, 46092_south   -- the eddy hypothesis stated as a flag, same as <station>_south

    python training/buoy_groups.py --group m1 --out /tmp/ml/f9_m1.pkl
"""
import argparse
import os
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
sys.path.insert(0, os.path.join(HERE, "summer_model"))
from waddell import summer_ml as SM            # noqa: E402
import shared_build as SB                      # noqa: E402

BID = "46092"
GROUPS = {"m1": [f"{BID}_spd", f"{BID}_nw"],
          "m1s": [f"{BID}_spd", f"{BID}_south"]}


def columns(years, dat, hour=9):
    """One row per day: the 9am reading from 46092, in the three shipped forms."""
    SB.D = dat
    rows = []
    for y in years:
        s = SM.Series(SB.buoy(y, BID))
        d = date(y, 3, 1)
        while d <= date(y, 9, 30):
            t = datetime(d.year, d.month, d.day, hour, 0, tzinfo=SM.PT).astimezone(timezone.utc)
            spd, row = s.get(t, 1, 90)
            dd = row[2] if row else None
            rows.append({
                "date": str(d),
                f"{BID}_spd": SM._nan(spd),
                f"{BID}_nw": SM._nw(spd, dd) if spd is not None and dd is not None else SM.NAN,
                f"{BID}_south": (float(dd is not None and 130 <= dd <= 220 and spd >= 5)
                                 if spd is not None and dd is not None else SM.NAN),
            })
            d += timedelta(1)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--table", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--dat", default="/tmp/dat")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cols = GROUPS[a.group]
    t = pd.read_pickle(a.table)
    t["date"] = t.date.astype(str)
    b = columns(sorted(t.year.unique()), a.dat)
    out = t.merge(b[["date"] + cols], on="date", how="left")
    assert len(out) == len(t), "merge changed the row count"
    s = out[pd.to_datetime(out.date).dt.month.between(4, 9)]
    print(f"{a.out}: {len(out)} days, +{len(cols)} columns "
          f"({', '.join(f'{c} blank on {int(s[c].isna().sum())} of {len(s)}' for c in cols)})")
    out.to_pickle(a.out)
