"""Candidate tables from the wide HRRR export (`<year>_hrrr_wide.csv`, six seasons, Apr-Sep).

Queue item 18, the WindWhys winds-aloft lead: **N-NE aloft = the big-eddy warning, NW aloft =
the early-start sign**. 925 mb is about 2,400 ft, inside the 1,000-3,000 ft band the lead names.

**The queue's data note was stale (corrected 2026-12-27): `_hrrr_wide` covers Apr-Sep in all six
seasons, not Aug-Sep.** No exporter run was needed.

Why this is not the 12-17 upper-level rejection, and not `residual_test.wide()`'s "wind aloft":
both of those project the vector onto the NW axis, which **cannot tell N from NE from NW** -- a
northerly and a north-easterly give nearly the same NW component, and that is exactly the
distinction the hypothesis rests on. The live model holds a NW projection at 850/700 over
`waddell_off` and at 925 over `b46012`; it holds no *direction* aloft anywhere.

    dir925  dir925_sin, dir925_cos -- the 9am 925 mb wind DIRECTION over waddell_off as a unit
                                      vector. Direction only: strength is deliberately left out,
                                      since NW-axis strength aloft is already tested and
                                      rejected, and column count is itself a penalty.

    python training/aloft_groups.py --group dir925 --out /tmp/ml/f9_dir925.pkl
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

GROUPS = {"dir925": ["dir925_sin", "dir925_cos"]}


def aloft(dat, point="waddell_off", level=925, valid_pt="09:00", kind="anl9"):
    """9am ANALYSIS direction aloft, one row per date. Analysis, not forecast: this is an
    observed-at-9am input for the 9am model, the same footing as the live surface readings."""
    x = pd.concat([pd.read_csv(f"{dat}/{y}_hrrr_wide.csv") for y in range(2021, 2027)])
    x = x[(x.point == point) & (x.level_mb == level) & (x.valid_pt == valid_pt)
          & (x["kind"] == kind)]
    assert len(x), "no rows: check point/level/valid_pt/kind against the wide export"
    g = x.groupby("date")[["u_kt", "v_kt"]].mean()
    # Unit vector of the direction the wind blows TOWARD; sign convention does not matter to a
    # tree, only that sin/cos separate N from NE from NW, which a single NW projection cannot.
    mag = np.hypot(g.u_kt, g.v_kt).replace(0, np.nan)
    out = pd.DataFrame({"dir925_sin": g.u_kt / mag, "dir925_cos": g.v_kt / mag})
    out.index = out.index.astype(str)
    return out.reset_index().rename(columns={"index": "date"})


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
    al = aloft(a.dat)
    out = t.merge(al[["date"] + cols], on="date", how="left")
    assert len(out) == len(t), "merge changed the row count"
    s = out[pd.to_datetime(out.date).dt.month.between(4, 9)]
    print(f"{a.out}: {len(out)} days, +{len(cols)} columns "
          f"({', '.join(f'{c} blank on {int(s[c].isna().sum())} of {len(s)}' for c in cols)})")
    by_year = s.assign(y=pd.to_datetime(s.date).dt.year).groupby("y")[cols[0]].apply(
        lambda v: int(v.isna().sum()))
    print("  in-season blanks by season:", dict(by_year))
    out.to_pickle(a.out)
