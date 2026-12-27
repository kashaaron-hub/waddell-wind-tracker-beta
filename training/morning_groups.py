"""Candidate tables from the Oakland morning export (`<year>_morning.csv`, six seasons).

One group per table, the 12-15 rule: a table holding two candidate groups puts one of them in the
baseline, so `base_features` would score candidate against candidate.

    se   sfo_bfl_8am_mb, sfo_sck_8am_mb  -- SFO to Bakersfield / Stockton, the SOUTHEAST axis
                                            (WindWhys: air drawn toward Pacheco Pass and the
                                            valley). We hold no gradient running that way.
    sns  mry_sns_8am_mb                  -- Monterey to Salinas, the local coast-to-valley pull.
    wmc  sfo_wmc_5am_mb, sfo_wmc_8am_mb   -- SFO to Winnemucca, the Great Basin axis. Nothing we
                                             hold runs that way (max r 0.61 with any live input,
                                             0.21 with `grad`). Measured 12-24 on a 2023-26
                                             stand-in table only; this is the six-season test.
    inv  inversion_strength_c             -- the lid's strength. `inv_9am` exists but is NOT_LIVE.
    top  main_inversion_top_ft            -- top of the main inversion.

    python training/morning_groups.py --group wmc --out /tmp/ml/f9_wmc.pkl
"""
import argparse
import os
import sys

import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from depth_repair import morning  # noqa: E402

GROUPS = {"wmc": ["sfo_wmc_5am_mb", "sfo_wmc_8am_mb"],
          "inv": ["inversion_strength_c"],
          "top": ["main_inversion_top_ft"],
          # Queue item 17, the southeast pulls. Two groups, not one: the valley axis and the
          # local coast-to-Salinas pull are different mechanisms and the 12-15 rule wants one
          # candidate per table. 8am only -- the 5am legs would double the column count for the
          # same idea, and column count is itself a penalty.
          "se": ["sfo_bfl_8am_mb", "sfo_sck_8am_mb"],
          "sns": ["mry_sns_8am_mb"]}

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
    mo = morning(a.dat)
    out = t.merge(mo[["date"] + cols], on="date", how="left")
    assert len(out) == len(t)
    s = out[pd.to_datetime(out.date).dt.month.between(4, 9)]
    print(f"{a.out}: {len(out)} days, +{len(cols)} columns "
          f"({', '.join(f'{c} blank on {int(s[c].isna().sum())} of {len(s)}' for c in cols)})")
    out.to_pickle(a.out)
