"""Anatomy of the misses: out-of-fold the live model, then group what it got wrong.

Added 2026-12-19 on the user's standing direction ("search misses-first, not input-first").
The point is NOT to score anything. It is to find out whether the days the model gets
wrong share a signature, because a signature names the missing variable and a scatter
of unrelated days says the opposite and is the more important finding.

Every prediction here is out-of-fold (each year predicted by a model trained on the
other five) and every cutoff is nested inside the training years, exactly as
scoreboard.py does it -- so the misses are real misses, not training residuals.

Usage:
  python training/miss_anatomy.py --table /tmp/ml/f9_lag2.pkl --live-features \
      --miss 0.06 --green 0.94 --out /tmp/misses.csv
"""
import argparse

import numpy as np
import pandas as pd

from scoreboard import NOT_LIVE, BAND, base_features, loyo, loyo_cutoffs


def signatures(df):
    """Candidate groupings. Each is a boolean column -- a hypothesis about why a day is hard."""
    d = pd.to_datetime(df.date)
    s = pd.DataFrame(index=df.index)
    s["eddy morning"] = ((df.KHAF_south > 0.5) | (df["46042_nw"] < 0)).values
    s["deep marine layer"] = (df.marine_layer_ft > df.marine_layer_ft.median()).values
    s["foggy coast 9am"] = (df.fog_coast_09 > df.fog_coast_09.median()).values
    s["weak gradient"] = (df.grad < df.grad.median()).values
    s["gradient falling"] = (df.grad_trend < 0).values
    s["offshore flow (Waddell NW<0)"] = (df.h_waddell_nw < 0).values
    s["cool valley"] = (df.KLVK_t < df.KLVK_t.median()).values
    s["HMB southerly"] = (df.KHAF_south > 0.5).values
    s["buoy 46012 missing"] = df["46012_spd"].isna().values
    s["after a bad day"] = (df.prev_good == 0).values if "prev_good" in df else np.zeros(len(df), bool)
    s["spring (Apr-Jun 15)"] = (d.dt.dayofyear < 167).values
    s["Sep"] = (d.dt.month == 9).values
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--live-features", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    excl = (NOT_LIVE + BAND) if a.live_features else []
    cols = base_features(df, exclude=excl)
    good = df.good.values.astype(int)

    pr = loyo(df, cols)
    red, grn = loyo_cutoffs(df, cols, a.miss, a.green)

    called_red = pr < red
    called_green = pr >= grn
    missed_good = called_red & (good == 1)
    wrong_green = called_green & (good == 0)

    print(f"days {len(df)}  good {good.sum()}  features {len(cols)}")
    print(f"missed good days (called red, was good): {missed_good.sum()} "
          f"= {missed_good.sum()/good.sum():.1%} of good days")
    print(f"wrong greens (called green, was bad):    {wrong_green.sum()} "
          f"= {wrong_green.sum()/max(called_green.sum(),1):.1%} of greens")

    sig = signatures(df)
    for label, mask in (("MISSED GOOD", missed_good), ("WRONG GREEN", wrong_green)):
        n = mask.sum()
        if not n:
            continue
        print(f"\n== {label} ({n} days) -- share carrying each signature vs its base rate ==")
        rows = []
        for c in sig.columns:
            v = sig[c].values
            share = v[mask].mean()
            base = v.mean()
            # how many of the misses would a feature addressing this group cover
            rows.append({"signature": c, "of misses": f"{share:.1%}",
                         "days": int(v[mask].sum()),
                         "base rate": f"{base:.1%}",
                         "lift": round(share / base, 2) if base else np.nan})
        r = pd.DataFrame(rows).sort_values("days", ascending=False)
        print(r.to_string(index=False))

    if a.out:
        o = df.loc[missed_good | wrong_green, ["date", "year", "good"]].copy()
        o["prob"] = pr[missed_good | wrong_green].round(3)
        o["kind"] = np.where(missed_good[missed_good | wrong_green], "missed good", "wrong green")
        o = pd.concat([o.reset_index(drop=True),
                       sig.loc[missed_good | wrong_green].reset_index(drop=True)], axis=1)
        o.to_csv(a.out, index=False)
        print(f"\nwrote {a.out} ({len(o)} rows)")


if __name__ == "__main__":
    main()
