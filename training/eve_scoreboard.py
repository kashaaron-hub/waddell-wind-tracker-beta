"""Score the trained evening model against WWF-NDF-1 on the same days.

NDF-1 is a hand-set formula: p = 0.5*persistence + 0.5*month_base + forecast_adjustment, where the
adjustment comes from the NWS hourly forecast. No NWS forecast archive exists, so the comparison
runs twice:
  ndf1_core   persistence + month base only (the two terms figures.py actually measures)
  ndf1_hrrr   the same, with the adjustment driven by the day-before HRRR NW peak at waddell_off,
              using NDF-1's own 12 / 8 kt steps -- a stand-in for the forecast term, and if anything
              a generous one, since HRRR is the better forecast.
Both are scored twice: on NDF-1's shipped 65/40 status lines, and on cutoffs fitted the same
leave-one-year-out way as the model's, so neither side gets an easier pass mark.

    python training/eve_scoreboard.py --table /tmp/ml/eve.pkl [--drop-prev-good]
"""
import argparse, os, sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
from scoreboard import base_features, loyo, loyo_cutoffs, score, thresholds, day_types  # noqa: E402
from waddell import figures as FG  # noqa: E402

P_GOOD, P_BAD = (FG.persistence()[0] or 0.70), (FG.persistence()[1] or 0.30)
MONTH = {m: (FG.month_good_rate(m) or 0.30) for m in range(1, 13)}


def ndf1(df, use_hrrr):
    """NDF-1's probability for each row, exactly as backend/waddell/models.py:ndf1 computes it."""
    out = np.zeros(len(df))
    mon = pd.to_datetime(df.date).dt.month.values
    for i, (pg, m) in enumerate(zip(df.prev_good.values, mon)):
        month_p = MONTH.get(int(m), 0.3)
        prior = month_p if np.isnan(pg) else (P_GOOD if pg else P_BAD)
        adj = 0.0
        if use_hrrr:
            peak = df["e_waddell_off_nw_max"].values[i]
            if np.isnan(peak):
                adj = 0.0
            elif peak >= 12:
                adj = +0.20
            elif peak >= 8:
                adj = +0.05
            elif peak > 0:
                adj = -0.15
            else:
                adj = -0.25
        out[i] = min(0.95, max(0.05, 0.5 * prior + 0.5 * month_p + adj))
    return out


def rule_cutoffs(pr, good, years, miss, green):
    """Cutoffs for a fixed rule, set from the other years only -- the rule itself needs no training."""
    red = np.zeros(len(pr)); grn = np.zeros(len(pr))
    for y in np.unique(years):
        tr, te = years != y, years == y
        r, g = thresholds(pr[tr], good[tr], miss=miss, green=green)
        red[te], grn[te] = r, g
    return red, grn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/eve.pkl")
    ap.add_argument("--drop-prev-good", action="store_true")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--days-from", default="", help="pkl whose dates to restrict to (fair same-days test)")
    a = ap.parse_args()
    df = pd.read_pickle(a.table)
    if a.days_from:
        keep = set(pd.read_pickle(a.days_from).date)
        df = df[df.date.isin(keep)].reset_index(drop=True)
    good = df.good.values.astype(int)
    years = df.year.values
    cols = base_features(df, exclude=["prev_good"] if a.drop_prev_good else [])
    if not a.drop_prev_good and "prev_good" not in cols:
        cols = cols + ["prev_good"]
    print(f"{len(df)} days, {len(cols)} evening inputs, prev_good "
          f"{'excluded' if a.drop_prev_good else 'included'}")

    pr_m = loyo(df, cols)
    th_m = loyo_cutoffs(df, cols, a.miss, a.green)
    cands = {"trained model": (pr_m, th_m)}
    for nm, uh in (("ndf1_core", False), ("ndf1_hrrr", True)):
        p = ndf1(df, uh)
        cands[nm + " (own 65/40 lines)"] = (p, (np.full(len(p), 0.40), np.full(len(p), 0.65)))
        cands[nm + " (fitted lines)"] = (p, rule_cutoffs(p, good, years, a.miss, a.green))

    rows = []
    groups = {"overall": np.ones(len(df), bool)}
    groups.update({f"year {y}": (years == y) for y in sorted(set(years))})
    for name, (pr, th) in cands.items():
        for gname, m in groups.items():
            rows.append({"model": name, "group": gname, **score(pr, good, th, m)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(out[out.group == "overall"].round(3).to_string(index=False))
    print()
    print(out[out.group != "overall"].pivot(index="group", columns="model", values="red_miss")
          .round(3).to_string())
    print()
    for name, (pr, _) in cands.items():
        print(f"log loss {name:34s} {log_loss(good, np.clip(pr, 1e-6, 1 - 1e-6)):.3f}")


if __name__ == "__main__":
    main()
