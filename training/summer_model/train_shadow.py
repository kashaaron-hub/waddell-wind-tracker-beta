"""Train the shadow summer models (9am call) on the shared-code table and save backend/waddell/summer_ml.joblib.

    python training/summer_model/train_shadow.py --table /tmp/ml/f9_live.pkl   # from live_table.py

Variants: "base" (all inputs) and "band" (+ band closeness). Thresholds come from the leave-one-year-out test:
red below the chance that misses 5% of good days, green from the lowest chance where ≥ 90% of calls were good.

**Regularisation is chosen here, not inherited (2026-12-21).** The live PARAMS (l2 = 1) over-fit:
`training/nested_hp.py` showed log loss 0.3193 -> 0.2865, better in 5 of 6 held-out years, with the
l2 picked inside each fold so no year informed its own setting. At deploy time there is no held-out
year, so the choice is made the way the cutoffs already are -- by a leave-one-year-out across all
six seasons -- and recorded in the bundle as `l2`. See `more-days-rejected-2026-12-21.md`.
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoreboard import PARAMS, base_features, loyo, thresholds  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "backend", "waddell", "summer_ml.joblib")
BAND = ["band_ratio", "band_diff"]
# inputs that are not reliably available live (2026-12-02): inversion came from a private station in history;
# Watsonville wind, San Carlos direction and SF / Santa Cruz water temps drop out of the live feeds.
# Dropping them passed the scoreboard (same or slightly better).
MISS = 0.06          # 2026-12-11: both error rates set to 6%, the knee of the curve (below 4% yellow explodes).
GREEN_RIGHT = 0.94   # May-Aug: 5.2% of good days called red, 5.0% of greens wrong, 78% of good days green at 9am.
NOT_LIVE = ["inv_9am", "KWVI_spd", "KWVI_nw", "KWVI_south", "KSQL_nw", "wt_sf", "wt_sc"]
# Kept in step with training/nested_hp.py. Coarse and one-axis on purpose: a wide grid searched
# here would re-introduce the multiplicity the per-fold nesting was built to remove.
L2_GRID = [1.0, 5.0, 20.0, 50.0]


def pick_l2(df, cols, grid=L2_GRID):
    """Choose l2 by leave-one-year-out log loss over every season, as the cutoffs are chosen.

    Deploy time has no held-out year, so this pools -- exactly the trade `thresholds()` already
    makes below. The honest per-fold measurement of what this buys lives in nested_hp.py; this
    function only has to reproduce that choice for shipping.
    """
    g = df.good.values.astype(int)
    out = []
    for l2 in grid:
        pr = loyo(df, cols, params=dict(PARAMS, l2_regularization=l2))
        out.append((log_loss(g, np.clip(pr, 1e-6, 1 - 1e-6)), l2, pr))
    out.sort(key=lambda r: r[0])
    for ll, l2, _ in sorted(out, key=lambda r: r[1]):
        print(f"    l2={l2:<5} leave-one-year-out log loss {ll:.4f}"
              + ("   <- chosen" if l2 == out[0][1] else ""))
    return out[0][1], out[0][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    a = ap.parse_args()
    df = pd.read_pickle(a.table)
    df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
    g = df.good.values.astype(int)
    base = base_features(df, exclude=BAND + NOT_LIVE)
    bundle = {"trained_on": f"{df.date.min()}..{df.date.max()} ({len(df)} days, Apr–Sep)", "variants": {}}
    for name, cols in (("base", base), ("band", base + BAND)):
        print(f"  {name}: choosing regularisation")
        l2, pr = pick_l2(df, cols)
        params = dict(PARAMS, l2_regularization=l2)
        red, grn = thresholds(pr, g, miss=MISS, green=GREEN_RIGHT)
        # eddy days (southerly at Half Moon Bay airport or Monterey Bay buoy at 9am): the main red line misses ~30% of
        # their good days. Separate red line that misses ≤10% of good eddy days; no green on eddy days (2026-12-07).
        ed = ((df.KHAF_south > 0.5) | (df["46042_nw"] < 0)).values
        pe, ge = pr[ed], g[ed]
        ok = [c for c in np.unique(pe) if (pe[ge == 1] < c).mean() <= 0.10]
        red_eddy = float(max(ok)) if ok else 0.0
        m = HistGradientBoostingClassifier(**params).fit(df[cols], df.good)
        test = {"right": float(((pr >= 0.5) == g).mean()),
                "red_miss": float(((pr < red) & (g == 1)).sum() / g.sum()),
                "green_right": float(g[pr >= grn].mean()),
                "decided": float(((pr < red) | (pr >= grn)).mean())}
        # honest displayed chance: raw model chances are too extreme (says 16% → 39% good, 84% → 70%); map them to
        # how often such days really turned good (isotonic on the leave-one-year-out chances). Calls use the raw chance.
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995).fit(pr, g)
        bundle["variants"][name] = {"model": m, "columns": cols, "red_below": float(red), "green_from": float(grn),
                                    "red_below_eddy": red_eddy, "test": test, "l2": float(l2),
                                    "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()]}
        print(name, len(cols), "inputs", "l2", l2, {k: round(v, 3) for k, v in test.items()}, "red<", round(red, 3), "green>=", round(grn, 3), "eddy red<", round(red_eddy, 3))
    joblib.dump(bundle, OUT, compress=3)
    print("saved", os.path.abspath(OUT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
