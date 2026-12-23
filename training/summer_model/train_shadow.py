"""Train the shadow summer models (9am call) on the shared-code table and save backend/waddell/summer_ml.joblib.

    python training/summer_model/train_shadow.py --table /tmp/ml/f9_live.pkl   # from live_table.py

Variants: "base" (all inputs) and "band" (+ band closeness). Thresholds come from the leave-one-year-out test:
red below the chance that misses 5% of good days, green from the lowest chance where ≥ 90% of calls were good.

Regularisation comes from scoreboard.PARAMS. Do not pick it here by raw log loss: that is how l2 = 20
shipped on 2026-12-21, and the page shows the chance AFTER the isotonic step, where it gained nothing.
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, "..", "..", "backend")]
from scoreboard import PARAMS, base_features, loyo, thresholds  # noqa: E402
from waddell.ndf2 import BEACH_COLS  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "backend", "waddell", "summer_ml.joblib")
BAND = ["band_ratio", "band_diff"]
# inputs that are not reliably available live (2026-12-02): inversion came from a private station in history;
# Watsonville wind, San Carlos direction and SF / Santa Cruz water temps drop out of the live feeds.
# Dropping them passed the scoreboard (same or slightly better).
MISS = 0.06          # 2026-12-11: both error rates set to 6%, the knee of the curve (below 4% yellow explodes).
GREEN_RIGHT = 0.94   # May-Aug: 5.2% of good days called red, 5.0% of greens wrong, 78% of good days green at 9am.
NOT_LIVE = ["inv_9am", "KWVI_spd", "KWVI_nw", "KWVI_south", "KSQL_nw", "wt_sf", "wt_sc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    a = ap.parse_args()
    df = pd.read_pickle(a.table)
    df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
    g = df.good.values.astype(int)
    base = base_features(df, exclude=BAND + NOT_LIVE)
    bundle = {"trained_on": f"{df.date.min()}..{df.date.max()} ({len(df)} days, Apr–Sep)", "variants": {}}
    morning = [c for c in base if c.startswith(("me_", "mx_")) or (c.startswith("h_") and c != "h_eve_nw_mean")]
    bundle["fallbacks"] = {}
    # Stand-ins for an HRRR outage (summer_ml.hrrr_fallback picks one): the same recipe without the dead inputs.
    for name, cols, into in (("base", base, "variants"), ("band", base + BAND, "variants"),
                             ("plain", [c for c in base if not c.startswith("mx_")], "variants"),
                             ("no_morning_run", [c for c in base if c not in morning], "fallbacks"),
                             ("no_hrrr", [c for c in base if c not in morning + ["h_eve_nw_mean"]], "fallbacks"),
                             # the beach gridpoint alone, keeping the other 12 (2026-12-23)
                             ("no_beach_point", [c for c in base if c not in BEACH_COLS], "fallbacks")):
        l2, pr = PARAMS["l2_regularization"], loyo(df, cols)
        red, grn = thresholds(pr, g, miss=MISS, green=GREEN_RIGHT)
        # eddy days (southerly at Half Moon Bay airport or Monterey Bay buoy at 9am): the main red line misses ~30% of
        # their good days. Separate red line that misses ≤10% of good eddy days; no green on eddy days (2026-12-07).
        ed = ((df.KHAF_south > 0.5) | (df["46042_nw"] < 0)).values
        pe, ge = pr[ed], g[ed]
        ok = [c for c in np.unique(pe) if (pe[ge == 1] < c).mean() <= 0.10]
        red_eddy = float(max(ok)) if ok else 0.0
        m = HistGradientBoostingClassifier(**PARAMS).fit(df[cols], df.good)
        test = {"right": float(((pr >= 0.5) == g).mean()),
                "red_miss": float(((pr < red) & (g == 1)).sum() / g.sum()),
                "green_right": float(g[pr >= grn].mean()),
                "decided": float(((pr < red) | (pr >= grn)).mean())}
        # honest displayed chance: raw model chances are too extreme (says 16% → 39% good, 84% → 70%); map them to
        # how often such days really turned good (isotonic on the leave-one-year-out chances). Calls use the raw chance.
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995).fit(pr, g)
        bundle[into][name] = {"model": m, "columns": cols, "red_below": float(red), "green_from": float(grn),
                                    "red_below_eddy": red_eddy, "test": test, "l2": float(l2),
                                    "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()]}
        print(name, len(cols), "inputs", "l2", l2, {k: round(v, 3) for k, v in test.items()}, "red<", round(red, 3), "green>=", round(grn, 3), "eddy red<", round(red_eddy, 3))
    bundle["fallbacks"]["no_extras"] = bundle["variants"]["plain"]      # also the previous version, kept as a challenger
    joblib.dump(bundle, OUT, compress=3)
    print("saved", os.path.abspath(OUT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
