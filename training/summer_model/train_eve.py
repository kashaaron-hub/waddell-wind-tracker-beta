"""Train WWF-NDF-2, the evening next-day model, and save backend/waddell/ndf2.joblib.

    python training/summer_model/eve_table.py --truth /tmp/tr --out /tmp/ml/eve.pkl
    python training/summer_model/train_eve.py --table /tmp/ml/eve.pkl

Approved by the user 2026-12-22 to replace WWF-NDF-1's heuristic as the evening call, with NDF-1
kept logging alongside. Scored in claude/evening-model-2026-12-22.md; perturbation test in
training/eve_perturb.py.

Three deliberate differences from train_shadow.py, each for a reason rather than an oversight:
  * NO EDDY RED LINE. The 9am bundle carries one because `KHAF_south` and `46042_nw` are observed at
    9am on the day itself. The evening before cannot see tomorrow's eddy, so inventing an eddy rule
    from last evening's readings would be a new rule with no measurement behind it. Left out.
  * Regularisation is pinned to scoreboard.PARAMS (l2 = 1, the user's 12-21 decision), not re-tuned
    here. Re-tuning for the evening model is a separate candidate with its own scoreboard run, the
    same way the window and strength builders are pinned.
  * Cutoffs are pooled across all six seasons, as train_shadow pools them and for the same reason:
    at deploy time there is no held-out year. The honest per-fold figures live in eve_scoreboard.py.
"""
import argparse, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from scoreboard import PARAMS, base_features, loyo, loyo_cutoffs, score, thresholds  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "backend", "waddell", "ndf2.joblib")
MISS, GREEN_RIGHT = 0.06, 0.94      # same policy as the 9am call, unchanged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/eve.pkl")
    a = ap.parse_args()
    df = pd.read_pickle(a.table).reset_index(drop=True)
    g = df.good.values.astype(int)
    base = base_features(df, exclude=["prev_good"])
    variants = {
        # hrrr: the day-before 00Z run alone. The ablation says it carries essentially all the
        # skill (log loss 0.302 against 0.301 for everything), and it needs no Bluff sensor and no
        # previous-evening station feed, so it is the variant that degrades best. Shipped as base.
        "hrrr": [c for c in base if c.startswith("e_")] + ["doy"],
        "full": base + ["prev_good"],
        "full_no_persistence": base,
    }
    bundle = {"trained_on": f"{df.date.min()}..{df.date.max()} ({len(df)} days, Apr-Sep)",
              "policy": {"miss": MISS, "green_right": GREEN_RIGHT},
              "no_eddy_rule": "the evening before cannot observe tomorrow's eddy; see module docstring",
              "variants": {}}
    for name, cols in variants.items():
        pr = loyo(df, cols)
        red, grn = thresholds(pr, g, miss=MISS, green=GREEN_RIGHT)
        m = HistGradientBoostingClassifier(**PARAMS).fit(df[cols], df.good)
        # What the card quotes as "held out", so the cutoffs must be held out too. Until 2026-12-22 this
        # used the pooled cutoffs and overstated decided by 4 points (83% against 79%).
        test = {k: float(v) for k, v in score(pr, g, loyo_cutoffs(df, cols, MISS, GREEN_RIGHT), np.ones(len(df), bool)).items() if k != "days"}
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995).fit(pr, g)
        bundle["variants"][name] = {
            "model": m, "columns": cols, "red_below": float(red), "green_from": float(grn),
            "test": test, "l2": float(PARAMS["l2_regularization"]),
            "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()]}
        print(f"{name:22s} {len(cols):4d} inputs  "
              + str({k: round(v, 3) for k, v in test.items()})
              + f"  red< {red:.3f}  green>= {grn:.3f}", flush=True)
    bundle["default_variant"] = "hrrr"
    joblib.dump(bundle, OUT, compress=3)
    print("saved", os.path.abspath(OUT), os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
