"""Build /tmp/ml/f9_live.pkl: the exact table the deployed 9am model trains on.

f9_lag2 (on the `truth` branch, WITH the balloon's marine_layer_ft) plus dwp_valley from the station
files, plus the 7am run's 1-4pm forecast at 13 points (me_*) and its depth, sunlight and visibility (mx_*, 2026-12-22). Do not use a fresh shared_build.py table instead: it has no balloon history, so
marine_layer_ft is blank on every row and dwp_n rides in as an extra input.

    python training/summer_model/live_table.py --lag2 /tmp/ml/f9_lag2.pkl --out /tmp/ml/f9_live.pkl
"""
import argparse, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from dewpoint_features import build  # noqa: E402
from wx_groups import extra_frame, fcst13, load  # noqa: E402
from scoreboard import BAND, NOT_LIVE, base_features, check_live_inputs  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag2", default="/tmp/ml/f9_lag2.pkl")
    ap.add_argument("--out", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--dat", default="/tmp/dat")
    ap.add_argument("--new-inputs", action="store_true", help="the table is for a retrain that changes the input list")
    a = ap.parse_args()
    lag = pd.read_pickle(a.lag2)
    by_year = {int(y): list(g.date) for y, g in lag.groupby("year")}
    t = lag.merge(build(by_year)[["date", "dwp_valley"]], on="date", how="left")
    t["date"] = t.date.astype(str)
    t = t.merge(fcst13(load(a.dat, "lag2_hrrr", "run9")), on="date", how="left")
    t = t.merge(extra_frame(load(a.dat, "lag2_hrrr_x", "run9"), "mx_"), on="date", how="left")
    assert len(t) == len(lag)
    s = t[pd.to_datetime(t.date).dt.month.between(4, 9)]
    check_live_inputs(base_features(s, exclude=BAND + NOT_LIVE), strict=not a.new_inputs)
    t.to_pickle(a.out)
    print(f"{a.out}: {len(t)} days, inputs match the live model")
