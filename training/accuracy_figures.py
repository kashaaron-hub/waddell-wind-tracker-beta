"""Generate the accuracy figures shown on the model card.

Writes `backend/waddell/accuracy.json`. Run after any retrain or cutoff change; the
figures on the page are generated, never hand-written, so they cannot go stale silently
the way the old `backtest_2026_may_aug` strings did.

Measured the way the scoreboard measures: each season predicted by a model trained only
on the other five, red/green cutoffs drawn from the other five only (`loyo_cutoffs`), on
the lag2 table -- the data actually on hand at the 9am call.

Figures are broken out by day type because the average flatters summer: spring clearing
greens are 97% right, summer thermal greens 83%. A rider on an August morning should see
the August number.

Usage: python training/accuracy_figures.py --table /tmp/ml/f9_live.pkl --out backend/waddell/accuracy.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoreboard as S  # noqa: E402

MIN_GREENS = 20          # below this a greens-right figure is noise; show nothing
RED_TARGET, GREEN_TARGET = 0.06, 0.94


def figures(df, pr, red, grn, good, status=None):
    """Figures as the rider experiences them, which means the live rules apply.

    The scoreboard model has no never-green-on-eddy rule -- that lives in
    summer_ml._status() -- so on corrected labels it greens 11 eddy mornings. The live
    model greens none. Apply the rule here, or the eddy row describes a model nobody runs.
    """
    eddy = S.day_types(df).get("eddy days", np.zeros(len(df), bool))
    out = {}
    for name, m in {"overall": np.ones(len(df), bool), **S.day_types(df)}.items():
        g = (pr >= grn) & m & ~eddy
        r = (pr < red) & m
        if status is not None:            # the hybrid's held-out calls, eddy rule already in them
            g, r = (status == "green") & m, (status == "red") & m
        isgood = (good == 1) & m
        out[name] = {
            "days": int(m.sum()),
            "green_days": int(g.sum()),
            "greens_right": round(float(good[g].mean() * 100), 1) if g.sum() >= MIN_GREENS else None,
            "red_miss": round(float(r[isgood].mean() * 100), 1),
            "green_coverage": round(float(g[isgood].mean() * 100), 1),
            "good_rate": round(float(good[m].mean() * 100), 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--status", help="held-out hybrid calls from train_hybrid.py; the live engine since 2026-12-22")
    a = ap.parse_args()
    df = pd.read_pickle(a.table)
    df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
    good = df.good.values.astype(int)
    # the DEPLOYED inputs only: until 2026-12-21 this also fed inv_9am and others riders never get
    cols = S.base_features(df, exclude=S.NOT_LIVE + S.BAND)
    S.check_live_inputs(cols, strict=True)
    st = None
    if a.status:
        h = pd.read_pickle(a.status); h["date"] = h.date.astype(str)
        st = df.assign(date=df.date.astype(str)).merge(h[["date", "status"]], on="date", how="left").status.values
        assert len(st) == len(df) and not pd.isna(st).any(), "hybrid calls do not cover this table"
    pr = S.loyo(df, cols)
    red, grn = S.loyo_cutoffs(df, cols, RED_TARGET, GREEN_TARGET)
    doc = {
        "measured_on": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "seasons": sorted(int(y) for y in df.year.unique()),
        "days": int(len(df)),
        "inputs": len(cols),
        "l2": S.PARAMS["l2_regularization"],
        "note": "Each season predicted by a model trained only on the other five; cutoffs from "
                "the other five only. Figures regenerate with the model -- do not hand-edit.",
        "trained_model": figures(df, pr, red, grn, good, st),
        # The station rules have no probability cutoffs, so the 2026-12-13 cutoff-setting fix
        # never flattered them. These come from running the engine itself against corrected
        # truth on 2026-12-11; a reconstruction of the rule from table columns did NOT
        # reproduce them (19.4% of greens wrong against the recorded 2.8%), so it is not used.
        # No day-type split exists for them yet, and WFM-1 has no corrected-truth figures at
        # all -- backtest.py needs weather-site access the training workspace does not have.
        "station_rules": {
            "overall": {"greens_right": 97.2, "red_miss": 55.8, "green_coverage": 15.0,
                        "source": "engine run against corrected truth, 2026-12-11"},
        },
    }
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(doc["trained_model"], indent=1))


if __name__ == "__main__":
    main()
