"""Build the EVENING training table: everything a 6pm-the-day-before call could know.

Two blocks of inputs, both knowable before midnight on day d-1:
  * day-before HRRR for day d: the 00Z run (kind == "eve" on the data branch), valid 13:00-16:00 PT,
    13 grid points. This is the only genuine forecast of day d available that evening.
  * evening observations on d-1 at 18:00 PT: station winds, pressure gradients, temperatures,
    valley dewpoint, buoys, fog grid, water temperature -- built by backend.waddell.summer_ml.features
    with hour=18 and NO hrrr, so every HRRR column of that call blanks out and drops from the
    feature set. Prefixed y_ so nothing can be mistaken for a same-day 9am reading.
  * prev_good: whether d-1 itself was a good day (known at sunset). Carried as a column and tested
    separately, because it is the one input the live evening call gets from the Bluff sensor.

The e_* feature definition lives in backend/waddell/ndf2.py and is imported, not copied: the shipped
model and this table must be built by the same code or they drift apart silently.

    python training/summer_model/eve_table.py --truth /tmp/tr --out /tmp/ml/eve.pkl
"""
import argparse, csv, math, os, sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
sys.path.insert(0, os.path.join(HERE, "..", "..", "backend"))
from waddell import ndf2 as ND  # noqa: E402
from waddell import summer_ml as SM  # noqa: E402
import shared_build as SB  # noqa: E402

NAN = float("nan")


def eve_rows(y):
    """{date: {(valid_pt, point): {...}}} for kind == 'eve' only."""
    out = {}
    p = f"{SB.D}/{y}_hrrr_x.csv"          # the export with depth, sunlight and visibility
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        if r["kind"] != "eve":
            continue
        out.setdefault(r["date"], {})[("eve", r["valid_pt"], r["point"])] = {
            k: SB.num(r[k]) for k in ("spd_kt", "dir_deg", "mslp_mb", "t_f", "pbl_ft", "solar_wm2", "vis_mi")}
    return out


def build(years, truth, hour_eve=18):
    rows = []
    for y in years:
        A = {st: SM.Series(SB.asos(y, st)) for st in SM.ASOS}
        B = {b: SM.Series(SB.buoy(y, b)) for b in SM.BUOYS}
        C = {st: SM.Series(SB.coops(y, st, "water_temperature")) for st, _ in SM.COOPS_WT}
        C["fp"] = SM.Series(SB.coops(y, "9414290", "wind"))
        F = SB.fog(y)
        E = eve_rows(y)
        d = date(y, 4, 1)
        while d <= date(y, 9, 30):
            k, yk = str(d), str(d - timedelta(1))
            if k in truth and k in E:
                inp = {"asos": A, "buoys": B, "coops": C, "fog": F.get(yk, {}), "hrrr": {}, "balloon": {}}
                yf = SM.features(inp, d - timedelta(1), hour_eve)
                f = {("y_" + c): v for c, v in yf.items() if c != "doy"}
                f.update(ND.features(E[k], d))
                pg = truth.get(yk)
                f.update({"date": k, "year": y,
                          "prev_good": NAN if pg is None else float(pg), "good": int(truth[k])})
                rows.append(f)
            d += timedelta(1)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", default="/tmp/ml/eve.pkl")
    ap.add_argument("--years", default="2021-2026")
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split("-"))
    truth = SB.labels_from_truth(a.truth)
    df = build(range(y0, y1 + 1), truth)
    # every HRRR column of the 18:00 call must be blank: the evening model may not see same-day HRRR
    bad = [c for c in df.columns if c.startswith("y_h_") and df[c].notna().mean() > 0]
    assert not bad, f"same-day HRRR leaked into the evening table: {bad}"
    df.to_pickle(a.out)
    print(f"{a.out}: {len(df)} days, {df.shape[1]} columns, "
          f"{df.good.mean():.1%} good, prev_good known on {df.prev_good.notna().mean():.0%}")
