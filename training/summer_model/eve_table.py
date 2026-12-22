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

    python training/summer_model/eve_table.py --truth /tmp/tr --out /tmp/ml/eve.pkl
"""
import argparse, csv, math, os, sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
sys.path.insert(0, os.path.join(HERE, "..", "..", "backend"))
from waddell import summer_ml as SM  # noqa: E402
import shared_build as SB  # noqa: E402

VTS = ("13:00", "14:00", "15:00", "16:00")
NAN = float("nan")


def eve_rows(y):
    """{date: {(valid_pt, point): {...}}} for kind == 'eve' only."""
    out = {}
    p = f"{SB.D}/{y}_hrrr.csv"
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        if r["kind"] != "eve":
            continue
        out.setdefault(r["date"], {})[(r["valid_pt"], r["point"])] = {
            k: SB.num(r[k]) for k in ("spd_kt", "dir_deg", "mslp_mb", "t_f")}
    return out


def eve_features(E):
    """Features from the day-before 00Z HRRR run for one day."""
    g = lambda vt, pt, key: (E.get((vt, pt)) or {}).get(key, None)
    f = {}
    with np.errstate(all="ignore"):
        for pt in sorted({k[1] for k in E}) or []:
            nw, sp = [], []
            for vt in VTS:
                s, dd = g(vt, pt, "spd_kt"), g(vt, pt, "dir_deg")
                sp.append(NAN if s is None else s)
                nw.append(s * math.cos(math.radians(dd - 315)) if s is not None and dd is not None else NAN)
            f[f"e_{pt}_nw_mean"] = np.nanmean(nw) if not all(np.isnan(nw)) else NAN
            f[f"e_{pt}_nw_max"] = np.nanmax(nw) if not all(np.isnan(nw)) else NAN
            f[f"e_{pt}_spd_mean"] = np.nanmean(sp) if not all(np.isnan(sp)) else NAN
        mb = lambda pt: np.nanmean([x for x in (g(vt, pt, "mslp_mb") for vt in VTS) if x is not None]) \
            if any(g(vt, pt, "mslp_mb") is not None for vt in VTS) else NAN
        for a, b, nm in (("waddell_off", "sjc", "e_grad_off_sjc"), ("waddell_off", "salinas", "e_grad_off_sal"),
                         ("b46012", "modesto", "e_grad_46012_mod"), ("sfo", "sac", "e_grad_sfo_sac"),
                         ("b46026", "sjc", "e_grad_46026_sjc")):
            f[nm] = mb(a) - mb(b)
        tm = lambda pt: np.nanmean([x for x in (g(vt, pt, "t_f") for vt in VTS) if x is not None]) \
            if any(g(vt, pt, "t_f") is not None for vt in VTS) else NAN
        f["e_ridge_minus_beach"] = tm("ridge") - tm("waddell")
        f["e_sjc_minus_beach"] = tm("sjc") - tm("waddell")
        f["e_sac_minus_beach"] = tm("sac") - tm("waddell")
        # how fast the forecast wind builds through the afternoon
        wo = [g(vt, "waddell_off", "spd_kt") for vt in VTS]
        wo = [NAN if x is None else x for x in wo]
        f["e_off_build"] = wo[-1] - wo[0] if not (np.isnan(wo[0]) or np.isnan(wo[-1])) else NAN
        wb = [g(vt, "waddell", "spd_kt") for vt in VTS]
        wb = [NAN if x is None else x for x in wb]
        f["e_band_diff"] = (np.nanmean(wb) - np.nanmean(wo)) if not (all(np.isnan(wb)) or all(np.isnan(wo))) else NAN
    return f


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
                f.update(eve_features(E[k]))
                pg = truth.get(yk)
                f.update({"date": k, "year": y, "doy": d.timetuple().tm_yday,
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
