"""Eddy decay vs persistence: trend features for the 9am table (queue item 2).

Every eddy feature in the model is a snapshot or a fixed hour (eddy_9am, eddy_on,
eddy_clear_hour, late_eddy). None asks whether the eddy is *breaking down*, which is
the deciding variable: an eddy gone by 11am leaves a good afternoon, one that lingers
kills the day.

This builds the change in the Half Moon Bay southerly push and the Monterey buoy NW
component from the previous evening (18:00 PT) through 07:00 to 09:00 PT, plus the
signed direction change over the same legs. Levels at 09:00 are already in the table;
only the differences are added, so what is tested is the trend and not the snapshot.

Every column is fixed arithmetic on that day's own observations, so it is safe as a
plain --add under the 2026-12-14 harness rule.

    python training/eddy_trend.py --table /tmp/ml/f9_lag2.pkl --out /tmp/ml/f9_ed.pkl
"""
import argparse, bisect, csv, math, os, sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PT = ZoneInfo("America/Los_Angeles")
D = "/tmp/dat"
# Loaders copied from training/summer_model/feat.py rather than imported: that module loads
# the iKitesurf truth files at import time, which are not present in the workspace.


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_asos(y, st):
    p = f"{D}/{y}_{st}.csv"
    out = []
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        out.append((t, _num(r["sknt"]), _num(r["drct"])))
    return out


def load_buoy(y, b):
    p = f"{D}/{y}_{b}.csv"
    out = []
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        out.append((datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00")),
                    _num(r["speed_kt"]), _num(r["direction_deg"])))
    return out


class S:
    def __init__(s, rows):
        rows = sorted(rows, key=lambda r: r[0])
        s.t = [r[0] for r in rows]
        s.r = rows

    def get(s, t, i, maxage=75):
        j = bisect.bisect_right(s.t, t) - 1
        while j >= 0 and (t - s.t[j]).total_seconds() <= maxage * 60:
            v = s.r[j][i]
            if v is not None:
                return v, s.r[j]
            j -= 1
        return None, None


def comp(spd, d, ang):
    """Wind component along a compass bearing (positive = blowing from that bearing)."""
    if spd is None or d is None:
        return np.nan
    return spd * math.cos(math.radians(d - ang))


def dir_change(d0, d1):
    """Signed shortest-arc direction change d0 -> d1, in degrees."""
    if d0 is None or d1 is None:
        return np.nan
    return (d1 - d0 + 180.0) % 360.0 - 180.0


def build(years):
    rows = []
    for y in years:
        haf = S(load_asos(y, "KHAF"))
        b42 = S(load_buoy(y, "46042"))
        # Buoy 46042 is empty on the data branch for 2024 and 2025, so take the date range
        # from whichever series is present and leave the missing side as NaN.
        spans = [s_ for s_ in (haf.t, b42.t) if s_]
        if not spans:
            continue
        d0 = min(s_[0] for s_ in spans).astimezone(PT).date()
        d1 = max(s_[-1] for s_ in spans).astimezone(PT).date()
        d = d0
        while d <= d1:
            def utc(day, hh):
                return datetime(day.year, day.month, day.day, hh, 0, tzinfo=PT).astimezone(timezone.utc)
            eve = utc(d - timedelta(1), 18)
            t7, t9 = utc(d, 7), utc(d, 9)
            f = {"date": str(d)}
            # Half Moon Bay southerly push (component from 180), and Monterey buoy NW component.
            hs, hd = {}, {}
            for lab, t in (("eve", eve), ("07", t7), ("09", t9)):
                s, row = haf.get(t, 1, 90)
                hs[lab] = comp(s, row[2] if row else None, 180)
                hd[lab] = row[2] if row else None
            bn, bd = {}, {}
            for lab, t in (("eve", eve), ("07", t7), ("09", t9)):
                s, row = b42.get(t, 1, 120)
                bn[lab] = comp(s, row[2] if row else None, 315)
                bd[lab] = row[2] if row else None
            f["ed_dkhaf_s"] = hs["09"] - hs["07"]
            f["ed_dkhaf_s_eve"] = hs["09"] - hs["eve"]
            f["ed_d42_nw"] = bn["09"] - bn["07"]
            f["ed_d42_nw_eve"] = bn["09"] - bn["eve"]
            f["ed_dkhaf_dir"] = dir_change(hd["07"], hd["09"])
            f["ed_d42_dir"] = dir_change(bd["07"], bd["09"])
            rows.append(f)
            d += timedelta(1)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", default="2021,2022,2023,2024,2025,2026")
    a = ap.parse_args()
    tr = build([int(y) for y in a.years.split(",")])
    df = pd.read_pickle(a.table).merge(tr, on="date", how="left")
    df.to_pickle(a.out)
    cols = [c for c in df.columns if c.startswith("ed_")]
    print(df[cols].describe().round(3).to_string())
    print("coverage:\n", df[cols].notna().mean().round(3).to_string())
    print("written", a.out)


if __name__ == "__main__":
    main()
