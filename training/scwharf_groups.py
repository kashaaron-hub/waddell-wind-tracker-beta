"""Candidate tables from the Santa Cruz wharf station, one group per table (the 12-15 rule).

The station (CeNCOOS `santa-cruz-wharf-weather-stat`, UCSC) was found 2026-12-27 and exported for
six seasons on 12-28. 149-181 in-season days in EVERY season, so there is no year-determined gap
and it can go through the full harness -- unlike the OA2 mooring beside it.

**It is not a Waddell proxy and must not be treated as one.** Median in-season wind there is about
1.6 m/s because it sits in the lee of Point Santa Cruz. The physical reason to want it is the
CONTRAST: when the outer coast is blowing and Santa Cruz is calm or southerly, that is the Ano
Nuevo eddy / wind-shadow picture, and the model currently reads the bay only from 46042 (offshore
WNW of Monterey) and 46092 (mid-bay, rejected 12-26) -- nothing on the bay's northern shore.

Columns use the same 9am-PT lookup `waddell.summer_ml.features` uses for every other station
(newest reading at or before 9am, no older than 90 minutes), so no new measurement convention is
introduced. Hourly means, so 90 minutes is the right window.

    scw   scw_u, scw_v      -- the 9am wind as vector components (m/s), direction and strength in
                              two columns. u > 0 = blowing toward the east, v > 0 = toward the
                              north, so a southerly (the eddy signature) is v > 0.
    scws  scw_spd, scw_south -- the eddy hypothesis as a flag, the shape every shipped station
                              takes (`<station>_south`), for a like-for-like comparison with 46092.

    python training/scwharf_groups.py --group scw --out /tmp/ml/f9_scw.pkl
"""
import argparse
import csv
import math
import os
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
sys.path.insert(0, os.path.join(HERE, "summer_model"))
from waddell import summer_ml as SM            # noqa: E402
import shared_build as SB                      # noqa: E402

GROUPS = {"scw": ["scw_u", "scw_v"],
          "scws": ["scw_spd", "scw_south"]}
MS_TO_KT = 1.94384


def readings(y, dat):
    """(t_utc, speed_kt, direction_deg) rows from <year>_scwharf.csv, blanks dropped by Series."""
    p = f"{dat}/{y}_scwharf.csv"
    out = []
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            t = datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00"))
            spd = SB.num(r["speed_ms"])
            out.append((t, None if spd is None else spd * MS_TO_KT, SB.num(r["direction_deg"])))
    return out


def columns(years, dat, hour=9):
    """One row per day: the 9am wharf reading, in both candidate shapes."""
    rows = []
    for y in years:
        s = SM.Series(readings(y, dat))
        d = date(y, 3, 1)
        while d <= date(y, 9, 30):
            t = datetime(d.year, d.month, d.day, hour, 0, tzinfo=SM.PT).astimezone(timezone.utc)
            spd, row = s.get(t, 1, 90)
            dd = row[2] if row else None
            if spd is not None and dd is not None:
                # wind_from_direction: the direction it blows FROM. Components point the way the
                # air is going, so a 180 (southerly) reading gives v > 0.
                u = -spd * math.sin(math.radians(dd))
                v = -spd * math.cos(math.radians(dd))
                south = float(130 <= dd <= 220 and spd >= 5)
            else:
                u = v = south = SM.NAN
            rows.append({"date": str(d), "scw_u": u, "scw_v": v,
                         "scw_spd": SM._nan(spd), "scw_south": south})
            d += timedelta(1)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--table", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--dat", default="/tmp/dat")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cols = GROUPS[a.group]
    t = pd.read_pickle(a.table)
    t["date"] = t.date.astype(str)
    b = columns(sorted(t.year.unique()), a.dat)
    out = t.merge(b[["date"] + cols], on="date", how="left")
    assert len(out) == len(t), "merge changed the row count"
    s = out[pd.to_datetime(out.date).dt.month.between(4, 9)]
    print(f"{a.out}: {len(out)} days, +{len(cols)} columns "
          f"({', '.join(f'{c} blank on {int(s[c].isna().sum())} of {len(s)}' for c in cols)})")
    by_year = s.assign(y=pd.to_datetime(s.date).dt.year).groupby("y")[cols[0]].apply(
        lambda v: int(v.isna().sum()))
    print("  in-season blanks by season:", dict(by_year))
    out.to_pickle(a.out)
