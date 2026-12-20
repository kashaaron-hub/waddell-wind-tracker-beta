"""Offshore water temperature and the air-sea difference over it -- the upwelling / marine-layer route.

Queue item 12's leftover, 2026-12-20. `parse_ndbc_stdmet()` kept WTMP and ATMP alongside PRES when
the offshore barometers were exported on 12-19, so six seasons of open-ocean water and air
temperature have been sitting on `data` untested. This is a different physical quantity from the
pressure field that came back null the same morning: upwelling and marine-layer depth, not
synoptic forcing.

**The table has no offshore water temperature in any form.** `wt_sf` and `wt_sc` exist but are
*coastal* and sit in `train_shadow.NOT_LIVE` -- excluded from the shipped model for dropping out
live -- so this is not a re-run of a tested idea.

**Absolute offshore water temperature is NOT usable here, and that was measured before testing.**
The union trick that works for MSLP fails for SST: pressure is spatially smooth, water temperature
is not. The two buoys differ by up to **5 C in the same season** (2025: 46006 12.7, 46059 17.9) and
which of them reports is year-determined, so a union of absolute SST is substantially a *buoy
identity* indicator -- and buoy identity encodes the year. That is the buoy-46012 confound from the
2026-12-19 miss anatomy in a new costume, and `sst_off` was dropped because of it.

What survives is quantities that are **local to each buoy**, computed per buoy and only then
averaged across whichever reported. Those are comparable between the two: air-minus-sea runs
-0.9 to -1.3 C at both, in every season.

  sst_air_sea    offshore AIR temp minus water temp, per buoy then averaged. This sets
                 marine-layer depth over the source region: warm air over cold water is a deep,
                 stable, slow-to-clear layer. The model sees `marine_layer_ft` from the Oakland
                 balloon and nothing about why it is that deep.
  sst_tend72     each buoy's own 72h water-temperature change, then averaged -- upwelling arrives
                 in multi-day pulses, and nothing in the table has time depth beyond 24h.

Union of the two buoys, never a single one and never a 46059-46006 difference -- both drift, and
the difference exists in only two of six seasons (coverage audit, 2026-12-19).

    python training/summer_model/sst_features.py      # writes /tmp/ml/sst.pkl (f9_lag2 + 3)
"""
import csv, os, sys
from datetime import datetime, timezone, timedelta, date
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend"))
from waddell.summer_ml import Series

PT = ZoneInfo("America/Los_Angeles")
D = "/tmp/dat"
OFFSHORE = ("46059", "46006")
WIN = 180          # water temperature moves slowly; a 3h window costs nothing and fills gaps


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def buoy_temps(y, bid):
    """(t, water_temp_c, air_temp_c) from the offshore stdmet export."""
    p = f"{D}/{y}_off_{bid}.csv"
    out = []
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00"))
        except Exception:
            continue
        out.append((t, num(r.get("water_temp_c")), num(r.get("air_temp_c"))))
    return out


def build(dates_by_year):
    """Per-buoy quantities first, averaged second. Never difference one union against another:
    if the reporting buoy changes between the two timestamps the result is the gap between two
    different patches of ocean, not a change in one."""
    rows = []
    for y, dates in sorted(dates_by_year.items()):
        B = {b: Series(buoy_temps(y, b)) for b in OFFSHORE}
        for k in dates:
            d = date.fromisoformat(k)
            t = datetime(d.year, d.month, d.day, 9, 0, tzinfo=PT).astimezone(timezone.utc)
            t72 = t - timedelta(hours=72)
            gaps, tends = [], []
            for b in OFFSHORE:
                w = B[b].get(t, 1, WIN)[0]
                a = B[b].get(t, 2, WIN)[0]
                w72 = B[b].get(t72, 1, WIN)[0]
                if w is not None and a is not None:
                    gaps.append(a - w)
                if w is not None and w72 is not None:
                    tends.append(w - w72)
            rows.append({"date": k,
                         "sst_air_sea": float(np.mean(gaps)) if gaps else np.nan,
                         "sst_tend72": float(np.mean(tends)) if tends else np.nan})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    base = pd.read_pickle("/tmp/ml/f9_lag2.pkl")
    dby = {}
    for k, y in zip(base.date, base.year):
        dby.setdefault(int(y), []).append(k)
    out = build(dby)
    print("built", out.shape)
    print(out.drop(columns=["date"]).notna().mean().round(3).to_string())
    print(out.drop(columns=["date"]).describe().round(2).to_string())
    out["year"] = [int(k[:4]) for k in out.date]
    print("\nnon-null days by year:")
    print(out.groupby("year")[["sst_air_sea", "sst_tend72"]].apply(
        lambda g: g.notna().sum()).to_string())
    merged = base.merge(out.drop(columns=["year"]), on="date", how="left", validate="one_to_one")
    assert len(merged) == len(base)
    merged.to_pickle("/tmp/ml/sst.pkl")
    print("\nwrote /tmp/ml/sst.pkl", merged.shape)
