"""Build 9am North Pacific High features from the offshore buoy barometers on the `data` branch.

Queue item 12. The live table `f9_lag2` carries nine *gradient* columns and not one absolute
pressure, and nothing at all from offshore: the North Pacific High -- the thing that sets whether
a northwesterly exists to be funnelled past Ano Nuevo at all -- is completely invisible to the
model. The 2026-12-19 miss anatomy showed a rearrangement of the existing 101 columns cannot
recover the missed days, so the next gain has to be a genuinely new physical input. This is it.

Three columns, one mechanism, built from `pressure_mb` in {year}_off_46059.csv / _off_46006.csv
(written by export_obs.parse_ndbc_stdmet, 2026-12-19):

  nph_mslp      9am offshore MSLP, the mean of whichever of the two buoys reported.
                NEVER a single buoy and NEVER a 46059-46006 difference: both buoys go adrift and
                the difference exists in only two of six seasons (coverage audit, 2026-12-19).
  nph_grad      nph_mslp minus 9am Sacramento MSLP. The existing `grad` (SFO-SAC) measures the
                last 80 miles of the same pressure field; this measures the whole 400-mile
                offshore-high-to-thermal-low drop that drives it.
  nph_tend24    nph_mslp minus the same quantity 24h earlier: high building or collapsing.

Live-safe: all three are 9am observations or earlier, from an hourly NDBC feed.

    python training/summer_model/nph_features.py          # writes /tmp/ml/nph.pkl (f9_lag2 + 3)
"""
import csv, os, sys
from datetime import datetime, timezone, timedelta, date
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend"))
from waddell.summer_ml import Series

PT = ZoneInfo("America/Los_Angeles")
D = "/tmp/dat"
OFFSHORE = ("46059", "46006")       # deep-ocean buoys, ~350 and ~600 nm W of San Francisco
INLAND = "KSAC"                      # the thermal-low end of the gradient
WIN = 90                             # minutes either side of 9am, same tolerance as dwp_valley


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def buoy_pres(y, bid):
    """(t, pressure_mb) from the offshore stdmet export. Series wants a tuple per row."""
    p = f"{D}/{y}_off_{bid}.csv"
    out = []
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00"))
        except Exception:
            continue
        out.append((t, num(r.get("pressure_mb"))))
    return out


def asos_pres(y, st):
    p = f"{D}/{y}_{st}.csv"
    out = []
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except Exception:
            continue
        out.append((t, num(r.get("mslp"))))
    return out


def build(dates_by_year):
    rows = []
    for y, dates in sorted(dates_by_year.items()):
        B = {b: Series(buoy_pres(y, b)) for b in OFFSHORE}
        A = Series(asos_pres(y, INLAND))
        for k in dates:
            d = date.fromisoformat(k)
            t = datetime(d.year, d.month, d.day, 9, 0, tzinfo=PT).astimezone(timezone.utc)
            t24 = t - timedelta(hours=24)

            def off(when):
                vs = [v for v in (B[b].get(when, 1, WIN)[0] for b in OFFSHORE) if v is not None]
                return float(np.mean(vs)) if vs else np.nan

            m, m24 = off(t), off(t24)
            sac = A.get(t, 1, WIN)[0]
            rows.append({"date": k,
                         "nph_mslp": m,
                         "nph_grad": (m - sac) if (sac is not None and not np.isnan(m)) else np.nan,
                         "nph_tend24": (m - m24) if not (np.isnan(m) or np.isnan(m24)) else np.nan})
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
    print("\nnon-null days by year:")
    out["year"] = [int(k[:4]) for k in out.date]
    print(out.groupby("year")[["nph_mslp", "nph_grad", "nph_tend24"]].apply(lambda g: g.notna().sum()).to_string())
    merged = base.merge(out.drop(columns=["year"]), on="date", how="left", validate="one_to_one")
    assert len(merged) == len(base)
    merged.to_pickle("/tmp/ml/nph.pkl")
    print("\nwrote /tmp/ml/nph.pkl", merged.shape)
