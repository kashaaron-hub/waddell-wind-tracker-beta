"""Build 9am valley/coast dewpoint features from the data-branch ASOS CSVs (the `dwpf` column).

TESTED AND REJECTED 2026-12-13. The univariate relationship is real and monotonic (good-day rate 66% -> 34%
across valley-dewpoint quartiles) but every variant FAILED the scoreboard on the lag2 table the live model trains
on: overall accuracy fell in 4-5 of 6 years (years_held 0.17-0.50, rule needs >= 0.60). The existing inland
temperature and gradient features appear to capture the signal already. Numbers in claude/model-scoreboard.md.
Kept so the test can be reproduced, not because it ships:
    python training/summer_model/dewpoint_features.py     # writes /tmp/ml/dew.pkl
"""
import csv, os, sys, math
from datetime import datetime, timezone, timedelta, date
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend"))
from waddell.summer_ml import Series
PT = ZoneInfo("America/Los_Angeles")
D = "/tmp/dat"
STS = ("KSAC", "KMOD", "KLVK", "KSJC", "KSNS", "KHAF", "KSFO", "KMRY")

def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def asos(y, st):
    p = f"{D}/{y}_{st}.csv"; out = []
    if not os.path.exists(p): return out
    for r in csv.DictReader(open(p)):
        try: t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except Exception: continue
        # (t, sknt, drct, mslp, tmpf, dwpf)
        out.append((t, num(r["sknt"]), num(r["drct"]), num(r["mslp"]), num(r["tmpf"]), num(r.get("dwpf"))))
    return out

def build(dates_by_year, hour=9):
    rows = []
    for y, dates in sorted(dates_by_year.items()):
        A = {st: Series(asos(y, st)) for st in STS}
        for k in dates:
            d = date.fromisoformat(k)
            t = datetime(d.year, d.month, d.day, hour, 0, tzinfo=PT).astimezone(timezone.utc)
            f = {"date": k}
            def Td(st): return A[st].get(t, 5, 90)[0]
            def Tm(st): return A[st].get(t, 4, 90)[0]
            for st in ("KSAC", "KMOD", "KLVK", "KSJC", "KSNS"):
                td, tm = Td(st), Tm(st)
                f[f"dwp_{st}"] = td if td is not None else np.nan
                f[f"dep_{st}"] = (tm - td) if (td is not None and tm is not None) else np.nan
            vals = [f[f"dwp_{s}"] for s in ("KSAC", "KMOD", "KLVK", "KSJC", "KSNS")]
            f["dwp_valley"] = np.nanmean(vals) if not all(np.isnan(v) for v in vals) else np.nan
            deps = [f[f"dep_{s}"] for s in ("KSAC", "KMOD", "KLVK", "KSJC", "KSNS")]
            f["dep_valley"] = np.nanmean(deps) if not all(np.isnan(v) for v in deps) else np.nan
            cst = [Td(s) for s in ("KHAF", "KSFO", "KMRY")]
            cst = [v for v in cst if v is not None]
            f["dwp_coast"] = np.mean(cst) if cst else np.nan
            f["dwp_coast_valley"] = f["dwp_coast"] - f["dwp_valley"] if cst and not np.isnan(f["dwp_valley"]) else np.nan
            rows.append(f)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ref = pd.read_pickle("/tmp/ml/f9b.pkl")
    dby = {}
    for k, y in zip(ref.date, ref.year): dby.setdefault(int(y), []).append(k)
    out = build(dby)
    print(out.shape)
    print(out.drop(columns=["date"]).notna().mean().round(3).to_string())
    out.to_pickle("/tmp/ml/dew.pkl")
