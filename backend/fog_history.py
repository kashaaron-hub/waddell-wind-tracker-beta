"""Pull a season of GOES-18 cloud-mask fractions around Waddell (7:00–13:30 PT, every 30 min).

    python fog_history.py --year 2026 --start 05-01 --end 08-31

Writes export/<year>_fog.csv: date, time_pt, coast, offshore, mbay, hills (cloudy fraction 0–1).
"""
import argparse, csv, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import threading

import requests

from waddell import fog as FG

DECODE = threading.Lock()      # HDF5/netCDF4 is not thread-safe: download in parallel, decode one at a time

PT = ZoneInfo("America/Los_Angeles")
TIMES = [(h, m) for h in range(6, 14) for m in (0, 30)]


@lru_cache(maxsize=None)
def keys_for(prefix_hour_iso):
    dt = datetime.fromisoformat(prefix_hour_iso)
    for attempt in range(3):
        try:
            return tuple(FG.list_keys(dt))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return ()


def job(args):
    d, h, m = args
    t = datetime(d.year, d.month, d.day, h, m, tzinfo=PT).astimezone(timezone.utc)
    keys = [k for hh in (t - timedelta(hours=1), t)
            for k in keys_for(hh.replace(minute=0, second=0, microsecond=0).isoformat())]
    keys = [k for k in keys if abs((FG.key_time(k) - t).total_seconds()) <= 600]
    if not keys:
        return None
    key = min(keys, key=lambda k: abs((FG.key_time(k) - t).total_seconds()))
    for attempt in range(3):
        try:
            r = requests.get(f"{FG.bucket_for(t)}/{key}", timeout=90)
            r.raise_for_status()
            with DECODE:
                f = FG.cloud_fractions(r.content, grid=True)
            return {"date": str(d), "time_pt": f"{h:02d}:{m:02d}", **{k: f.get(k) for k in FG.REGIONS}, "grid": f.get("grid", "")}
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    print(f"{d} {h:02d}:{m:02d} failed: {err}", file=sys.stderr)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--start", default="05-01")
    ap.add_argument("--end", default="08-31")
    a = ap.parse_args()
    d0, d1 = date.fromisoformat(f"{a.year}-{a.start}"), date.fromisoformat(f"{a.year}-{a.end}")
    jobs, d = [], d0
    while d <= d1:
        jobs += [(d, h, m) for h, m in TIMES]
        d += timedelta(days=1)
    os.makedirs("export", exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, row in enumerate(ex.map(job, jobs)):
            if row: rows.append(row)
            if i % 200 == 0: print(f"{i}/{len(jobs)} done, {len(rows)} ok", flush=True)
    rows.sort(key=lambda r: (r["date"], r["time_pt"]))
    with open(f"export/{a.year}_fog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "time_pt", *FG.REGIONS, "grid"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
