"""Export the GFS forecast as it stood the day before, everything except wind, for the evening model (queue item 21).

    python gfs_dayahead.py --years 2021,2022,2023,2024,2025,2026

Open-Meteo PREVIOUS RUNS API (free). Not the Historical Forecast API: that one joins the first hours of successive runs, so
it is nearly an analysis and would leak. `_previous_day1` is the value forecast about 24 hours ahead, so for tomorrow
afternoon it comes from a run that is out by early evening.
Writes export/<year>_gfs_day1.csv: time_pt (9 AM to 6 PM), point, one column per field. A field the archive does not hold
comes out blank and is counted in the log, so a gap that belongs to one season is seen before anything is trained on it.
"""
import argparse
import calendar
import csv
import os
import time

import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
POINTS = {"waddell_off": (37.05, -122.38), "sac": (38.507, -121.495), "modesto": (37.624, -120.954), "sfo": (37.619, -122.375)}
FIELDS = ["temperature_2m", "dew_point_2m", "pressure_msl", "cloud_cover", "cloud_cover_low", "shortwave_radiation",
          "precipitation", "temperature_850hPa", "geopotential_height_500hPa"]


MISSES = 0            # requests in a row that got no answer; the run stops at 4 rather than hang (2026-12-31: a whole-season request did)


def fetch(point, start, end, fields):
    """Hourly block for one point and one month, None if a field is refused, {} if the server does not answer."""
    global MISSES
    la, lo = POINTS[point]
    p = {"latitude": la, "longitude": lo, "hourly": ",".join(f"{f}_previous_day1" for f in fields), "models": "gfs_global",
         "start_date": start, "end_date": end, "timezone": "America/Los_Angeles"}
    err, t0 = None, time.time()
    for _ in range(2):
        try:
            r = requests.get(URL, params=p, timeout=45)
            if r.status_code == 400:
                print(point, start, "400:", r.text[:200], flush=True)
                return None
            r.raise_for_status()
            MISSES = 0
            return r.json().get("hourly") or {}
        except Exception as e:
            err = e
            time.sleep(4)
    MISSES += 1
    print(f"{point} {start} no answer after {time.time() - t0:.0f}s: {type(err).__name__} {str(err)[:120]}", flush=True)
    if MISSES >= 4:
        raise SystemExit("four requests in a row got no answer: stopping")
    return {}


def rows_from(h, point, fields):
    """{(time, point): {field: value}} for 9 AM to 6 PM. The suffix is matched by prefix: the API may add the model name."""
    out = {}
    for f in fields:
        col = next((h[c] for c in h if c.startswith(f"{f}_previous_day1")), None) or []
        for t, v in zip(h.get("time", []), col):
            if 9 <= int(t[11:13]) <= 18:
                out.setdefault((t, point), {})[f] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2021,2022,2023,2024,2025,2026")
    a = ap.parse_args()
    os.makedirs("export", exist_ok=True)
    good = list(FIELDS)
    for f in FIELDS:                                          # which fields does the archive know at all? (one week each)
        if fetch("sac", "2025-06-01", "2025-06-07", [f]) is None:
            good.remove(f)
    print("fields served:", good, flush=True)
    for y in a.years.split(","):
        got = {}
        for m in range(4, 10):
            for pt in POINTS:
                got.update(rows_from(fetch(pt, f"{y}-{m:02d}-01", f"{y}-{m:02d}-{calendar.monthrange(int(y), m)[1]}", good) or {}, pt, good))
                time.sleep(.5)
        with open(f"export/{y}_gfs_day1.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_pt", "point"] + FIELDS)
            for (t, p), v in sorted(got.items()):
                w.writerow([t, p] + ["" if v.get(f) is None else v[f] for f in FIELDS])
        n = max(len(got), 1)
        print(y, len(got), "rows; filled:", {f: round(sum(v.get(f) is not None for v in got.values()) / n, 2) for f in FIELDS}, flush=True)


if __name__ == "__main__":
    main()
