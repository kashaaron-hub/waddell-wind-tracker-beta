"""Export the GFS forecast as it stood the day before, everything except wind, for the evening model (queue item 21).

    python gfs_dayahead.py --years 2021,2022,2023,2024,2025,2026

Open-Meteo PREVIOUS RUNS API (free). Not the Historical Forecast API: that one joins the first hours of successive runs, so
it is nearly an analysis and would leak. `_previous_day1` is the value forecast about 24 hours ahead, so for tomorrow
afternoon it comes from a run that is out by early evening.
Writes export/<year>_gfs_day1.csv: time_pt (9 AM to 6 PM), point, one column per field. A field the archive does not hold
comes out blank and is counted in the log, so a gap that belongs to one season is seen before anything is trained on it.
"""
import argparse
import csv
import os
import sys
import time

import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
POINTS = {"waddell_off": (37.05, -122.38), "sac": (38.507, -121.495), "modesto": (37.624, -120.954), "sfo": (37.619, -122.375)}
FIELDS = ["temperature_2m", "dew_point_2m", "pressure_msl", "cloud_cover", "cloud_cover_low", "shortwave_radiation",
          "precipitation", "temperature_850hPa", "geopotential_height_500hPa"]


def fetch(start, end, fields):
    p = {"latitude": ",".join(str(v[0]) for v in POINTS.values()), "longitude": ",".join(str(v[1]) for v in POINTS.values()),
         "hourly": ",".join(f"{f}_previous_day1" for f in fields), "models": "gfs_global", "start_date": start, "end_date": end,
         "timezone": "America/Los_Angeles"}
    err = None
    for k in range(4):
        try:
            r = requests.get(URL, params=p, timeout=120)
            if r.status_code == 400:
                print("400:", r.text[:300], file=sys.stderr)
                return None
            r.raise_for_status()
            j = r.json()
            return j if isinstance(j, list) else [j]
        except Exception as e:
            err = e
            time.sleep(8 * (k + 1))
    print(f"{start}..{end} failed: {err}", file=sys.stderr)
    return []


def rows_from(blocks, fields):
    """{(time, point): {field: value}} for 9 AM to 6 PM. The suffix is matched by prefix: the API may add the model name."""
    out = {}
    for name, b in zip(POINTS, blocks):
        h = b.get("hourly") or {}
        for f in fields:
            col = next((h[c] for c in h if c.startswith(f"{f}_previous_day1")), None) or []
            for t, v in zip(h.get("time", []), col):
                if 9 <= int(t[11:13]) <= 18:
                    out.setdefault((t, name), {})[f] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2021,2022,2023,2024,2025,2026")
    a = ap.parse_args()
    os.makedirs("export", exist_ok=True)
    for y in a.years.split(","):
        got = {}
        for s, e in (("04-01", "06-30"), ("07-01", "09-30")):
            bl = fetch(f"{y}-{s}", f"{y}-{e}", FIELDS)
            if bl is None:                                    # one unknown field fails the whole request: ask one at a time
                for f in FIELDS:
                    for k, v in rows_from(fetch(f"{y}-{s}", f"{y}-{e}", [f]) or [], [f]).items():
                        got.setdefault(k, {}).update(v)
            else:
                got.update(rows_from(bl, FIELDS))
            time.sleep(2)
        with open(f"export/{y}_gfs_day1.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_pt", "point"] + FIELDS)
            for (t, p), v in sorted(got.items()):
                w.writerow([t, p] + ["" if v.get(f) is None else v[f] for f in FIELDS])
        n = max(len(got), 1)
        print(y, len(got), "rows; filled:", {f: round(sum(v.get(f) is not None for v in got.values()) / n, 2) for f in FIELDS}, flush=True)


if __name__ == "__main__":
    main()
