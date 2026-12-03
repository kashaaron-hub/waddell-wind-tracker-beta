"""Archive of free public wind forecasts for Waddell Beach, to compare with the iKitesurf Bluff sensor.

    python free_forecasts.py --start 2024-04-01 --end 2026-09-30

Open-Meteo Previous Runs API (free): the forecast as it stood 1 day before (…_previous_day1, i.e. what a free app
showed the evening before) and the latest run (…_previous_day0, about what it showed that morning), hourly, 10 m wind,
mph. Models: GFS global (pure GFS, what windy.app free shows; gfs_seamless swaps in HRRR in the US), ECMWF IFS, ICON, HRRR, and Open-Meteo's best match.
Archive starts January 2024 for most models.

Writes export/free_forecasts.csv: model, time_pt, lead (day0/day1), wind_mph, gust_mph, dir_deg
"""
import argparse, csv, os, sys, time

import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LAT, LON = 37.095, -122.280            # Waddell Beach (same point as the HRRR 'waddell' point)
MODELS = ["gfs_global", "gfs025", "gfs_seamless", "ecmwf_ifs025", "icon_seamless", "ncep_hrrr_conus", "best_match"]
VARS = ["wind_speed_10m", "wind_gusts_10m", "wind_direction_10m"]


def fetch(model, start, end):
    hourly = ",".join(f"{v}_previous_day{k}" for v in VARS for k in (0, 1))
    for attempt in range(4):
        try:
            r = requests.get(URL, params={"latitude": LAT, "longitude": LON, "hourly": hourly, "models": model,
                                          "start_date": start, "end_date": end, "wind_speed_unit": "mph",
                                          "timezone": "America/Los_Angeles"}, timeout=120)
            r.raise_for_status()
            return r.json().get("hourly") or {}
        except Exception as e:
            err = e
            time.sleep(5 * (attempt + 1))
    print(f"{model} {start}..{end} failed: {err}", file=sys.stderr)
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-04-01")
    ap.add_argument("--end", default="2026-09-30")
    a = ap.parse_args()
    rows = []
    y0, y1 = int(a.start[:4]), int(a.end[:4])
    for model in MODELS:
        for y in range(y0, y1 + 1):
            s, e = max(a.start, f"{y}-04-01"), min(a.end, f"{y}-09-30")
            if s > e:
                continue
            h = fetch(model, s, e)
            print(f"{model} {y} keys: {sorted(h)[:8]}", flush=True)
            col = lambda v, k: (next((h[c] for c in h if c.startswith(f"{v}_previous_day{k}")), None)
                                or (h.get(v) if k == 0 else None) or [])   # day0 comes back without the suffix
            series = {(v, k): col(v, k) for v in VARS for k in (0, 1)}
            at = lambda v, k, i: series[(v, k)][i] if i < len(series[(v, k)]) else None
            for i, t in enumerate(h.get("time", [])):
                hr = int(t[11:13])
                if not 8 <= hr <= 20:
                    continue
                for k in (0, 1):
                    w = at("wind_speed_10m", k, i)
                    if w is None:
                        continue
                    rows.append({"model": model, "time_pt": t, "lead": f"day{k}", "wind_mph": w,
                                 "gust_mph": at("wind_gusts_10m", k, i), "dir_deg": at("wind_direction_10m", k, i)})
            print(f"{model} {y}: {len(rows)} rows so far", flush=True)
            time.sleep(2)
    os.makedirs("export", exist_ok=True)
    with open("export/free_forecasts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "time_pt", "lead", "wind_mph", "gust_mph", "dir_deg"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
