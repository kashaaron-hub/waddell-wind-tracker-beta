"""Export a season of CeNCOOS ERDDAP station readings to CSV, for the six-season harness.

    python erddap_history.py --year 2021 --start 04-01 --end 09-30 --sets scwharf

Writes export/<year>_<tag>.csv, one row per reading, times in UTC.

Why this exists (found 2026-12-27, `new-sources-scan-2026-12-27.md`): CeNCOOS carries two
stations beside Waddell that no earlier scan saw, because the 12-24 scan covered NDBC's list only.

  scwharf  santa-cruz-wharf-weather-stat  UCSC, Santa Cruz wharf, hourly means of wind, direction,
           gust, pressure, air temperature, humidity and solar irradiance. 149-181 in-season days
           in EVERY one of the six seasons, so unlike OA2 it can go through the full harness.
           It is NOT a Waddell proxy (median wind 1.6 m/s; it sits in the lee of the point). Its
           value is as a CONTRAST: Santa Cruz calm or southerly while the outer coast blows is the
           eddy / wind-shadow picture.
  oa2      oa2-mbari-buoy  MBARI mooring 1.5 miles off Ano Nuevo. Exported for the nowcast only --
           it is blank in 2023, 2024 and almost all of 2025, so its missingness is
           year-determined and it must NEVER enter the 9am table (the 46012 confound).

Run from Actions: the dev workspace is blocked from erddap.cencoos.org.
"""
import argparse
import csv
import io
import os
import urllib.parse
import urllib.request
from datetime import date, timedelta

BASE = "https://erddap.cencoos.org/erddap"
UA = {"User-Agent": "waddell-wind-tracker (github actions)"}
OUT = "export"

# dataset id, and the variables to pull under the names we keep them by.
SETS = {
    "scwharf": (
        "santa-cruz-wharf-weather-stat",
        [
            ("wind_speed_cm_time__mean_over_pt1h", "speed_ms"),
            ("wind_from_direction_cm_time__mean_over_pt1h", "direction_deg"),
            ("wind_speed_of_gust", "gust_ms"),
            ("air_pressure", "pressure_mb"),
            ("air_temperature_cm_time__mean_over_pt1h", "air_temp_c"),
            ("relative_humidity_cm_time__mean_over_pt1h", "humidity_pct"),
            ("solar_irradiance_cm_time__mean_over_pt1h", "solar_wm2"),
        ],
    ),
    "oa2": (
        "oa2-mbari-buoy",
        [
            ("wind_speed", "speed_ms"),
            ("wind_from_direction", "direction_deg"),
            ("air_temperature", "air_temp_c"),
            ("air_pressure_at_mean_sea_level", "pressure_mb"),
            ("sea_water_temperature", "water_temp_c"),
        ],
    ),
}

# Seen in the raw feed: spikes to 146-154 m/s. A real reading at this coast is under 30.
SPEED_MAX_MS = 40.0


def fetch(ds, variables, d0, d1):
    cols = ",".join(["time"] + [v for v, _ in variables])
    # ERDDAP answers HTTP 500 to a raw < or > in the query: percent-encode both.
    q = (f"{cols}&time%3E={d0.isoformat()}T00:00:00Z"
         f"&time%3C{d1.isoformat()}T00:00:00Z")
    url = f"{BASE}/tabledap/{ds}.csv?{q}"
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:          # ERDDAP: 404 means no rows in the range, not a missing dataset
            return ""
        raise


def rows_from(txt, variables):
    if not txt.strip():
        return []
    r = list(csv.reader(io.StringIO(txt)))
    assert r and r[0][0] == "time", "unexpected ERDDAP header"
    out = []
    speed_i = next((i for i, (_, k) in enumerate(variables, start=1) if k == "speed_ms"), None)
    for row in r[2:]:                                   # row 1 is the header, row 2 the units
        rec = list(row)
        for i in range(1, len(rec)):
            if rec[i] == "NaN":
                rec[i] = ""
        if speed_i is not None and rec[speed_i]:
            try:
                if float(rec[speed_i]) > SPEED_MAX_MS:  # clip the known spikes, keep the row
                    rec[speed_i] = ""
            except ValueError:
                rec[speed_i] = ""
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--start", default="04-01")
    ap.add_argument("--end", default="09-30")
    ap.add_argument("--tag", default="")
    ap.add_argument("--sets", default=os.environ.get("ERDDAP_SETS", "scwharf"))
    a = ap.parse_args()

    m0, d0_ = (int(x) for x in a.start.split("-"))
    m1, d1_ = (int(x) for x in a.end.split("-"))
    d0 = date(a.year, m0, d0_)
    d1 = date(a.year, m1, d1_)
    end_excl = d1 + timedelta(days=1)      # ERDDAP's upper bound is exclusive
    os.makedirs(OUT, exist_ok=True)

    for name in [s for s in a.sets.split(",") if s]:
        ds, variables = SETS[name]
        txt = fetch(ds, variables, d0, end_excl)
        rows = rows_from(txt, variables)
        path = f"{OUT}/{a.year}{a.tag}_{name}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["observed_at"] + [k for _, k in variables])
            w.writerows(rows)
        days = len({r[0][:10] for r in rows})
        print(f"{path}: {len(rows)} readings, {days} days "
              f"({d0} to {d1})")


if __name__ == "__main__":
    main()
