"""Pull HRRR model values around Waddell from NOAA's free archive on AWS (noaa-hrrr-bdp-pds).

    python hrrr_history.py --year 2024 --start 03-01 --end 09-30

Per day it reads only the needed fields (byte ranges via the .idx files):
  * 9am analysis     – what the atmosphere looked like at the morning call (fills buoy outages)
  * 9am-run forecast – the model's own afternoon forecast made at 9am (f04-f07 -> 1-4pm)
  * evening forecast – the 00Z run (4-5pm PT the evening before) for 1-4pm next day
Fields: 10 m wind (u, v), mean sea level pressure, 2 m temperature at the POINTS below.

Writes export/<year>_hrrr.csv: date, kind, valid_pt, point, u_kt, v_kt, spd_kt, dir_deg, mslp_mb, t_f
"""
import argparse, csv, math, os, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import requests

PT = ZoneInfo("America/Los_Angeles")
BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
FIELDS = ["UGRD:10 m above ground", "VGRD:10 m above ground", "MSLMA:mean sea level", "TMP:2 m above ground"]
POINTS = {                       # name: (lat, lon)
    "waddell":      (37.095, -122.280),
    "waddell_off":  (37.050, -122.380),   # ~10 km offshore of the beach
    "anonuevo_off": (37.080, -122.400),
    "b46012":       (37.361, -122.881),   # Half Moon Bay buoy
    "b46042":       (36.785, -122.398),   # Monterey Bay buoy
    "b46026":       (37.755, -122.839),   # San Francisco buoy
    "hmb":          (37.513, -122.501),
    "sfo":          (37.619, -122.375),
    "sac":          (38.507, -121.495),
    "sjc":          (37.362, -121.929),
    "salinas":      (36.664, -121.608),
    "modesto":      (37.624, -120.954),
    "ridge":        (37.170, -122.140),   # Santa Cruz Mtns crest above Big Basin
}
DECODE = threading.Lock()
_IDX = {}


def ranges_for(idx_text, fields):
    lines = [l.split(":") for l in idx_text.strip().splitlines()]
    out = []
    for i, l in enumerate(lines):
        name = f"{l[3]}:{l[4]}"
        if name in fields:
            start = int(l[1])
            end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else ""
            out.append((name, start, end))
    return out


def fetch(run_utc, fh):
    base = f"{BUCKET}/hrrr.{run_utc:%Y%m%d}/conus/hrrr.t{run_utc:%H}z.wrfsfcf{fh:02d}.grib2"
    for attempt in range(4):
        try:
            idx = requests.get(base + ".idx", timeout=60)
            if idx.status_code == 404:
                return None
            idx.raise_for_status()
            blob = b""
            for name, a, b in ranges_for(idx.text, FIELDS):
                r = requests.get(base, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                r.raise_for_status()
                blob += r.content
            return blob
        except Exception as e:
            err = e
    print(f"{run_utc:%Y%m%d%H} f{fh:02d} failed: {err}", file=sys.stderr)
    return None


def decode(blob):
    import pygrib
    with DECODE:
        with tempfile.NamedTemporaryFile(suffix=".grib2") as f:
            f.write(blob); f.flush()
            g = pygrib.open(f.name)
            vals = {}
            for msg in g:
                if "grid" not in _IDX:
                    lats, lons = msg.latlons()
                    _IDX["grid"] = {p: np.unravel_index(np.argmin((lats - la) ** 2 + ((lons - lo) * math.cos(math.radians(la))) ** 2), lats.shape)
                                    for p, (la, lo) in POINTS.items()}
                arr = msg.values
                vals[msg.shortName] = {p: float(arr[ij]) for p, ij in _IDX["grid"].items()}
            g.close()
    return vals


def rows_for(vals, d, kind, valid_utc):
    out = []
    u, v = vals.get("10u", {}), vals.get("10v", {})
    for p in POINTS:
        uk = u.get(p); vk = v.get(p)
        spd = dirn = None
        if uk is not None and vk is not None:
            # HRRR winds are grid-relative (Lambert, lov -97.5, tangent 38.5): rotate to true north
            ang = math.sin(math.radians(38.5)) * math.radians(POINTS[p][1] + 97.5)
            uk, vk = (math.cos(ang) * uk + math.sin(ang) * vk) * 1.94384, (-math.sin(ang) * uk + math.cos(ang) * vk) * 1.94384
            spd = round(math.hypot(uk, vk), 1)
            dirn = round((math.degrees(math.atan2(-uk, -vk)) + 360) % 360)   # direction wind comes FROM
        msl = vals.get("mslma", vals.get("prmsl", {})).get(p)
        t = vals.get("2t", {}).get(p)
        out.append({"date": str(d), "kind": kind, "valid_pt": f"{valid_utc.astimezone(PT):%H:%M}", "point": p,
                    "u_kt": None if uk is None else round(uk, 1), "v_kt": None if vk is None else round(vk, 1),
                    "spd_kt": spd, "dir_deg": dirn,
                    "mslp_mb": None if msl is None else round(msl / 100, 1),
                    "t_f": None if t is None else round((t - 273.15) * 9 / 5 + 32, 1)})
    return out


def day_jobs(d, lag=0):
    """lag > 0: use the run made `lag` hours before 9am (what is actually published by the 9am call; the 9am run itself
    lands around 10:30). Kinds keep their names (anl9 = valid 9am, run9 = valid 1-4pm); the evening run is skipped."""
    nine = datetime(d.year, d.month, d.day, 9, tzinfo=PT).astimezone(timezone.utc)
    if lag:
        run = nine - timedelta(hours=lag)
        return [(d, "anl9", run, lag)] + [(d, "run9", run, fh + lag) for fh in (4, 5, 6, 7)]
    eve = datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc)          # 00Z run = 4-5pm PT the evening before
    jobs = [(d, "anl9", nine, 0)]
    jobs += [(d, "run9", nine, fh) for fh in (4, 5, 6, 7)]          # 1pm-4pm from the 9am run
    first = int((datetime(d.year, d.month, d.day, 13, tzinfo=PT).astimezone(timezone.utc) - eve).total_seconds() // 3600)
    jobs += [(d, "eve", eve, fh) for fh in range(first, first + 4)]  # 1pm-4pm from yesterday evening's run
    return jobs


def job(j):
    d, kind, run, fh = j
    blob = fetch(run, fh)
    if not blob:
        return []
    try:
        return rows_for(decode(blob), d, kind, run + timedelta(hours=fh))
    except Exception as e:
        print(f"decode {run:%Y%m%d%H} f{fh}: {e}", file=sys.stderr)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--start", default="03-01")
    ap.add_argument("--end", default="09-30")
    ap.add_argument("--tag", default="", help="suffix on the year in file names, e.g. w for winter")
    ap.add_argument("--lag", type=int, default=0, help="hours before 9am of the run to use (2 = what is out at the 9am call)")
    a = ap.parse_args()
    d0, d1 = date.fromisoformat(f"{a.year}-{a.start}"), date.fromisoformat(f"{a.year}-{a.end}")
    jobs, d = [], d0
    while d <= d1:
        jobs += day_jobs(d, a.lag); d += timedelta(days=1)
    rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            rows += r
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} files, {len(rows)} rows", flush=True)
    os.makedirs("export", exist_ok=True)
    rows.sort(key=lambda r: (r["date"], r["kind"], r["valid_pt"], r["point"]))
    with open(f"export/{a.year}{a.tag}_hrrr.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["date"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
