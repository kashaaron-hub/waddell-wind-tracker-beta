"""Pull HRRR model values around Waddell from NOAA's free archive on AWS (noaa-hrrr-bdp-pds).

    python hrrr_history.py --year 2024 --start 03-01 --end 09-30

Per day it reads only the needed fields (byte ranges via the .idx files):
  * 9am analysis     – what the atmosphere looked like at the morning call (fills buoy outages)
  * 9am-run forecast – the model's own afternoon forecast made at 9am (f04-f07 -> 1-4pm)
  * evening forecast – the 00Z run (4-5pm PT the evening before) for 1-4pm next day
Fields: 10 m wind (u, v), mean sea level pressure, 2 m temperature at the POINTS below.

Writes export/<year>_hrrr.csv: date, kind, valid_pt, point, u_kt, v_kt, spd_kt, dir_deg, mslp_mb, t_f

With --levels it reads the pressure-level file instead (`wrfprsf##.grib2`, same bucket, same naming
and the same .idx byte ranges) and writes export/<year>_hrrr_prs.csv: date, kind, valid_pt, point,
level_mb, u_kt, v_kt, spd_kt, dir_deg, hgt_m, t_f. Every surface feature the model has is at ground
level, so the wind a thousand feet up -- the momentum reservoir available to mix down, which the
forecaster corrects surface output upward for by hand -- is a whole category the model cannot see
(queue item 9). Nothing here decides whether it helps; the scoreboard does.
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
# Extra surface fields, verified against a real .idx by hrrr_fields.py on 2026-12-22. OPT-IN: the
# live tracker keeps fetching the four above and nothing more, because tripling the bytes on every
# 15-minute run to carry columns that have not passed the scoreboard would be paying the cost of an
# idea before it earns it. The history export passes extra=True so the candidates can be tested.
def extra_fields():
    import hrrr_fields
    return list(hrrr_fields.decode_keys())
# Heights measured on the 2026-08-01 probe: 975 mb ~ 1000 ft, 950 ~ 1800 ft, 925 ~ 2650 ft,
# 850 ~ 5100 ft, 700 ~ 10600 ft, 500 the steering level. 925 was assumed to be the 1000 ft the
# forecaster corrects for and is not; 975 is.
LEVELS = [975, 950, 925, 850, 700, 500]
PRS_FIELDS = [f"{v}:{mb} mb" for mb in LEVELS for v in ("UGRD", "VGRD", "HGT", "TMP")]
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
# --wide (history tests only, never the live tracker): the large-scale pattern the 13 local points cannot see.
# Heights and temperatures aloft, and sea-level pressure, from the open ocean to Utah and Oregon to the SoCal bight.
WIDE = {"off_w": (37.0, -127.5), "off_nw": (41.0, -127.0), "eureka": (40.8, -124.3), "oregon": (43.5, -124.0), "redding": (40.5, -122.3),
        "napa": (38.2, -122.3), "stockton": (37.9, -121.3), "reno": (39.5, -119.8), "tonopah": (38.1, -117.1), "vegas": (36.1, -115.2),
        "bakersfield": (35.4, -119.0), "conception": (34.4, -121.0), "bight": (33.0, -119.0), "slc": (40.8, -112.0),
        "waddell_off": POINTS["waddell_off"], "ridge": POINTS["ridge"], "sac": POINTS["sac"], "b46012": POINTS["b46012"], "modesto": POINTS["modesto"]}
WIDE_LEVELS = [925, 850, 700, 500]
WIDE_FIELDS = [f"{v}:{mb} mb" for mb in WIDE_LEVELS for v in ("UGRD", "VGRD", "HGT", "TMP")] + ["MSLMA:mean sea level"]
DECODE = threading.Lock()
_IDX = {}


def ranges_for(idx_text, fields):
    """Byte ranges for each requested field. Raises if one matches zero or several records.

    It used to keep EVERY match, so a field naming two records (APCP has one per accumulation
    window) fetched both, and decode -- which keys by shortName -- kept whichever came last. The
    column then looked like the quantity asked for and sometimes was not. Nothing raised. Found by
    hrrr_fields.py on 2026-12-22, which is also why the extra fields carry their verified
    shortName rather than a guessed one.
    """
    lines = [l.split(":") for l in idx_text.strip().splitlines()]
    out = []
    for i, l in enumerate(lines):
        name = f"{l[3]}:{l[4]}"
        if name in fields:
            start = int(l[1])
            end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else ""
            out.append((name, start, end))
    seen = [n for n, _, _ in out]
    dupes = sorted({n for n in seen if seen.count(n) > 1})
    if dupes:
        raise ValueError(f"ambiguous HRRR field(s) {dupes}: each matches several .idx records. "
                         "Disambiguate by accumulation window; see hrrr_fields.BLOCKED.")
    # A MISSING field is deliberately not an error: it yields no byte range, so the column comes
    # out blank, which is visible downstream (features_present) and is how the pressure-level path
    # has always tolerated a run that lacks a level. Only AMBIGUITY is fatal, because that is the
    # case that silently returns the wrong quantity rather than none.
    return out


def fetch(run_utc, fh, levels=False, extra=False):
    kind = "wrfprsf" if levels else "wrfsfcf"
    base = f"{BUCKET}/hrrr.{run_utc:%Y%m%d}/conus/hrrr.t{run_utc:%H}z.{kind}{fh:02d}.grib2"
    for attempt in range(4):
        try:
            idx = requests.get(base + ".idx", timeout=60)
            if idx.status_code == 404:
                return None
            idx.raise_for_status()
            blob = b""
            # extra: True = every verified field (history export); a list = just those (the live models)
            more = [] if not extra else extra_fields() if extra is True else list(extra)
            want = WIDE_FIELDS if levels == "wide" else PRS_FIELDS if levels else FIELDS + more
            for name, a, b in ranges_for(idx.text, want):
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
                    for p, ij in _IDX["grid"].items():
                        off = math.hypot(lats[ij] - POINTS[p][0], (lons[ij] - POINTS[p][1]) * math.cos(math.radians(POINTS[p][0]))) * 111
                        if off > 5: print(f"WARNING {p} is {off:.0f} km from the nearest grid cell", flush=True)
                arr = msg.values
                key = msg.shortName if msg.typeOfLevel != "isobaricInhPa" else (msg.shortName, int(msg.level))
                vals[key] = {p: float(arr[ij]) for p, ij in _IDX["grid"].items()}
            g.close()
    return vals


def to_true(uk, vk, lon):
    """HRRR winds are grid-relative (Lambert, lov -97.5, tangent 38.5): rotate to true north, in kt."""
    ang = math.sin(math.radians(38.5)) * math.radians(lon + 97.5)
    uk, vk = (math.cos(ang) * uk + math.sin(ang) * vk) * 1.94384, (-math.sin(ang) * uk + math.cos(ang) * vk) * 1.94384
    return round(uk, 1), round(vk, 1), round(math.hypot(uk, vk), 1), round((math.degrees(math.atan2(-uk, -vk)) + 360) % 360)


def prs_rows_for(vals, d, kind, valid_utc):
    """One row per point per pressure level."""
    out = []
    for p in POINTS:
        for mb in LEVELS:
            uk, vk = vals.get(("u", mb), {}).get(p), vals.get(("v", mb), {}).get(p)
            spd = dirn = None
            if uk is not None and vk is not None:
                uk, vk, spd, dirn = to_true(uk, vk, POINTS[p][1])
            hgt = vals.get(("gh", mb), {}).get(p)
            t = vals.get(("t", mb), {}).get(p)
            out.append({"date": str(d), "kind": kind, "valid_pt": f"{valid_utc.astimezone(PT):%H:%M}",
                        "point": p, "level_mb": mb,
                        "u_kt": uk, "v_kt": vk, "spd_kt": spd, "dir_deg": dirn,
                        "hgt_m": None if hgt is None else round(hgt),
                        "t_f": None if t is None else round((t - 273.15) * 9 / 5 + 32, 1)})
    return out


def wide_rows_for(vals, d, kind, valid_utc):
    rows = prs_rows_for(vals, d, kind, valid_utc)
    msl = vals.get("mslma", vals.get("prmsl", {}))
    for r in rows:
        r["mslp_mb"] = None if msl.get(r["point"]) is None else round(msl[r["point"]] / 100, 1)
    return rows


def rows_for(vals, d, kind, valid_utc):
    out = []
    u, v = vals.get("10u", {}), vals.get("10v", {})
    for p in POINTS:
        uk = u.get(p); vk = v.get(p)
        spd = dirn = None
        if uk is not None and vk is not None:
            uk, vk, spd, dirn = to_true(uk, vk, POINTS[p][1])
        msl = vals.get("mslma", vals.get("prmsl", {})).get(p)
        t = vals.get("2t", {}).get(p)
        row = {"date": str(d), "kind": kind, "valid_pt": f"{valid_utc.astimezone(PT):%H:%M}", "point": p,
               "u_kt": None if uk is None else round(uk, 1), "v_kt": None if vk is None else round(vk, 1),
               "spd_kt": spd, "dir_deg": dirn,
               "mslp_mb": None if msl is None else round(msl / 100, 1),
               "t_f": None if t is None else round((t - 273.15) * 9 / 5 + 32, 1)}
        row.update(extra_row(vals, p))
        out.append(row)
    return out


# Verified shortName -> (column, converter). The shortNames come from the 2026-12-22 probe, not from
# a field-name table: hrrr_fields.py records both. Columns are None when the field was not fetched,
# so the CSV schema is the same whether or not --extra was passed and the live path is unaffected.
def _f(k):
    return None if k is None else round(k * 9 / 5 - 459.67, 1)          # kelvin -> F


EXTRA_COLS = {
    "blh":    ("pbl_ft",    lambda v: round(v * 3.28084)),              # m -> ft, as marine_layer_ft
    "tcc":    ("cloud_tot", lambda v: round(v, 1)),                     # %
    "lcc":    ("cloud_low", lambda v: round(v, 1)),
    "mcc":    ("cloud_mid", lambda v: round(v, 1)),
    "hcc":    ("cloud_high", lambda v: round(v, 1)),
    "2r":     ("rh_pct",    lambda v: round(v, 1)),
    "2d":     ("dewp_f",    _f),
    "prate":  ("prate_mmhr", lambda v: round(v * 3600, 3)),             # kg/m2/s -> mm/h
    "gust":   ("gust_kt",   lambda v: round(v * 1.94384, 1)),           # m/s -> kt
    "vis":    ("vis_mi",    lambda v: round(v / 1609.34, 2)),           # m -> miles
    "sdswrf": ("solar_wm2", lambda v: round(v, 1)),
    "sp":     ("psfc_mb",   lambda v: round(v / 100, 1)),               # Pa -> mb
}


def extra_row(vals, point):
    out = {}
    for key, (col, conv) in EXTRA_COLS.items():
        v = (vals.get(key) or {}).get(point)
        out[col] = None if v is None else conv(v)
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
    d, kind, run, fh, levels, extra = j
    # fetch() used to sit OUTSIDE this try. ranges_for can now raise on an ambiguous field, and HRRR
    # has changed version repeatedly across 2021-26, so one odd archived file could have killed an
    # entire six-season backfill hours in. One bad file should cost that file, not the run.
    try:
        blob = fetch(run, fh, levels, extra)
    except Exception as e:
        print(f"fetch {run:%Y%m%d%H} f{fh}: {type(e).__name__}: {e}", file=sys.stderr)
        return []
    if not blob:
        return []
    try:
        shape = wide_rows_for if levels == "wide" else prs_rows_for if levels else rows_for
        return shape(decode(blob), d, kind, run + timedelta(hours=fh))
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
    ap.add_argument("--levels", action="store_true", help="read the pressure-level file (wrfprsf) instead of the surface one")
    ap.add_argument("--extra", action="store_true",
                    help="also pull the verified extra surface fields (hrrr_fields.CANDIDATES): "
                         "boundary layer height, cloud, humidity, gust, visibility, solar, surface "
                         "pressure, precip rate. Writes a _x file so the existing export is kept "
                         "for the four-field regression check.")
    ap.add_argument("--wide", action="store_true", help="heights, temperatures and winds aloft at the WIDE points -> _wide file")
    ap.add_argument("--late", action="store_true", help="only the 5, 6 and 7pm forecast hours (the 13-16 export stops at 4pm) -> _late file")
    a = ap.parse_args()
    if a.wide:
        a.levels = "wide"; POINTS.clear(); POINTS.update(WIDE); LEVELS[:] = WIDE_LEVELS
    if a.late and not a.lag:
        ap.error("--late needs --lag (5-7pm from the run that is out at the morning call)")
    d0, d1 = date.fromisoformat(f"{a.year}-{a.start}"), date.fromisoformat(f"{a.year}-{a.end}")
    jobs, d = [], d0
    while d <= d1:
        if a.late:
            run = day_jobs(d, a.lag)[0][2]
            jobs += [(d, "late", run, h + a.lag, a.levels, a.extra) for h in (8, 9, 10)]; d += timedelta(days=1); continue
        jobs += [j + (a.levels, a.extra) for j in day_jobs(d, a.lag) if not a.wide or j[3] - a.lag in (0, 4, 7)]; d += timedelta(days=1)
    rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            rows += r
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} files, {len(rows)} rows", flush=True)
    os.makedirs("export", exist_ok=True)
    rows.sort(key=lambda r: (r["date"], r["kind"], r["valid_pt"], r["point"]))
    name = f"export/{a.year}{a.tag}_hrrr{'_wide' if a.wide else '_prs' if a.levels else ''}{'_x' if a.extra else ''}{'_late' if a.late else ''}.csv"
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["date"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows to {name}")


if __name__ == "__main__":
    main()
