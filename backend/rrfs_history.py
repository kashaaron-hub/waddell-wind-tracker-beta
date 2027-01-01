"""RRFS (HRRR's successor) at our 13 points, in the same columns as the HRRR export (queue item 22).

    python rrfs_history.py --start 2026-08-14 --end 2026-09-30 --kinds eve,run9 --procs 4

NOAA keeps every operational run in a free bucket, back to mid August 2026, so nothing has to be saved daily. The evening
run (00Z) and the 5 AM run (12Z) are read the way hrrr_history.py reads HRRR, by byte range. There is no 7 AM run to read: the
full file exists every three hours only (00Z, 03Z ...); the hours between have a 15-minute file with fewer fields.
Two more differences from HRRR: sea-level pressure is MSLET (HRRR's is MSLMA), and the file also carries hourly averages under the
same field names, so only the instantaneous records are kept.
Writes export/<year>_rrfs_x.csv, kinds `eve` and `run9`.
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta

import requests

import hrrr_history as HR

BUCKET = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
FIELDS = {"UGRD:10 m above ground": "10u", "VGRD:10 m above ground": "10v", "TMP:2 m above ground": "2t", "MSLET:mean sea level": "mslma",
          "HPBL:surface": "blh", "DSWRF:surface": "sdswrf", "VIS:surface": "vis"}


def url(run, fh):
    return f"{BUCKET}/rrfs.{run:%Y%m%d}/{run:%H}/rrfs.t{run:%H}z.2dfld.3km.f{fh:03d}.conus.grib2"


def records(idx_text, fh):
    """[(field, first byte, last byte)] of the instantaneous records, in file order. Raises if a field has two of them."""
    L = [x.split(":") for x in idx_text.strip().splitlines()]
    out = [(f"{r[3]}:{r[4]}", int(r[1]), int(L[i + 1][1]) - 1 if i + 1 < len(L) else "") for i, r in enumerate(L)
           if f"{r[3]}:{r[4]}" in FIELDS and r[5] in (f"{fh} hour fcst", "anl")]
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"ambiguous RRFS field in {names}")
    return out


def get(u, rng=None):
    for k in range(4):
        try:
            r = requests.get(u, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception as e:
            err = e
            time.sleep(1 + 2 * k)
    raise err


def job(j):
    d, kind, run, fh = j
    try:
        idx = get(url(run, fh) + ".idx")
        if idx is None:
            return j, []
        rec = records(idx.decode(), fh)
        with ThreadPoolExecutor(4) as ex:
            blobs = list(ex.map(lambda r: get(url(run, fh), r[1:]), rec))
        vals = {}
        for (name, _, _), b in zip(rec, blobs):               # one message at a time: the key comes from the index, not a guess
            vals[FIELDS[name]] = next(iter(HR.decode(b).values()))
        return j, HR.rows_for(vals, d, kind, run + timedelta(hours=fh))
    except Exception as e:
        print(f"{run:%Y%m%d%H} f{fh}: {type(e).__name__} {str(e)[:150]}", file=sys.stderr, flush=True)
        return j, []


def jobs_for(d, kinds):
    """The same runs the HRRR export uses: 00Z for `eve`; 5 AM PT (four hours before 9 AM, 12Z in summer) for `run9`."""
    return [x for x in HR.day_jobs(d) if x[1] == "eve" and "eve" in kinds] + [x for x in HR.day_jobs(d, 4) if x[1] == "run9" and "run9" in kinds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-08-14")
    ap.add_argument("--end", default="2026-09-30")
    ap.add_argument("--kinds", default="eve,run9")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    d, d1, jobs = date.fromisoformat(a.start), date.fromisoformat(a.end), []
    year = d.year
    while d <= d1:
        jobs += jobs_for(d, a.kinds.split(","))
        d += timedelta(days=1)
    rows, empty = [], []
    with ProcessPoolExecutor(a.procs) as ex:
        for i, (j, r) in enumerate(ex.map(job, jobs)):
            rows += r
            empty += [] if r else [f"{j[2]:%m%d%H}f{j[3]}"]
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} files", flush=True)
    print("files with nothing:", empty or "none")
    os.makedirs("export", exist_ok=True)
    with open(f"export/{year}_rrfs_x.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["date"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
