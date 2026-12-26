"""Export a season of free station observations to CSV, for correlating with Waddell Bluff.

    python export_obs.py --year 2026 --start 03-01 --end 09-30

Writes export/<year>_<station>.csv:
  ASOS/AWOS via Iowa State IEM (5-minute HF-METAR where available, plus routine/special reports):
    KHAF Half Moon Bay, KWVI Watsonville, KSFO, KSAC, KMRY, KSQL San Carlos, KPAO Palo Alto, KOAK
  NDBC buoys (historical stdmet, hourly): 46012 Half Moon Bay/Pigeon Pt, 46042 Monterey Bay, 46026 SF
  Stations are selectable by the ASOS, BUOYS and COOPS environment variables (comma lists).
"""
import argparse, csv, gzip, io, os
from datetime import date

import requests

from waddell import config as C
from waddell import sources as S

OUT = "export"
ASOS = [s for s in os.environ.get("ASOS", "HAF,WVI,SFO,SAC,MRY,SQL,PAO,OAK").split(",") if s]
BUOYS = ["46012", "46042", "46026"]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
UA = {"User-Agent": C.USER_AGENT}


def asos(station, d0, d1, tries=4):
    params = [("station", station), ("data", "sknt"), ("data", "drct"), ("data", "gust"),
              ("data", "mslp"), ("data", "tmpf"), ("data", "dwpf"), ("tz", "Etc/UTC"),
              ("format", "onlycomma"), ("latlon", "no"), ("missing", "empty"),
              ("report_type", "1"), ("report_type", "3"), ("report_type", "4"),
              ("year1", d0.year), ("month1", d0.month), ("day1", d0.day),
              ("year2", d1.year), ("month2", d1.month), ("day2", d1.day)]
    import time
    for i in range(tries):
        r = requests.get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params=params, headers=UA, timeout=300)
        if r.status_code == 429:                  # IEM rate limit: back off and retry
            time.sleep(30 * (i + 1)); continue
        r.raise_for_status()
        return r.text
    r.raise_for_status()


def buoy(bid, year, months):
    rows = []
    try:
        r = requests.get(f"https://www.ndbc.noaa.gov/data/historical/stdmet/{bid}h{year}.txt.gz", headers=UA, timeout=120)
        r.raise_for_status()
        # 2026-12-19: read the yearly archive with the stdmet parser, which keeps PRES/ATMP/WTMP.
        # parse_ndbc() drops them, so every buoy export so far has been wind-only and the
        # offshore barometers (46059, 46006) were useless to us even though we fetch the file.
        rows = S.parse_ndbc_stdmet(gzip.decompress(r.content).decode())
    except Exception:
        for m in months:
            try:
                r = requests.get(f"https://www.ndbc.noaa.gov/data/stdmet/{MONTHS[m-1]}/{bid}{m:x}{year}.txt.gz",
                                 headers=UA, timeout=120)
                r.raise_for_status()
                # Same reader as the yearly archive: the monthly files share the layout, and the
                # current season is only ever available here, so without this 2026 has no pressure.
                rows += S.parse_ndbc_stdmet(gzip.decompress(r.content).decode())
            except Exception as e:
                print(f"NDBC {bid} {year}-{m:02d}: {e}")
    if not rows:
        try:
            rows = S.erddap_buoy(bid, f"{year}-{min(months):02d}-01", f"{year}-{max(months):02d}-{__import__('calendar').monthrange(year, max(months))[1]:02d}")
            print(f"{bid} {year}: {len(rows)} rows from ERDDAP")
        except Exception as e:
            print(f"ERDDAP {bid} {year} failed: {e}")
    rows.sort(key=lambda r: r["observed_at"])
    return rows


_COOPS_ALL = {"9413450": "Monterey", "9414290": "San Francisco", "9413745": "Santa Cruz"}
# Selectable like ASOS, so a buoy-only export (e.g. a new candidate buoy over six seasons)
# does not refetch and rewrite tide-station files it has no reason to touch.
COOPS = {k: v for k, v in _COOPS_ALL.items()
         if k in [c for c in os.environ.get("COOPS", ",".join(_COOPS_ALL)).split(",") if c]}


def coops(station, product, d0, d1):
    """NOAA CO-OPS 6-min wind / water temp, fetched month by month (API limit 31 days)."""
    out, cur = [], d0.replace(day=1)
    while cur <= d1:
        nxt = (cur.replace(day=28) + __import__("datetime").timedelta(days=4)).replace(day=1)
        end = min(d1, nxt - __import__("datetime").timedelta(days=1))
        try:
            r = requests.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter",
                             params={"product": product, "station": station, "begin_date": f"{max(cur, d0):%Y%m%d}",
                                     "end_date": f"{end:%Y%m%d}", "time_zone": "gmt", "units": "english",
                                     "format": "csv", "application": "waddell_wind"}, headers=UA, timeout=120)
            r.raise_for_status()
            lines = r.text.strip().splitlines()
            if lines and not lines[0].lower().startswith("error"):
                out += lines[1:] if out else lines
        except Exception as e:
            print(f"CO-OPS {station} {product} {cur:%Y-%m}: {e}")
        cur = nxt
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--start", default="03-01")
    ap.add_argument("--end", default="09-30")
    ap.add_argument("--tag", default="", help="suffix on the year in file names, e.g. w for winter")
    a = ap.parse_args()
    d0, d1 = date.fromisoformat(f"{a.year}-{a.start}"), date.fromisoformat(f"{a.year}-{a.end}")
    os.makedirs(OUT, exist_ok=True)
    import time
    for st in ASOS:
        time.sleep(10)
        try:
            text = asos(st, d0, d1)
            path = os.path.join(OUT, f"{a.year}{a.tag}_K{st}.csv")
            open(path, "w").write(text)
            print(f"K{st}: {text.count(chr(10)) - 1} rows")
        except Exception as e:
            print(f"K{st} failed: {e}")
    for st in COOPS:
        for product in ("wind", "water_temperature"):
            text = coops(st, product, d0, d1)
            open(os.path.join(OUT, f"{a.year}{a.tag}_coops_{st}_{product}.csv"), "w").write(text)
            print(f"CO-OPS {st} {product}: {max(0, text.count(chr(10)) - 1)} rows")
    for bid in [b for b in os.environ.get("BUOYS", ",".join(BUOYS)).split(",") if b]:
        rows = buoy(bid, a.year, range(d0.month, d1.month + 1))
        with open(os.path.join(OUT, f"{a.year}{a.tag}_{bid}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["observed_at", "direction_deg", "speed_kt", "gust_kt", "wave_ft",
                                              "period_s", "wave_dir_deg", "pressure_mb", "air_temp_c", "water_temp_c"],
                               extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"{bid}: {len(rows)} rows")


if __name__ == "__main__":
    main()
