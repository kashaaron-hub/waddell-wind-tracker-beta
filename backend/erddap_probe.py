"""Do the CeNCOOS stations beside Waddell carry usable wind, live and for all six seasons?

Read-only. Found 2026-12-27 by listing CeNCOOS ERDDAP datasets in a box around Waddell:
  oa2-mbari-buoy                 MBARI OA2 mooring, 37.111 N 122.300 W -- about 1.5 miles off Ano Nuevo
  santa-cruz-wharf-weather-stat  UCSC station on the Santa Cruz wharf, since 2010
The 12-24 station scan covered NDBC only and saw neither. This answers, per season, how many
in-season hours have a wind reading, and prints the variable list so nothing is assumed by name.
"""
import csv
import io
import urllib.parse
import urllib.request

BASE = "https://erddap.cencoos.org/erddap"
UA = {"User-Agent": "waddell-wind-tracker erddap probe (github actions)"}
SETS = ["oa2-mbari-buoy", "santa-cruz-wharf-weather-stat"]


def get(url, n=30_000_000):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            return r.read(n).decode("utf-8", "replace")
    except Exception as e:
        return f"__ERR__ {type(e).__name__} {str(e)[:160]}"


def latest():
    """Is there a fresher copy of OA2? The oa2-mbari-buoy feed uploads about once a day (2026-12-29)."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc); print(f"NOW {now:%Y-%m-%dT%H:%MZ}")
    since = (now - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = get(f"{BASE}/search/index.csv?page=1&itemsPerPage=50&searchFor=mbari")
    ids = [r[-1] for r in csv.reader(io.StringIO(found)) if r][1:] if not found.startswith("__ERR__") else []
    print("CeNCOOS datasets naming MBARI:", ids or found[:200])
    for ds in dict.fromkeys(["oa2-mbari-buoy", "oa2-3"] + [i for i in ids if "oa" in i.lower() or "m1" in i.lower()]):
        info = get(f"{BASE}/info/{ds}/index.csv")
        names = [r[1] for r in csv.reader(io.StringIO(info)) if r and r[0] == "variable"] if not info.startswith("__ERR__") else []
        spd = next((n for n in names if n.startswith("wind_speed") and "gust" not in n and "qc" not in n), None)
        if not spd:
            print(f"  {ds}: no wind speed; {info[:120] if not names else names[:12]}"); continue
        rows = list(csv.reader(io.StringIO(get(f"{BASE}/tabledap/{ds}.csv?time,{spd}&time%3E={since}&{spd}!=NaN"))))[2:]
        print(f"  {ds}: {len(rows)} wind readings in 3 days, newest {max((r[0] for r in rows if r), default='none')}")
    for u in ("https://odss.mbari.org/thredds/catalog/Activity/canon/offseason/Platforms/Moorings/OA2/catalog.html",
              "https://odss.mbari.org/thredds/catalog/Other/routine/Platforms/Moorings/catalog.html"):
        t = get(u); print(u); print("  ", " | ".join(x.strip() for x in __import__("re").sub("<[^>]+>", "\n", t).split("\n") if x.strip())[:1500])


def main():
    latest()
    for ds in SETS:
        print("=" * 78, f"\n{ds}\n", "=" * 78, sep="")
        info = get(f"{BASE}/info/{ds}/index.csv")
        if info.startswith("__ERR__"):
            print("  info:", info); continue
        rows = list(csv.reader(io.StringIO(info)))
        names = [r[1] for r in rows if r and r[0] == "variable"]
        print("  variables:", ", ".join(names))
        for k in ("geospatial_lat_min", "geospatial_lon_min", "time_coverage_start", "time_coverage_end"):
            v = [r[4] for r in rows if len(r) > 4 and r[2] == k]
            print(f"  {k}: {v[0] if v else '?'}")
        spd = next((n for n in names if n.startswith("wind_speed") and "gust" not in n and "qc" not in n), None)
        dr = next((n for n in names if n.startswith("wind_from_direction") and "qc" not in n), None)
        qc = next((n for n in names if spd and n.startswith(spd) and n.endswith("qc_agg")), None)
        print(f"  using speed={spd} dir={dr} qc={qc}")
        if not spd:
            continue
        for y in range(2021, 2027):
            cols = ",".join(c for c in ("time", spd, dr, qc) if c)
            # ERDDAP answers 500 to a raw < or > in the query: they must be percent-encoded.
            q = f"{cols}&time%3E={y}-04-01T00:00:00Z&time%3C{y}-10-01T00:00:00Z&{spd}!=NaN"
            txt = get(f"{BASE}/tabledap/{ds}.csv?{q}")
            if txt.startswith("__ERR__"):
                print(f"  {y}: {txt[:150]}"); continue
            r = list(csv.reader(io.StringIO(txt)))[2:]
            hrs = {x[0][:13] for x in r}
            days = {x[0][:10] for x in r}
            v = sorted(float(x[1]) for x in r if x[1] not in ("", "NaN"))
            good = sum(1 for x in r if qc and x[-1] in ("1", "1.0")) if qc else None
            med = v[len(v) // 2] if v else None
            p99 = v[int(len(v) * 0.99)] if v else None
            print(f"  {y} Apr-Sep: {len(r):6d} readings, {len(hrs):5d} of 4392 hours, {len(days):3d} of 183 days"
                  f" | median {med} m/s, 99th pct {p99}, max {v[-1] if v else None}"
                  + (f" | qc=good on {good}" if qc else ""))
        txt = get(f"{BASE}/tabledap/{ds}.csv?time,{spd}&time%3E=2026-12-20T00:00:00Z&{spd}!=NaN")
        print("  newest wind reading:", txt.strip().splitlines()[-1] if not txt.startswith("__ERR__") else txt[:150])


if __name__ == "__main__":
    main()
