"""Which free NDBC stations exist near Waddell, do they report wind live, and is there an archive?

The dev workspace and WebFetch are both blocked from ndbc.noaa.gov, so this is the only place the
question can be answered -- the same reason hrrr_fields.py runs in Actions.

It does NOT guess station IDs. It reads NDBC's own active-station list and filters by a lat/lon
box, so the answer is "every free NDBC sensor in this stretch of coast", not "the IDs someone
suggested". For each one it then checks the two things that decide whether we could ever use it:

  LIVE    -- realtime2/<ID>.txt exists and carries a non-missing WDIR and WSPD, with a timestamp.
  ARCHIVE -- the per-year historical files exist. No archive means the station can never be
             tested against six seasons of truth, so it can never pass the scoreboard, so it
             cannot enter a model however good it looks live.

    python backend/station_probe.py --box 36.7,37.6,-122.9,-121.8 --years 2021-2026
"""
import argparse, gzip, io, sys, urllib.request, xml.etree.ElementTree as ET

UA = {"User-Agent": "waddell-wind-tracker station probe (github actions)"}
ACTIVE = "https://www.ndbc.noaa.gov/activestations.xml"
RT = "https://www.ndbc.noaa.gov/data/realtime2/{}.txt"
HIST = "https://www.ndbc.noaa.gov/data/historical/stdmet/{}h{}.txt.gz"


def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def head_ok(url):
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status == 200
    except Exception:
        return False


def realtime(sid):
    """(latest timestamp, wind dir, wind speed m/s, rows seen) or None if there is no wind feed."""
    try:
        txt = get(RT.format(sid.upper())).decode("utf-8", "replace")
    except Exception as e:
        return {"error": str(e)[:60]}
    lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
    hdr = [l for l in txt.splitlines() if l.startswith("#")]
    cols = hdr[0].lstrip("#").split() if hdr else []
    if "WDIR" not in cols or "WSPD" not in cols:
        return {"error": "no WDIR/WSPD column"}
    i, j = cols.index("WDIR"), cols.index("WSPD")
    for l in lines:                      # newest row first in realtime2
        f = l.split()
        if len(f) > max(i, j) and f[i] != "MM" and f[j] != "MM":
            return {"t": " ".join(f[:5]), "wdir": f[i], "wspd_ms": f[j], "rows": len(lines)}
    return {"error": f"WDIR/WSPD present but all MM over {len(lines)} rows"}


def archive(sid, years):
    out = {}
    for y in years:
        url = HIST.format(sid.lower(), y)
        ok = head_ok(url)
        if ok:                           # confirm it is a real file with wind, not a stub
            try:
                raw = gzip.GzipFile(fileobj=io.BytesIO(get(url))).read(4000).decode("utf-8", "replace")
                ok = "WSPD" in raw.splitlines()[0]
            except Exception:
                ok = False
        out[y] = ok
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", default="36.7,37.6,-122.9,-121.8", help="lat_lo,lat_hi,lon_lo,lon_hi")
    ap.add_argument("--years", default="2021-2026")
    ap.add_argument("--also", default="", help="extra station IDs to check whatever the box says")
    a = ap.parse_args()
    lo_la, hi_la, lo_lo, hi_lo = map(float, a.box.split(","))
    y0, y1 = map(int, a.years.split("-"))
    years = list(range(y0, y1 + 1))

    root = ET.fromstring(get(ACTIVE))
    print(f"NDBC active-station list: {len(root)} stations\n")
    near = []
    for s in root:
        try:
            la, lo = float(s.get("lat")), float(s.get("lon"))
        except (TypeError, ValueError):
            continue
        if lo_la <= la <= hi_la and lo_lo <= lo <= hi_lo:
            near.append((s.get("id"), s.get("name"), s.get("owner"), s.get("type"), la, lo, s.get("met")))
    for sid in [x.strip() for x in a.also.split(",") if x.strip()]:
        if sid.upper() not in {n[0].upper() for n in near}:
            near.append((sid, "(not in the box -- checked because it was asked for)", "?", "?", None, None, "?"))

    print(f"{len(near)} station(s) in box lat {lo_la}..{hi_la}, lon {lo_lo}..{hi_lo}\n")
    # Waddell Creek, for distance
    WLA, WLO = 37.0960, -122.2770
    import math
    bad = []
    for sid, name, owner, typ, la, lo, met in sorted(near, key=lambda r: (r[4] is None, r[4] or 0)):
        d = ""
        if la is not None:
            dy, dx = (la - WLA) * 69.0, (lo - WLO) * 69.0 * math.cos(math.radians(WLA))
            d = f"{math.hypot(dx, dy):.0f} mi from Waddell"
        print(f"== {sid}  {name}")
        print(f"   owner {owner} · type {typ} · met {met} · {la},{lo} · {d}")
        rt = realtime(sid)
        print(f"   LIVE    {rt}")
        ar = archive(sid, years)
        have = [str(y) for y in years if ar[y]]
        print(f"   ARCHIVE {'none' if not have else ', '.join(have)}"
              f"{'' if len(have) == len(years) else '  <- INCOMPLETE'}")
        if rt.get("error") or len(have) < len(years):
            bad.append(sid)
        print()
    print("Stations with BOTH a live wind feed and a complete archive:",
          ", ".join(s for s, *_ in near if s not in bad) or "NONE")


if __name__ == "__main__":
    main()
