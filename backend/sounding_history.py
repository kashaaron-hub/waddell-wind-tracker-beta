"""Oakland soundings and morning pressure gradients, six seasons, from the IEM archive.

Two jobs in one pass (queue 16b):

  1. REPAIR marine_layer_ft. It is a LIVE input to the 9am model and <=50 ft on 290 of 872
     in-season values across six seasons -- not surface inversions (the user's independent
     extraction from the same balloon puts those at 12% of days) but a floor value standing in for
     "no base found". Its junk bucket's good-day rate is 51.7%, the base rate. It is built from
     balloon scratch CSVs with no export workflow, which is why nobody could check it and why the
     tables cannot be rebuilt. Re-deriving it here fixes the input AND makes the tables rebuildable.

  2. SUPPLY the two genuinely new candidates for all six seasons: SFO-WMC (a Great Basin axis we
     have never had; r = 0.21 with our `grad`) and inversion strength (we have it as `inv_9am` and
     exclude it from the live model). Neither can be scored from 2026 alone: a column present in
     one year only has missingness perfectly determined by year, the buoy-46012 confound of 12-19.

Definitions follow the user's Sheet exactly, so the two extractions are comparable:
  main inversion base -- bottom of the strongest temperature rise of >=1 C starting below 8,200 ft
  lowest inversion base -- the lowest rise of >=1 C starting above 100 ft
  sounding status -- ok / surface inversion (warming from the ground) / no inversion / missing
THE STATUS IS A COLUMN, NOT A BLANK. A surface inversion is a state, not a missing measurement,
and the current column's whole fault is conflating the two.

Pressures are read a few minutes before 5am, 8am and 8pm Pacific. 2pm is deliberately NOT
exported: the user's own note calls it hindsight, and a morning call must never see it. The 8pm
set is for the evening-before call and is dated to the day it was MEASURED, not the day forecast.

    python backend/sounding_history.py --year 2026 --start 04-01 --end 09-30
"""
import argparse, csv, io, json, os, sys, time, urllib.parse, urllib.request
from datetime import date, datetime, timedelta

UA = {"User-Agent": "waddell-wind-tracker sounding history (github actions)"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export")
NET = "https://mesonet.agron.iastate.edu/api/1/network/RAOB.geojson"
RAOB = "https://mesonet.agron.iastate.edu/cgi-bin/request/raob.py"
ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
M_FT = 3.280839895


def get(url, timeout=120, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def oakland_id():
    """Resolve Oakland's RAOB id from IEM's own network list. Do not guess: `OAK` returned an
    empty profile and a header-only CSV, which looks identical to 'no data for that day'."""
    g = json.loads(get(NET))
    hits = [f["properties"] for f in g["features"]
            if "oakland" in (f["properties"].get("name") or "").lower()
            or (f["properties"].get("id") or "") in ("KOAK", "OAK", "72493")]
    for p in hits:
        print(f"  RAOB candidate: id={p.get('id')} name={p.get('name')} synop={p.get('synop')} online={p.get('online')}")
    if not hits:
        sys.exit("ABORT: no Oakland station in IEM's RAOB network list")
    return hits[0]["id"]


def profile_rows(sid, d0, d1):
    """All sounding levels in the window, keyed by (local date, valid time)."""
    q = urllib.parse.urlencode({"station[]": sid, "sts": f"{d0}T00:00:00Z",
                                "ets": f"{d1}T23:59:00Z", "format": "comma", "dl": "1"})
    txt = get(f"{RAOB}?{q}", timeout=300)
    rows = list(csv.DictReader(io.StringIO("\n".join(
        l for l in txt.splitlines() if l and not l.startswith("#")))))
    out = {}
    for r in rows:
        try:
            ts = datetime.strptime(r["validUTC"][:16], "%Y-%m-%d %H:%M")
            h, t = float(r["height_m"]), float(r["tmpc"])
        except (ValueError, KeyError, TypeError):
            continue
        out.setdefault(ts, []).append((h, t))
    for ts in out:
        out[ts].sort()
    return out


def inversion(levels, surface_m):
    """(status, main_base_ft, main_top_ft, strength_c, lowest_base_ft) by the Sheet's definitions."""
    if len(levels) < 4:
        return "missing", None, None, None, None
    agl = [(h - surface_m, t) for h, t in levels]
    # every contiguous run where temperature rises
    runs, i = [], 0
    while i < len(agl) - 1:
        if agl[i + 1][1] > agl[i][1]:
            j = i
            while j < len(agl) - 1 and agl[j + 1][1] > agl[j][1]:
                j += 1
            runs.append((agl[i][0], agl[j][0], agl[j][1] - agl[i][1]))
            i = j
        else:
            i += 1
    strong = [r for r in runs if r[2] >= 1.0 and r[0] * M_FT < 8200]
    if not strong:
        return "no inversion", None, None, None, None
    # warming from the ground: no clear marine-layer depth
    ground = [r for r in strong if r[0] * M_FT <= 100]
    above = [r for r in strong if r[0] * M_FT > 100]
    main = max(strong, key=lambda r: r[2])
    low = min(above, key=lambda r: r[0]) if above else None
    st = "surface inversion" if ground and (not above or main in ground) else "ok"
    return (st, round(main[0] * M_FT), round(main[1] * M_FT), round(main[2], 1),
            round(low[0] * M_FT) if low else None)


def slp(stations, y, m0, d0, m1, d1):
    """Hourly MSLP per station, keyed by (station, local datetime)."""
    q = [("station", s) for s in stations] + [
        ("data", "mslp"), ("year1", y), ("month1", m0), ("day1", d0),
        ("year2", y), ("month2", m1), ("day2", d1), ("tz", "America/Los_Angeles"),
        ("format", "comma"), ("latlon", "no"), ("direct", "no"), ("report_type", "3")]
    txt = get(f"{ASOS}?{urllib.parse.urlencode(q)}", timeout=300)
    out = {}
    for r in csv.DictReader(io.StringIO("\n".join(
            l for l in txt.splitlines() if l and not l.startswith("#")))):
        try:
            ts = datetime.strptime(r["valid"][:16], "%Y-%m-%d %H:%M")
            out[(r["station"], ts)] = float(r["mslp"])
        except (ValueError, KeyError, TypeError):
            continue
    return out


def at_hour(press, st, d, hour):
    """The reading a few minutes BEFORE the hour, as the user's own extraction took it."""
    best = None
    for h in (hour - 1, hour):
        for mi in range(59, -1, -1):
            v = press.get((st, datetime(d.year, d.month, d.day, h, mi)))
            if v is not None and (h, mi) <= (hour, 0):
                best = v if best is None or h == hour else best
                if h == hour:
                    return v
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--start", default="03-01")
    ap.add_argument("--end", default="09-30")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d0 = date(a.year, *map(int, a.start.split("-")))
    d1 = date(a.year, *map(int, a.end.split("-")))
    os.makedirs(OUT, exist_ok=True)

    sid = oakland_id()
    print(f"Oakland RAOB id: {sid}", flush=True)
    prof = profile_rows(sid, d0, d1)
    print(f"{len(prof)} soundings in {d0}..{d1}", flush=True)
    if not prof:
        sys.exit("ABORT: no soundings returned -- a header-only CSV is indistinguishable from a "
                 "wrong station id, so this fails loudly rather than exporting blanks")

    # ACV, SFO, WMC, and BOTH Sacramento airports: ours uses KSAC, the user's CSV may use SMF
    # BFL/SCK/MRY/SNS added 2026-12-26 for the SOUTHEAST PULLS (queue item 17): the WindWhys
    # research names SFO-Bakersfield, SFO-Stockton and coast-Salinas as an axis we hold nothing
    # on, with a specific mechanism (air drawn toward Pacheco Pass and the valley). Untested.
    sts = ["ACV", "SFO", "SAC", "SMF", "WMC", "BFL", "SCK", "MRY", "SNS"]
    press = slp(sts, a.year, d0.month, d0.day, d1.month, d1.day)
    print(f"{len(press)} pressure readings over {len(sts)} stations", flush=True)

    rows, d = [], d0
    while d <= d1:
        # 12Z sounding is 5am PDT (4am PST before the March change)
        got = [(ts, lv) for ts, lv in prof.items() if ts.date() == d and 10 <= ts.hour <= 14]
        if got:
            ts, levels = sorted(got)[0]
            surface = min(h for h, _ in levels)
            st, mb, mt, sc, lb = inversion(levels, surface)
        else:
            ts, st, mb, mt, sc, lb = None, "missing", None, None, None, None
        r = {"date": d.isoformat(), "sounding": st, "sounding_utc": ts.isoformat() if ts else "",
             "main_inversion_base_ft": mb, "main_inversion_top_ft": mt,
             "inversion_strength_c": sc, "lowest_inversion_base_ft": lb}
        # 8pm is for the EVENING-BEFORE call, added 2026-12-25. WWF-NDF-2 is issued about then and
        # takes every input from the day-before 00Z HRRR, so it has no pressure observation at all;
        # the 8pm gradients are on hand at issue time and are NOT same-day information for the day
        # being forecast. The row they land on is the day the readings were taken, so a consumer
        # predicting tomorrow must read them off YESTERDAY's row. 2pm is still deliberately absent.
        for hour, lab in ((5, "5am"), (8, "8am"), (20, "8pm")):
            p = {s: at_hour(press, s, d, hour) for s in sts}
            def diff(x, y):
                return None if p.get(x) is None or p.get(y) is None else round(p[x] - p[y], 2)
            r[f"acv_sfo_{lab}_mb"] = diff("ACV", "SFO")
            r[f"sfo_sac_{lab}_mb"] = diff("SFO", "SAC")
            r[f"sfo_smf_{lab}_mb"] = diff("SFO", "SMF")
            r[f"sfo_wmc_{lab}_mb"] = diff("SFO", "WMC")
            # The southeast axis. Kept as separate columns, never summed into one "pull" number:
            # a composite would hide which leg carries any gain, and the 12-15 rule wants the
            # smallest group that can win.
            r[f"sfo_bfl_{lab}_mb"] = diff("SFO", "BFL")
            r[f"sfo_sck_{lab}_mb"] = diff("SFO", "SCK")
            r[f"mry_sns_{lab}_mb"] = diff("MRY", "SNS")
        rows.append(r)
        d += timedelta(days=1)

    path = os.path.join(OUT, f"{a.year}{a.tag}_morning.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n = len(rows)
    from collections import Counter
    c = Counter(r["sounding"] for r in rows)
    print(f"\n{a.year}: {n} days -> {path}")
    print(f"  sounding status: {dict(c)}")
    print(f"  surface-inversion share {c['surface inversion'] / n:.3f} "
          f"(the user's 2026 extraction: 0.117; our broken column's <=50ft share: 0.23-0.44)")
    for k in ("lowest_inversion_base_ft", "inversion_strength_c", "sfo_wmc_5am_mb", "sfo_wmc_8am_mb",
              "sfo_sac_8am_mb", "sfo_smf_8am_mb", "acv_sfo_8am_mb", "acv_sfo_8pm_mb", "sfo_wmc_8pm_mb"):
        print(f"  {k:26s} present on {sum(1 for r in rows if r[k] is not None) / n:.3f}")


if __name__ == "__main__":
    main()
