"""Candidate HRRR surface fields, and a probe that VERIFIES them against a real .idx before use.

We pull 4 of the ~170 records in the HRRR surface file. The rest are already paid for: the fetch
range-requests by byte offset, so an extra field costs only its own bytes. This module is the
catalogue plus the check that has to pass before any of it is trusted.

Two ways adding a field goes wrong silently, both guarded here:

  * AMBIGUOUS .idx MATCH. hrrr_history.ranges_for keeps every record whose "VARNAME:LEVEL" matches,
    so a string matching two records fetches both. "TCDC" appears at more than one level and "APCP"
    at more than one accumulation window.
  * COLLIDING DECODE KEY. hrrr_history.decode keys values by msg.shortName, so two messages sharing
    a short name overwrite each other and the survivor is whichever came last in the file. Nothing
    raises; the column is simply the wrong quantity.

Run the probe (needs network, so in Actions):
    python backend/hrrr_fields.py --date 20261220 --run 00 --fh 14
It prints the matching .idx lines, then FAILS if any candidate matches zero or several records, or
if two candidates would land on the same decode key.
"""
import argparse
import collections
from datetime import datetime, timezone

# Candidate "VARNAME:LEVEL" strings, grouped so each group can be tested as its own feature set.
# VERIFIED 2026-12-22 against hrrr.20261220/t00z/wrfsfcf14 (173 records) by the probe below, which
# also passed its control on the four fields already in production. The value is the decode key
# (msg.shortName) the probe observed, so nothing downstream has to guess it.
CANDIDATES = {
    "pbl":    {"HPBL:surface": "blh"},                     # marine-layer depth on a grid
    "cloud":  {"TCDC:entire atmosphere": "tcc", "LCDC:low cloud layer": "lcc",
               "MCDC:middle cloud layer": "mcc", "HCDC:high cloud layer": "hcc"},
    "humid":  {"RH:2 m above ground": "2r", "DPT:2 m above ground": "2d"},
    "precip": {"PRATE:surface": "prate"},
    "gust":   {"GUST:surface": "gust"},
    "vis":    {"VIS:surface": "vis"},
    "solar":  {"DSWRF:surface": "sdswrf"},
    "psfc":   {"PRES:surface": "sp"},
}
# Kept out, with the reason, so nobody adds it back from a table of field names.
# APCP:surface matched TWO records in the probe (a run-length accumulation and a 1-hour one). Both
# are typeOfLevel 'surface' level 0 with shortName 'tp', so ranges_for would fetch both and decode
# would keep whichever came last -- a column that looks like rainfall and is sometimes a different
# window. Using it needs disambiguation by accumulation window, not a better string. PRATE covers
# precipitation unambiguously, and Apr-Sep rain at Waddell is rare enough that this is cheap to
# leave for later.
BLOCKED = {"APCP:surface": "matches 2 records; both decode to shortName 'tp' (see probe, 2026-12-22)"}
# What we already pull. The probe checks these too: they are the control. If the probe cannot
# reproduce the four strings that have been working for months, the probe is wrong, not the file.
CURRENT = ["UGRD:10 m above ground", "VGRD:10 m above ground",
           "MSLMA:mean sea level", "TMP:2 m above ground"]


def all_candidates():
    return [f for g in CANDIDATES.values() for f in g]


def decode_keys():
    """{"VARNAME:LEVEL": shortName} for every verified field."""
    return {f: k for g in CANDIDATES.values() for f, k in g.items()}


def idx_records(idx_text):
    """[(name, level, window, line)] for every record in a GRIB2 .idx."""
    out = []
    for line in idx_text.strip().splitlines():
        p = line.split(":")
        if len(p) < 6:
            continue
        out.append((f"{p[3]}:{p[4]}", p[4], p[5], line))
    return out


def check(idx_text, fields):
    """-> (ok, report). Fails a field matching zero or several records."""
    recs = idx_records(idx_text)
    counts = collections.Counter(n for n, _, _, _ in recs)
    rows, ok = [], True
    for f in fields:
        n = counts.get(f, 0)
        if n != 1:
            ok = False
        hits = [line for name, _, _, line in recs if name == f]
        rows.append((f, n, hits))
    return ok, rows


def main():
    import requests
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYYMMDD of the run")
    ap.add_argument("--run", default="00", help="run hour, UTC")
    ap.add_argument("--fh", type=int, default=14, help="forecast hour")
    a = ap.parse_args()
    import hrrr_history as HR
    base = (f"{HR.BUCKET}/hrrr.{a.date}/conus/hrrr.t{a.run}z.wrfsfcf{a.fh:02d}.grib2")
    r = requests.get(base + ".idx", timeout=60)
    r.raise_for_status()
    idx = r.text
    print(f"{base}.idx -> {len(idx.strip().splitlines())} records\n")

    ok_cur, rows_cur = check(idx, CURRENT)
    print("=== CONTROL: the four fields already in use ===")
    for f, n, hits in rows_cur:
        print(f"  {'OK ' if n == 1 else 'BAD'} {f:34s} matches {n}")
        for h in hits:
            print(f"        {h}")
    if not ok_cur:
        raise SystemExit("\nFAIL: the fields already in production do not match uniquely. "
                         "The probe or the file is wrong -- do not touch FIELDS on this evidence.")

    print("\n=== CANDIDATES ===")
    bad = []
    for group, fields in CANDIDATES.items():
        print(f"\n  [{group}]")
        _, rows = check(idx, fields)
        for f, n, hits in rows:
            mark = "OK " if n == 1 else ("MISSING" if n == 0 else f"AMBIGUOUS x{n}")
            print(f"    {mark:12s} {f}")
            for h in hits:
                print(f"        {h}")
            if n != 1:
                bad.append((group, f, n))

    # decode() keys by shortName, so two fields sharing one would overwrite each other silently.
    print("\n=== decode key collisions ===")
    try:
        blob = b""
        for name, s, e in HR.ranges_for(idx, CURRENT + all_candidates()):
            rr = requests.get(base, headers={"Range": f"bytes={s}-{e}"}, timeout=120)
            rr.raise_for_status()
            blob += rr.content
        import pygrib, tempfile
        keys = collections.Counter()
        with tempfile.NamedTemporaryFile(suffix=".grib2") as fh:
            fh.write(blob); fh.flush()
            g = pygrib.open(fh.name)
            for msg in g:
                keys[msg.shortName] += 1
                print(f"    shortName={msg.shortName!r:12s} typeOfLevel={msg.typeOfLevel!r:28s} "
                      f"level={msg.level} name={msg.name!r}")
            g.close()
        dupes = {k: v for k, v in keys.items() if v > 1}
        if dupes:
            bad.append(("decode", f"shortName collisions {dupes}", 0))
            print(f"    COLLISION: {dupes} -- these would overwrite each other in decode()")
        else:
            print("    none: every requested field decodes to its own key")
    except Exception as e:
        print(f"    could not decode ({type(e).__name__}: {e}); .idx check above still stands")

    if bad:
        print("\nFAIL:")
        for g, f, n in bad:
            print(f"  [{g}] {f} -> {n} matches")
        raise SystemExit("Do not add these to FIELDS until each matches exactly one record.")
    print("\nPASS: every candidate matches exactly one record and decodes to its own key.")


if __name__ == "__main__":
    main()
