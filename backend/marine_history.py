"""Export the NWS human-written Coastal Waters Forecast for the Waddell zone, from the IEM archive.

Queue item 16a. The forecast is written by Monterey forecasters who account for coastal eddies and
thermal gradients by hand. api.weather.gov keeps no archive, but Iowa State keeps the raw NWS text,
so six seasons can be scored now instead of from April (probe: nws-marine-probe-2026-12-24.md).

Two things this does carefully, because both are ways to be silently wrong:

  * IT CONFIRMS THE ZONE BY NAME, it does not trust the ID. The probe reached PZZ535 by ID and the
    zone-list endpoint returned nothing, so the name was unverified. Here the zone header is read
    out of the product text and recorded in every row; --require-zone fails the export if the text
    does not say what we think PZZ535 is. Benchmarking the wrong stretch of coast would be
    invisible in the scores.
  * IT RECORDS WHAT IT COULD NOT PARSE. The text format drifts across six seasons (the 2021 header
    and wave fields differ from 2026). A parser that quietly fails on older years would hand the
    model a column whose missingness is year-determined -- the buoy-46012 confound of 2026-12-19.
    So every product is counted, parse failures are counted per year, and the raw period line is
    kept beside the parsed numbers.

Output: one row per (issue, zone, period) with wind direction, the speed range in knots, gusts and
seas, plus the verbatim line. Parsing is deliberately left for the scorer; nothing here is a model
feature yet.

    python backend/marine_history.py --year 2026 --start 04-01 --end 09-30
"""
import argparse, csv, json, os, re, sys, time, urllib.request
from datetime import date, timedelta

UA = {"User-Agent": "waddell-wind-tracker marine history (github actions)"}
LIST = "https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json?cccc={cccc}&date={d}"
TEXT = "https://mesonet.agron.iastate.edu/api/1/nwstext/{pid}"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export")

# Waddell Creek sits between Pigeon Point and Point Pinos. Accept either wording the product has
# used; anything else is reported rather than assumed away.
ZONE_WORDS = ("pigeon point to point pinos", "pigeon point to pt pinos")

DIRS = r"(?:N|NNE|NE|ENE|E|ESE|SE|SSE|S|SSW|SW|WSW|W|WNW|NW|NNW)"
# ".TONIGHT...NW wind 15 to 20 kt. Seas 6 to 7 ft." -- also "NW winds 5 to 15 kt" (2021 wording)
RE_PERIOD = re.compile(r"^\.([A-Z][A-Z \.]*?)\.\.\.(.*)$")
# "knots" was the wording from late 2022 to early 2024 and "around 5 kt" has come and gone: until 2027-01-01 neither was read, so
# the speed columns were blank on all of 2023 and a third of 2024. The verbatim text was kept, so old files are re-read, not re-pulled.
RE_WIND = re.compile(rf"\b({DIRS})\s+winds?\s+(?:around\s+|up\s+to\s+)?(\d+)(?:\s+to\s+(\d+))?\s*(?:kt|knots?)", re.I)
RE_GUST = re.compile(r"gusts?\s+(?:up\s+)?(?:to|around)\s+(\d+)\s*(?:kt|knots?)", re.I)
RE_SEAS = re.compile(r"\bSeas\s+(\d+)(?:\s+to\s+(\d+))?\s*ft", re.I)


def get(url, timeout=45, tries=2):   # a bad day must not be able to eat minutes in retries
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def zone_blocks(text):
    """Split a CWF product into (zone_ids, header_name, body_lines) per $$-terminated block."""
    out, cur, ids, name = [], [], None, None
    for line in text.splitlines():
        s = line.strip()
        if re.fullmatch(r"(PZZ[\d>\-]+)-\d{6}-", s):
            if ids:
                out.append((ids, name, cur))
            ids, name, cur = s.split("-")[0], None, []
            continue
        if s == "$$":
            if ids:
                out.append((ids, name, cur))
            ids, name, cur = None, None, []
            continue
        if ids is not None:
            # the zone's plain-language name is the first non-time line of the block
            if name is None and s and not re.match(r"^\d{3,4} (AM|PM)", s) and not s.startswith("."):
                name = s.rstrip("-")
            elif name is not None and s and not re.match(r"^\d{3,4} (AM|PM)", s):
                cur.append(s)
    if ids:
        out.append((ids, name, cur))
    return out


def periods(lines):
    """Join wrapped period paragraphs, then yield (period_name, full_text)."""
    joined, cur = [], None
    for s in lines:
        m = RE_PERIOD.match(s)
        if m:
            if cur:
                joined.append(cur)
            cur = [m.group(1).strip(". "), m.group(2).strip()]
        elif cur and not s.startswith("..."):
            cur[1] += " " + s
    if cur:
        joined.append(cur)
    return [(a, " ".join(b.split())) for a, b in joined]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--start", default="04-01")
    ap.add_argument("--end", default="09-30")
    ap.add_argument("--cccc", default="KMTR")
    ap.add_argument("--pil", default="CWFMTR")
    # PZZ535 (Monterey Bay) is captured too, and NOT as a second guess at Waddell's zone -- it is
    # the other half of a source-versus-sink pair. PZZ560 says whether clean NW is arriving on the
    # outer coast; PZZ535 says whether a cyclonic eddy is spinning up inside the bay and pushing a
    # southerly reversal north past Santa Cruz and Davenport. A NW/southerly SPLIT between them is
    # the eddy signature, and it is the one thing WWF-NDF-2 is documented as unable to do: "no eddy
    # red line, deliberately -- the evening before cannot observe tomorrow's eddy". A human
    # forecaster writing both zones the night before can.
    # PZZ560 is the zone the user's notes describe and the one Waddell (37.096 N) sits in:
    # Pigeon Point is 37.18 N, so the beach is just inside its southern side. PZZ545 is the zone
    # immediately north and PZZ575 the same stretch 10-60 NM out; both are captured in the same
    # pass because fetching the products is the expensive part, not matching the blocks.
    ap.add_argument("--zone", default="PZZ560,PZZ545,PZZ575,PZZ535",
                    help="comma-separated NWS marine zones; the FIRST is the one confirmed by name")
    ap.add_argument("--tag", default="")
    # The Area Forecast Discussion is the forecasters' own reasoning, and the user's notes point at
    # exactly the part that matters here: the Monterey AFD says when a marine-layer eddy is expected
    # and whether a shallow NW jet will stay offshore or mix down to the beaches. That is the
    # mechanism the 12-19 miss anatomy concluded is ABSENT from our inputs, stated in words by
    # someone who looked at it. Captured raw now and parsed later: free text to features is a much
    # harder job than reading "NW wind 15 to 20 kt", and re-fetching six seasons later would cost
    # another three hours. Stored in its own file, never mixed into the zone rows.
    ap.add_argument("--afd", action="store_true", help="also save the Area Forecast Discussion text")
    ap.add_argument("--afd-pil", default="AFDMTR")
    ap.add_argument("--list-zones", action="store_true",
                    help="print every zone id and name in one product and stop. Run this FIRST: "
                         "PZZ535 was assumed to be Pigeon Point-Point Pinos and is Monterey Bay.")
    ap.add_argument("--require-zone", action="store_true",
                    help="fail if the product text never confirms --zone by name")
    a = ap.parse_args()

    zones = [z.strip() for z in a.zone.split(",") if z.strip()]
    primary = zones[0]
    d0 = date(a.year, *map(int, a.start.split("-")))
    d1 = date(a.year, *map(int, a.end.split("-")))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.year}_marine{a.tag}.csv")

    rows, afd, stats = [], [], {"afd": 0, "days": 0, "days_with_product": 0, "products": 0, "zone_found": 0,
                       "periods": 0, "wind_parsed": 0, "zone_names": {}}
    if a.list_zones:
        items = json.loads(get(LIST.format(cccc=a.cccc, d=d0.isoformat())))
        items = items.get("data", items) or []
        pid = next(it["product_id"] for it in items if (it.get("pil") or "").strip() == a.pil)
        txt = get(TEXT.format(pid=pid))
        print(f"zones in {pid}:")
        for ids, name, lines in zone_blocks(txt):
            print(f"  {ids:10s} {name!r:60s} {len(lines)} lines")
        return

    d, t0 = d0, time.time()
    while d <= d1:
        stats["days"] += 1
        # Heartbeat. The first run of this had none and was unobservable for 35 minutes: the only
        # output was on failure, so "still going" and "stuck" looked identical from outside.
        if stats["days"] % 10 == 1:
            el = time.time() - t0
            done = stats["days"] - 1
            rate = el / done if done else 0
            left = (d1 - d).days
            print(f"  [{d}] day {stats['days']}, {stats['products']} products, "
                  f"{stats['zone_found']} zone blocks, {el / 60:.1f} min elapsed"
                  + (f", ~{rate * left / 60:.0f} min left" if done else ""), flush=True)
        try:
            items = json.loads(get(LIST.format(cccc=a.cccc, d=d.isoformat())))
        except Exception as e:
            print(f"  {d} list FAILED: {type(e).__name__} {str(e)[:70]}", flush=True)
            d += timedelta(days=1)
            continue
        items = items.get("data", items) or []
        if a.afd:
            for it in items:
                if (it.get("pil") or "").strip() == a.afd_pil:
                    try:
                        afd.append({"date": d.isoformat(), "product_id": it["product_id"],
                                    "text": get(TEXT.format(pid=it["product_id"]))})
                        stats["afd"] += 1
                    except Exception as e:
                        print(f"  {d} AFD {it['product_id']} FAILED: {type(e).__name__}", flush=True)
        pids = [it.get("product_id") for it in items if (it.get("pil") or "").strip() == a.pil]
        if pids:
            stats["days_with_product"] += 1
        for pid in pids:
            stats["products"] += 1
            try:
                txt = get(TEXT.format(pid=pid))
            except Exception as e:
                print(f"  {d} {pid} text FAILED: {type(e).__name__}", flush=True)
                continue
            for ids, name, lines in zone_blocks(txt):
                if not any(z in ids for z in zones):
                    continue
                stats["zone_found"] += 1
                if name:
                    k = f"{ids} {name}"
                    stats["zone_names"][k] = stats["zone_names"].get(k, 0) + 1
                for pname, body in periods(lines):
                    stats["periods"] += 1
                    w, g, s = RE_WIND.search(body), RE_GUST.search(body), RE_SEAS.search(body)
                    if w:
                        stats["wind_parsed"] += 1
                    rows.append({
                        "date": d.isoformat(), "product_id": pid, "zone": ids, "zone_name": name or "",
                        "period": pname,
                        "dir": w.group(1).upper() if w else "",
                        "kt_lo": w.group(2) if w else "", "kt_hi": (w.group(3) or w.group(2)) if w else "",
                        "gust_kt": g.group(1) if g else "",
                        "seas_lo": s.group(1) if s else "", "seas_hi": (s.group(2) or s.group(1)) if s else "",
                        "text": body})
        d += timedelta(days=1)

    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                            ["date", "product_id", "zone", "zone_name", "period", "dir", "kt_lo",
                             "kt_hi", "gust_kt", "seas_lo", "seas_hi", "text"])
        wr.writeheader()
        wr.writerows(rows)

    if a.afd:
        apath = os.path.join(OUT, f"{a.year}_afd{a.tag}.csv")
        with open(apath, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["date", "product_id", "text"])
            wr.writeheader()
            wr.writerows(afd)
        ndays = len({r["date"] for r in afd})
        print(f"  AFD: {stats['afd']} products on {ndays} days -> {apath}")

    print(f"\n{a.year}: {stats['days']} days, {stats['days_with_product']} with a {a.pil}, "
          f"{stats['products']} products, {zones} found in {stats['zone_found']} blocks")
    print(f"  {stats['periods']} period lines, wind parsed on {stats['wind_parsed']} "
          f"({stats['wind_parsed'] / stats['periods'] * 100:.1f}%)" if stats["periods"] else "  no periods")
    print(f"  zone names seen: {stats['zone_names'] or 'NONE'}")
    print(f"  -> {path} ({len(rows)} rows)")

    named = " ".join(k for k in stats["zone_names"] if k.startswith(primary)).lower()
    ok = any(w in named for w in ZONE_WORDS)
    print(f"  {primary} name {'CONFIRMS' if ok else 'DOES NOT CONFIRM'} it covers Waddell: {named!r}")
    if a.require_zone and not ok:
        sys.exit(f"ABORT: {primary} never identified itself as a Pigeon Point-Point Pinos zone")


if __name__ == "__main__":
    main()
