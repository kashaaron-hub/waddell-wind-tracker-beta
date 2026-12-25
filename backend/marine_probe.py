"""Is the NWS human-written marine forecast usable, and can it be BACKTESTED or only logged?

Queue item 16, raised again by the user 2026-12-24: the Coastal Waters Forecast for
"Pigeon Point to Point Pinos out to 10 nm" is written by Monterey forecasters who account for
coastal eddies by hand, so it may carry judgement no automated model has. It has never been
benchmarked here.

Two separate questions, and only the second decides the timeline:
  LIVE    -- does api.weather.gov serve the zone forecast now, free and without a key?
  ARCHIVE -- does anyone keep PAST issuances? The 12-22 source scan found api.weather.gov keeps
             none, which would mean waiting a season. Iowa State's IEM archives NWS text products,
             so this checks whether the Monterey coastal waters product is in it. If it is, the
             forecast can be scored against six seasons of Bluff truth NOW instead of in 2027.

Runs in Actions: the workspace is blocked from both hosts.

    python backend/marine_probe.py --dates 2026-07-15,2025-08-08,2021-06-10
"""
import argparse, json, sys, urllib.parse, urllib.request

UA = {"User-Agent": "waddell-wind-tracker marine probe (github actions)", "Accept": "application/json"}
IEM_LIST = "https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json?cccc={cccc}&date={date}"
IEM_TEXT = "https://mesonet.agron.iastate.edu/api/1/nwstext/{pid}"


def get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers=headers or UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def try_get(label, url, headers=None):
    try:
        body = get(url, headers)
        print(f"  OK   {label}  ({len(body)} bytes)  {url}")
        return body
    except Exception as e:
        print(f"  FAIL {label}  {type(e).__name__}: {str(e)[:90]}  {url}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="2026-07-15,2025-08-08,2021-06-10")
    ap.add_argument("--cccc", default="KMTR", help="issuing office (Monterey)")
    a = ap.parse_args()

    print("=" * 78)
    print("1. LIVE -- api.weather.gov marine zones")
    print("=" * 78)
    zid = None
    body = try_get("marine zone list (CA)",
                   "https://api.weather.gov/zones?type=coastal&area=CA")
    if body:
        try:
            feats = json.loads(body).get("features", [])
            print(f"  {len(feats)} coastal zones in CA. Matching on 'Pigeon Point':")
            for f in feats:
                nm = (f.get("properties") or {}).get("name") or ""
                if "pigeon" in nm.lower() or "pinos" in nm.lower():
                    zid = (f.get("properties") or {}).get("id")
                    print(f"    -> {zid}  {nm}")
            if not zid:
                print("    none matched; first five names, for orientation:")
                for f in feats[:5]:
                    print("      ", (f.get("properties") or {}).get("id"),
                          (f.get("properties") or {}).get("name"))
        except Exception as e:
            print("  could not parse zone list:", e)

    for z in [zid] if zid else ["PZZ535", "PZZ530"]:
        txt = try_get(f"forecast for {z}", f"https://api.weather.gov/zones/forecast/{z}/forecast")
        if txt:
            try:
                periods = json.loads(txt)["properties"]["periods"]
                print(f"       {len(periods)} periods; first two:")
                for p in periods[:2]:
                    print(f"        [{p.get('name')}] {(p.get('detailedForecast') or '')[:220]}")
            except Exception as e:
                print("       could not parse:", e)

    print()
    print("=" * 78)
    print(f"2. ARCHIVE -- does IEM hold past {a.cccc} text products? (decides backtest vs wait)")
    print("=" * 78)
    for d in a.dates.split(","):
        print(f"\n-- {d}")
        body = try_get("AFOS product list", IEM_LIST.format(cccc=a.cccc, date=d))
        if not body:
            continue
        try:
            items = json.loads(body).get("data", json.loads(body)) or []
        except Exception as e:
            print("   could not parse:", e)
            continue
        pils = {}
        for it in items:
            p = (it.get("pil") or "").strip()
            pils.setdefault(p, []).append(it.get("product_id") or it.get("entered"))
        print(f"   {len(items)} products, {len(pils)} distinct PILs: {', '.join(sorted(pils))}")
        # CWF = Coastal Waters Forecast. Report whatever marine-looking PILs exist rather than
        # assuming the name: being wrong about the PIL is the easiest way to call this unavailable.
        marine = [p for p in pils if p.startswith(("CWF", "NSH", "MWW", "OFF", "SMW"))]
        print(f"   marine-looking PILs: {marine or 'NONE'}")
        for p in marine[:2]:
            pid = pils[p][0]
            t = try_get(f"text of {p} ({pid})", IEM_TEXT.format(pid=pid), {"User-Agent": UA["User-Agent"]})
            if t:
                keep = [l for l in t.splitlines() if l.strip()][:28]
                print("      --- first lines ---")
                for l in keep:
                    print("      " + l[:110])


if __name__ == "__main__":
    main()
