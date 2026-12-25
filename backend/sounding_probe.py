"""Where can we get Oakland soundings and hourly SLP, free and for six seasons?

Two jobs, both needed by queue 16b:
  1. REPAIR. `marine_layer_ft` is a live input and a third of its values across six seasons are
     <=50 ft -- not surface inversions (the user's own extraction puts those at 12% of days) but
     the floor value standing in for "no base found". It is built from scratch CSVs that have no
     export workflow, so it cannot be rebuilt or checked. Re-deriving it from the soundings fixes
     a live input and makes the tables rebuildable.
  2. TEST. SFO-WMC and inversion strength are the two genuinely new candidates in the user's
     morning-inputs CSV, and they need all six seasons to be scored at all: a column present only
     in 2026 has missingness perfectly determined by year, which is the buoy-46012 confound.

The user's Sheet names the source as the IEM archive -- Oakland 12Z soundings and hourly SLP at
ACV, SFO, SAC and WMC. IEM is already proved reachable from Actions. Endpoints are PROBED, not
assumed, the same way the marine PILs were.
"""
import json, sys, urllib.request

UA = {"User-Agent": "waddell-wind-tracker sounding probe (github actions)"}
D = "2026-07-15"


def probe(label, url, show=300):
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read(30000).decode("utf-8", "replace")
        print(f"  OK   {label}\n       {url}\n       {len(body)}+ bytes: {' '.join(body[:show].split())}\n")
        return body
    except Exception as e:
        print(f"  FAIL {label}: {type(e).__name__} {str(e)[:80]}\n       {url}\n")
        return None


print("=" * 78, "\n1. OAKLAND SOUNDINGS (OAK / KOAK / 72493) -- profile with heights and temps\n", "=" * 78)
probe("IEM raob.json, OAK",
      f"https://mesonet.agron.iastate.edu/api/1/raob.json?station=OAK&date={D}")
probe("IEM raob.json, KOAK",
      f"https://mesonet.agron.iastate.edu/api/1/raob.json?station=KOAK&date={D}")
probe("IEM soundings json service",
      f"https://mesonet.agron.iastate.edu/json/raob.py?station=OAK&ts={D}T12:00:00Z")
probe("IEM RAOB download (CSV)",
      f"https://mesonet.agron.iastate.edu/cgi-bin/request/raob.py?"
      f"station%5B%5D=OAK&sts={D}T00:00:00Z&ets={D}T23:59:00Z&format=comma&dl=1")
probe("IEM network table for RAOB stations",
      "https://mesonet.agron.iastate.edu/api/1/network/RAOB.geojson")

print("=" * 78, "\n2. HOURLY SEA-LEVEL PRESSURE at ACV / SFO / SAC / WMC (ASOS)\n", "=" * 78)
probe("IEM ASOS 1-minute/hourly CSV, four stations, one day",
      "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
      "station=ACV&station=SFO&station=SMF&station=WMC&data=mslp&data=alti"
      f"&year1=2026&month1=7&day1=15&year2=2026&month2=7&day2=16"
      "&tz=America%2FLos_Angeles&format=comma&latlon=no&direct=no&report_type=3")
probe("IEM obhistory for SFO (ASOS network)",
      f"https://mesonet.agron.iastate.edu/api/1/obhistory.json?network=CA_ASOS&station=SFO&date={D}")
print("\nNote: SAC is the airport code for Sacramento Executive; SMF is Sacramento International.")
print("Our existing `grad` uses KSAC. Match whichever the user's CSV used before scoring against it.")
