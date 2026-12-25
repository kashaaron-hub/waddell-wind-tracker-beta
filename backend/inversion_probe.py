"""Can we get marine-layer DEPTH as numbers -- ridge sensor and wind profilers -- free and archived?

The 2026-12-19 miss anatomy concluded the information separating the model's misses from their
look-alikes is ABSENT from our inputs, and that the next gain has to be a new physical input.
Marine-layer and eddy depth is that quantity. Three candidate routes, all probed, none assumed:

  1. BEN LOMOND RAWS (BNDC1) -- a ridge sensor at ~800 m, the elevation band the inversion sits in.
     Our note says Synoptic-only, and Synoptic is no longer free. But api.weather.gov serves station
     observations with no token, and IEM lists BNDC1 under network CA_DCP. Either would make it free.
  2. FORT ORD 915 MHz PROFILER (NPS, site id `nps`) -- boundary-layer winds every 60-100 m.
  3. BODEGA BAY 449 MHz PROFILER (NOAA PSL, site id `bby`) -- the upstream jet, 100 mi north.

What decides each: NUMBERS, not plots -- this project forbids reading wind barbs by eye -- and an
ARCHIVE, because without one a source can never be scored against six seasons and so can never pass
the scoreboard. A live-only feed is a 2027 project, not a candidate.

Reports what each endpoint returns. Guesses nothing: candidate paths are tried and the outcome
printed, the way station_probe.py listed PILs instead of assuming the product was called CWF.
"""
import sys, urllib.request
from datetime import date, timedelta

UA = {"User-Agent": "waddell-wind-tracker inversion probe (github actions)"}


def probe(label, url, headers=None, show=260):
    try:
        req = urllib.request.Request(url, headers={**UA, **(headers or {})})
        with urllib.request.urlopen(req, timeout=45) as r:
            body = r.read(20000).decode("utf-8", "replace")
        head = " ".join(body[:show].split())
        print(f"  OK   {label}\n       {url}\n       {len(body)}+ bytes: {head}\n")
        return body
    except Exception as e:
        print(f"  FAIL {label}: {type(e).__name__} {str(e)[:80]}\n       {url}\n")
        return None


def main():
    d = date.today() - timedelta(days=2)
    yd = f"{d.year % 100:02d}{d.timetuple().tm_yday:03d}"
    past = date(2026, 7, 15)
    pyd = f"{past.year % 100:02d}{past.timetuple().tm_yday:03d}"

    print("=" * 78, "\n1. BEN LOMOND RAWS (BNDC1) -- is it free, and is there history?\n", "=" * 78)
    probe("api.weather.gov latest obs (no token)",
          "https://api.weather.gov/stations/BNDC1/observations/latest",
          {"Accept": "application/geo+json"})
    probe("api.weather.gov station metadata (elevation!)",
          "https://api.weather.gov/stations/BNDC1", {"Accept": "application/geo+json"})
    probe("api.weather.gov obs over a PAST week (is there an archive?)",
          "https://api.weather.gov/stations/BNDC1/observations"
          "?start=2026-07-14T00:00:00Z&end=2026-07-16T00:00:00Z", {"Accept": "application/geo+json"})
    probe("IEM current obs, network CA_DCP",
          "https://mesonet.agron.iastate.edu/api/1/currents.json?network=CA_DCP")
    probe("IEM obhistory for a PAST in-season day",
          f"https://mesonet.agron.iastate.edu/api/1/obhistory.json?network=CA_DCP&station=BNDC1&date={past}")
    probe("IEM daily summary service",
          f"https://mesonet.agron.iastate.edu/api/1/daily.json?network=CA_DCP&station=BNDC1"
          f"&date={past}")

    print("=" * 78, "\n2. FORT ORD 915 MHz PROFILER (NPS) -- numbers or only pictures?\n", "=" * 78)
    probe("NPS mixing-height text feed", "https://met.nps.edu/~lind/profiler/mixht_latest.txt")
    probe("NPS profiler directory index", "https://met.nps.edu/~lind/profiler/")
    probe(f"PSL 915 MHz consensus wind, recent ({yd})",
          f"https://psl.noaa.gov/data/obs/data/nps/915/wind/nps{yd}.w")
    probe(f"PSL 915 MHz consensus wind, past in-season ({pyd})",
          f"https://psl.noaa.gov/data/obs/data/nps/915/wind/nps{pyd}.w")
    probe("PSL site details, Fort Ord",
          "https://psl.noaa.gov/data/obs/sites/view_site_details.php?siteID=nps")

    print("=" * 78, "\n3. BODEGA BAY 449 MHz PROFILER (NOAA PSL) -- the upstream jet\n", "=" * 78)
    probe(f"PSL 449 MHz consensus wind, recent ({yd})",
          f"https://psl.noaa.gov/data/obs/data/bby/449/wind/bby{yd}.w")
    probe(f"PSL 449 MHz consensus wind, past in-season ({pyd})",
          f"https://psl.noaa.gov/data/obs/data/bby/449/wind/bby{pyd}.w")
    probe("PSL site details, Bodega Bay (does the log still say 'not transmitting'?)",
          "https://psl.noaa.gov/data/obs/sites/view_site_details.php?siteID=bby")

    print("\nRead the results on two tests only: are these NUMBERS, and is there an ARCHIVE "
          "covering 2021-2026? A live-only plot feed cannot be scored and is not a candidate.")


if __name__ == "__main__":
    main()
