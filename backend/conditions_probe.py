"""What do the live feeds say right now about wind at Half Moon Bay, the sky, and water temperature? Read-only.

Written 2026-12-29: the live wind estimate dropped out because Half Moon Bay's newest reports carried no usable wind.
Prints the parsed fields beside the raw report, so a blank made by the feed can be told from a blank at the station.
"""
import json
from datetime import datetime, timezone

import requests

UA = {"User-Agent": "waddell-wind-tracker conditions probe (github actions)"}


def get(url, **kw):
    try:
        r = requests.get(url, headers=UA, timeout=30, **kw)
        return r.status_code, r.text
    except Exception as e:
        return None, f"{type(e).__name__} {str(e)[:120]}"


def main():
    print("now", datetime.now(timezone.utc).isoformat())
    for s, n in (("KHAF", 40), ("KSFO", 14), ("KWVI", 10), ("KMRY", 6), ("069PG", 6)):
        st, body = get(f"https://api.weather.gov/stations/{s}/observations", params={"limit": n})
        print("=" * 30, s, st)
        if st != 200:
            print(body[:200]); continue
        for f in json.loads(body)["features"]:
            p = f["properties"]
            v = lambda k: (p.get(k) or {}).get("value")
            print(p["timestamp"], "spd", v("windSpeed"), "dir", v("windDirection"), "gust", v("windGust"), "T", v("temperature"), "Td", v("dewpoint"), "vis", v("visibility"),
                  "|", p.get("textDescription"), "|", [(c.get("amount"), (c.get("base") or {}).get("value")) for c in p.get("cloudLayers") or []], "| wx", p.get("presentWeather"), "|", p.get("rawMessage"))
    st, body = get("https://aviationweather.gov/api/data/metar", params={"ids": "KHAF,KSFO,KWVI,KMRY,KSQL,KPAO,KOAK", "format": "json", "hours": 3})
    print("=" * 30, "aviationweather", st); print(body[:6000])
    for b in ("46012", "46026", "46042", "46092", "46214", "46269", "46284", "46240", "46236", "PXOC1", "MTYC1", "FTPC1"):
        st, body = get(f"https://www.ndbc.noaa.gov/data/realtime2/{b}.txt")
        rows = [x.split() for x in body.splitlines() if x and not x.startswith("#")] if st == 200 else []
        wt = [r for r in rows if len(r) > 14 and r[14] != "MM"]
        print("NDBC", b, st, "newest", rows[0][:5] if rows else None, "| water", [(" ".join(r[:5]), r[14]) for r in wt[:3]], "count", len(wt))
    for c in ("9413745", "9413450", "9414290"):
        st, body = get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", params={"product": "water_temperature", "station": c, "date": "latest", "units": "english", "time_zone": "gmt", "format": "json", "application": "WaddellWind"})
        print("CO-OPS", c, st, body[:250])


if __name__ == "__main__":
    main()
