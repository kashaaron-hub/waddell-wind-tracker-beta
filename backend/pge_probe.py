"""Is the PG&E Ano Nuevo wind station (069PG) readable live, free, with no token?

Read-only. The user's 12-24 report found 069PG on weather.gov's timeseries page and could not
confirm that api.weather.gov carries it. The backtest (claude/forecasting-guide-check-2026-12-25.md)
used a four-season CSV he downloaded; nothing can go near the live model without a feed that the
tracker can read every 15 minutes at no cost. Also checks the two neighbours he named.

Never Synoptic with a token, never iKitesurf.
"""
import json
import urllib.request

UA = {"User-Agent": "waddell-wind-tracker pge probe (github actions)", "Accept": "application/geo+json"}
STATIONS = ["069PG", "229PG", "330PG"]


def get(url, n=30000):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
            return r.status, r.read(n).decode("utf-8", "replace")
    except Exception as e:
        return None, f"{type(e).__name__} {str(e)[:100]}"


def main():
    for s in STATIONS:
        print("=" * 78, f"\n{s}\n", "=" * 78, sep="")
        st, body = get(f"https://api.weather.gov/stations/{s}")
        print(f"  metadata: {st}  {' '.join(body[:300].split())}")
        st, body = get(f"https://api.weather.gov/stations/{s}/observations/latest")
        print(f"  latest:   {st}")
        if st == 200:
            try:
                p = json.loads(body)["properties"]
                print("   ", {k: (p.get(k) or {}).get("value") if isinstance(p.get(k), dict) else p.get(k)
                              for k in ("timestamp", "windDirection", "windSpeed", "windGust", "temperature")})
            except Exception as e:
                print("    unparsed:", type(e).__name__, " ".join(body[:300].split()))
        else:
            print("   ", body[:200])
        st, body = get(f"https://api.weather.gov/stations/{s}/observations?limit=12", 200000)
        if st == 200:
            try:
                f = json.loads(body)["features"]
                ts = [x["properties"]["timestamp"] for x in f]
                print(f"  last 12:  {len(f)} records, {ts[-1] if ts else None} .. {ts[0] if ts else None}")
            except Exception as e:
                print("  last 12:  unparsed", type(e).__name__)
        else:
            print(f"  last 12:  {st} {body[:120]}")
        st, body = get(f"https://api.weather.gov/stations/{s}/observations"
                       "?start=2026-07-14T00:00:00Z&end=2026-07-16T00:00:00Z", 200000)
        if st == 200:
            try:
                print(f"  July 2026 window (is there an archive?): {len(json.loads(body)['features'])} records")
            except Exception as e:
                print("  July 2026 window: unparsed", type(e).__name__)
        else:
            print(f"  July 2026 window: {st} {body[:120]}")

    # the page's Ano Nuevo line, through the live code, for today and the last few mornings
    import os, sys
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from waddell import sources as S
    today = datetime.now(ZoneInfo("America/Los_Angeles")).date()
    for k in range(5):
        d = today - timedelta(days=k)
        print(f"  069PG held NW for a full hour by 9am on {d}: {S.nw_by_nine('069PG', d)}")


if __name__ == "__main__":
    main()
