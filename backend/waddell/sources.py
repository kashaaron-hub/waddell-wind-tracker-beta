import csv
import io
import json
import os
import re
"""Raw data fetchers. Each returns plain dicts, or None/[] on failure (never raises)."""
import socket
from datetime import datetime, timedelta, timezone

import requests
import urllib3.util.connection as _conn

from . import config as C

# GitHub runners often hang on IPv6 (the original script forced IPv4 for the same reason).
_conn.allowed_gai_family = lambda: socket.AF_INET


def http_error(e):
    """Describe a failure without ever printing the Synoptic token."""
    r = getattr(e, "response", None)
    msg = f"{type(e).__name__}"
    if r is not None:
        msg += f" {r.status_code}: {r.text[:300]}"
    return msg.replace(C.SYNOPTIC_TOKEN, "***") if C.SYNOPTIC_TOKEN else msg


def iso(dt):
    """Normalize to 'YYYY-MM-DDTHH:MM:SSZ' so Swift's .iso8601 decoder always parses it."""
    if dt is None:
        return None
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- NWS
def c_to_f(c):
    return None if c is None else round(c * 9 / 5 + 32, 1)


_WIND = re.compile(r"\b(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT\b")


def raw_wind(text):
    """(speed_kt, direction, gust_kt) from a raw airport report, or None. Remarks are ignored.

    api.weather.gov often blanks windSpeed while the raw report it sends beside it still has the wind. On 2026-12-29
    every Half Moon Bay report after 16:55Z came that way, so the live estimate went dark in a 19 kt southerly.
    """
    m = _WIND.search((text or "").split(" RMK")[0])
    if not m:
        return None
    return float(m[2]), None if m[1] == "VRB" else int(m[1]), float(m[3]) if m[3] else None


def parse_nws_obs(payload):
    """Newest non-null pressure (sea-level preferred), temp and dewpoint from recent observations."""
    out = {"pressure_mb": None, "temp_f": None, "dewpoint_f": None,
           "speed_kt": None, "direction_deg": None, "observed_at": None, "pressure_change_3h": None}
    series = []
    for feat in payload.get("features", []):
        p = feat.get("properties", {})
        if out["observed_at"] is None:
            out["observed_at"] = iso(p.get("timestamp"))
        pa = (p.get("seaLevelPressure") or {}).get("value") or (p.get("barometricPressure") or {}).get("value")
        if out["pressure_mb"] is None and pa:
            out["pressure_mb"] = round(pa / 100, 2)
        if pa and p.get("timestamp"):
            series.append((datetime.fromisoformat(p["timestamp"].replace("Z", "+00:00")), pa / 100))
        if out["temp_f"] is None:
            out["temp_f"] = c_to_f((p.get("temperature") or {}).get("value"))
        if out["dewpoint_f"] is None:
            out["dewpoint_f"] = c_to_f((p.get("dewpoint") or {}).get("value"))
        ws, wd = p.get("windSpeed") or {}, p.get("windDirection") or {}
        if out["speed_kt"] is None and ws.get("value") is not None:
            div = 1.852 if "km_h" in (ws.get("unitCode") or "km_h") else 0.514444   # km/h or m/s → kt
            out["speed_kt"] = round(ws["value"] / div, 1)
            out["direction_deg"] = None if wd.get("value") is None else round(wd["value"])
        elif out["speed_kt"] is None and (rw := raw_wind(p.get("rawMessage"))):
            out["speed_kt"], out["direction_deg"] = rw[0], rw[1]
    if len(series) >= 2:
        t0, p0 = series[0]
        old = [(abs((t0 - t).total_seconds() - 3 * 3600), pv) for t, pv in series[1:] if 2 * 3600 <= (t0 - t).total_seconds() <= 4 * 3600]
        if old:
            out["pressure_change_3h"] = round(p0 - min(old)[1], 1)
    return out if any(v is not None for k, v in out.items() if k not in ("observed_at", "pressure_change_3h")) else None


def parse_nws_series(payload):
    """All recent observations, newest first: observed_at, speed_kt, direction_deg, temp_f, dewpoint_f."""
    out = []
    for feat in payload.get("features", []):
        p = feat.get("properties", {})
        ws, wd = p.get("windSpeed") or {}, p.get("windDirection") or {}
        spd = None
        if ws.get("value") is not None:
            spd = round(ws["value"] / (1.852 if "km_h" in (ws.get("unitCode") or "km_h") else 0.514444), 1)
        d = None if wd.get("value") is None else round(wd["value"])
        if spd is None and (rw := raw_wind(p.get("rawMessage"))):
            spd, d = rw[0], rw[1]
        slp = (p.get("seaLevelPressure") or {}).get("value")
        out.append({"observed_at": iso(p.get("timestamp")), "speed_kt": spd, "direction_deg": d,
                    "temp_f": c_to_f((p.get("temperature") or {}).get("value")),
                    "dewpoint_f": c_to_f((p.get("dewpoint") or {}).get("value")),
                    "pressure_mb": None if slp is None else round(slp / 100, 2)})
    return out


def nws_series(station, limit=72):
    try:
        r = requests.get(f"https://api.weather.gov/stations/{station}/observations?limit={limit}",
                         headers={"User-Agent": C.USER_AGENT, "Accept": "application/geo+json"}, timeout=15)
        r.raise_for_status()
        return parse_nws_series(r.json())
    except Exception as e:
        print(f"NWS series {station} failed: {e}")
        return []


def parse_metars(payload):
    """{station: rows, newest first} from aviationweather.gov: the nws_series fields plus weather, visibility and cloud."""
    out = {}
    num = lambda v: float(v) if isinstance(v, (int, float)) else None
    for r in payload or []:
        if not r.get("icaoId") or not r.get("obsTime"):
            continue
        rw = raw_wind(r.get("rawOb"))
        spd, d = (rw[0], rw[1]) if rw else (num(r.get("wspd")), num(r.get("wdir")))
        vis = str(r.get("visib") if r.get("visib") is not None else "").rstrip("+")
        out.setdefault(r["icaoId"], []).append({
            "observed_at": iso(datetime.fromtimestamp(r["obsTime"], timezone.utc)), "speed_kt": spd,
            "direction_deg": None if d is None else round(d), "temp_f": c_to_f(num(r.get("temp"))), "dewpoint_f": c_to_f(num(r.get("dewp"))),
            "pressure_mb": num(r.get("slp")), "wx": r.get("wxString") or "", "vis_mi": float(vis) if vis.replace(".", "", 1).isdigit() else None,
            "clouds": [(c.get("cover"), c.get("base")) for c in r.get("clouds") or []], "cover": r.get("cover")})
    return {k: sorted(v, key=lambda x: x["observed_at"], reverse=True) for k, v in out.items()}


def metars(stations, hours=12):
    """Raw airport reports straight from the FAA/NWS feed, which runs up to 45 minutes ahead of api.weather.gov. {} on failure."""
    try:
        r = requests.get("https://aviationweather.gov/api/data/metar", params={"ids": ",".join(stations), "format": "json", "hours": hours},
                         headers={"User-Agent": C.USER_AGENT}, timeout=15)
        r.raise_for_status()
        return parse_metars(r.json())
    except Exception as e:
        print(f"Airport reports failed: {type(e).__name__}")
        return {}


def merge_series(a, b):
    """Rows of a, with b filling the times and the winds a does not have. Newest first."""
    rows = {r["observed_at"]: r for r in a or [] if r.get("observed_at")}
    for r in b or []:
        if (rows.get(r["observed_at"]) or {}).get("speed_kt") is None:
            rows[r["observed_at"]] = {**rows.get(r["observed_at"], {}), **{k: v for k, v in r.items() if v is not None}, "speed_kt": r["speed_kt"], "direction_deg": r["direction_deg"]}
    return sorted(rows.values(), key=lambda r: r["observed_at"], reverse=True)


def nws_obs(station):
    url = f"https://api.weather.gov/stations/{station}/observations?limit=12"
    try:
        r = requests.get(url, headers={"User-Agent": C.USER_AGENT, "Accept": "application/geo+json"}, timeout=15)
        r.raise_for_status()
        return parse_nws_obs(r.json())
    except Exception as e:
        print(f"NWS {station} failed: {e}")
        return None


def parse_nearby_wind(payload):
    """Newest wind reading from a station's recent observations: speed, direction, gust, time.

    For the PG&E land stations beside Waddell (config.NEARBY_STATIONS). Logged only -- no model and
    no call reads this. The newest record is not always complete, so each field takes the newest
    non-null value, and `observed_at` is the time of the record the speed came from.
    """
    def kt(q):
        v = (q or {}).get("value")
        if v is None:
            return None
        return round(v / (1.852 if "km_h" in ((q or {}).get("unitCode") or "km_h") else 0.514444), 1)
    out = {"speed_kt": None, "direction_deg": None, "gust_kt": None, "observed_at": None, "temp_f": None}
    for feat in payload.get("features", []):
        p = feat.get("properties", {})
        if out["speed_kt"] is None and kt(p.get("windSpeed")) is not None:
            out["speed_kt"] = kt(p.get("windSpeed"))
            d = (p.get("windDirection") or {}).get("value")
            out["direction_deg"] = None if d is None else round(d)
            out["gust_kt"] = kt(p.get("windGust"))
            out["observed_at"] = iso(p.get("timestamp"))
            out["temp_f"] = c_to_f((p.get("temperature") or {}).get("value"))
            break
    return out if out["speed_kt"] is not None else None


def nearby_wind(stations):
    """{station: reading or None}. Never raises: a dead station is a None, not a failed run."""
    out = {}
    for sid in stations:
        try:
            r = requests.get(f"https://api.weather.gov/stations/{sid}/observations?limit=6",
                             headers={"User-Agent": C.USER_AGENT, "Accept": "application/geo+json"}, timeout=12)
            r.raise_for_status()
            out[sid] = parse_nearby_wind(r.json())
        except Exception as e:
            print(f"Nearby station {sid} failed: {e}")
            out[sid] = None
    return out


def parse_oa2(text):
    """Newest OA2 row that has wind: speed (kt), direction, time. None when there is none. Spikes over 40 m/s are dropped."""
    best = None
    for row in list(csv.reader(io.StringIO(text)))[2:]:              # header, then units
        try:
            t, spd, d = row[0], float(row[1]), float(row[2])
        except (IndexError, ValueError):
            continue
        if 0 <= spd <= 40 and d == d and (best is None or t > best[0]):
            best = (t, spd, d)
    return {"speed_kt": round(best[1] / 0.514444, 1), "direction_deg": round(best[2]), "observed_at": best[0]} if best else None


def oa2_wind(now):
    """The buoy off Ano Nuevo, last two days, so a late feed shows its age. Never raises: logged only."""
    since = (now.astimezone(timezone.utc) - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:                                                             # a raw > in the query gets HTTP 500 from this server
        r = requests.get(f"{C.OA2_URL}?time,wind_speed,wind_from_direction&time%3E={since}",
                         headers={"User-Agent": "Mozilla/5.0 (compatible; weather-reader)"}, timeout=10)
        r.raise_for_status()
        return parse_oa2(r.text)
    except Exception as e:
        print(f"OA2 buoy failed: {e}")
        return None


def water_oa2(now):
    """Newest water temperature at the buoy off Ano Nuevo: {temp_f, station, observed_at} or None."""
    since = (now - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        r = requests.get(f"{C.OA2_URL}?time,sea_water_temperature&time%3E={since}",
                         headers={"User-Agent": "Mozilla/5.0 (compatible; weather-reader)"}, timeout=10)
        r.raise_for_status()
        rows = [(x[0], float(x[1])) for x in list(csv.reader(io.StringIO(r.text)))[2:] if len(x) > 1 and x[1] not in ("", "NaN")]
        return {"temp_f": c_to_f(max(rows)[1]), "station": "Buoy off Año Nuevo", "observed_at": iso(max(rows)[0])} if rows else None
    except Exception as e:
        print(f"Water at OA2 failed: {type(e).__name__}")
        return None


def water_monterey():
    """Newest water temperature at the Monterey tide station: {temp_f, station, observed_at} or None."""
    try:
        r = requests.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", timeout=15, headers={"User-Agent": C.USER_AGENT},
                         params={"product": "water_temperature", "station": "9413450", "date": "latest", "time_zone": "gmt",
                                 "units": "english", "format": "json", "application": "WaddellWind"})
        r.raise_for_status()
        x = r.json()["data"][-1]
        return {"temp_f": float(x["v"]), "station": "Monterey", "observed_at": x["t"].replace(" ", "T") + ":00Z"}
    except Exception as e:
        print(f"Water at Monterey failed: {type(e).__name__}")
        return None


NW_SECTOR = (281.25, 348.75)            # WNW, NW and NNW, as the station's page names them


def full_nw_hour(payload, day):
    """Did a station hold northwest for a full hour between 4am and 9am PT? True, False, or None if it sent nothing.

    The definition is the one tested on 2023-26 (claude/anonuevo-line-2026-12-28.md): six 10-minute slots in a row,
    at least five of them WNW, NW or NNW, the last no later than 8:50. A missing reading counts as not northwest.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    slots, seen = [False] * 30, False                       # 4:00, 4:10 ... 8:50
    for feat in payload.get("features", []):
        p = feat.get("properties", {})
        try:
            t = datetime.fromisoformat(p["timestamp"].replace("Z", "+00:00")).astimezone(ZoneInfo("America/Los_Angeles"))
        except (KeyError, AttributeError, ValueError):
            continue
        i = (t.hour * 60 + t.minute - 240) // 10
        if t.date() != day or not 0 <= i < 30:
            continue
        spd, d = (p.get("windSpeed") or {}).get("value"), (p.get("windDirection") or {}).get("value")
        seen = seen or spd is not None
        slots[i] = slots[i] or bool(spd and d is not None and NW_SECTOR[0] <= d < NW_SECTOR[1])
    if not seen:
        return None
    return any(sum(slots[i:i + 6]) >= 5 for i in range(25))


def nw_by_nine(station, day):
    """full_nw_hour() from the live feed. Never raises: no reading is a None."""
    from datetime import datetime, time, timezone
    from zoneinfo import ZoneInfo
    at = lambda h: datetime.combine(day, time(h), ZoneInfo("America/Los_Angeles")).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        r = requests.get(f"https://api.weather.gov/stations/{station}/observations?start={at(4)}&end={at(9)}",
                         headers={"User-Agent": C.USER_AGENT, "Accept": "application/geo+json"}, timeout=12)
        r.raise_for_status()
        return full_nw_hour(r.json(), day)
    except Exception as e:
        print(f"NW by 9am at {station} failed: {e}")
        return None


# ---------------------------------------------------------------- NDBC
MS_TO_KT = 1.94384


def parse_ndbc(text, max_rows=18):
    """NDBC realtime2 rows, newest first: YY MM DD hh mm WDIR WSPD GST ..."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        if len(t) < 8 or t[5] in ("MM", "999") or t[6] == "MM":
            continue
        if float(t[6]) >= 99:                       # historical files mark missing as 99.0 / 999
            continue
        try:
            ts = datetime(int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4]), tzinfo=timezone.utc)
            rows.append({
                "observed_at": iso(ts),
                "direction_deg": int(t[5]),
                "speed_kt": round(float(t[6]) * MS_TO_KT, 1),
                "gust_kt": round(float(t[7]) * MS_TO_KT, 1) if t[7] != "MM" and float(t[7]) < 99 else None,
                "wave_ft": round(float(t[8]) * 3.28084, 1) if len(t) > 8 and t[8] != "MM" and float(t[8]) < 99 else None,
                "period_s": float(t[9]) if len(t) > 9 and t[9] != "MM" and float(t[9]) < 99 else None,
                "wave_dir_deg": int(t[11]) if len(t) > 11 and t[11] not in ("MM", "999") else None,
            })
        except ValueError:
            continue
        if len(rows) >= max_rows:
            break
    return rows


def parse_ndbc_stdmet(text, max_rows=10**7):
    """NDBC *historical* stdmet rows (oldest first), including the fields parse_ndbc drops.

    Added 2026-12-19 for queue item 12: the model has nine pressure-gradient columns and no
    absolute pressure anywhere, so the North Pacific High is invisible to it. Offshore MSLP
    lives in these files and nothing in the codebase read it -- parse_ndbc() extracts wind and
    waves only, which is why "free from a source we already use" still meant unavailable.

    Layout from 2007 on (five time columns, so the same as realtime2 for the wind fields):
      #YY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD PRES ATMP WTMP DEWP VIS TIDE
       0   1  2  3  4   5    6   7    8   9  10  11  12   13   14   15  16   17
    Missing is 99/999/9999 depending on the field. Rows keep their pressure even when the
    wind is missing, because a buoy adrift of its anemometer still reports a useful barometer.
    """
    def num(t, i, cap):
        if len(t) <= i:
            return None
        try:
            v = float(t[i])
        except ValueError:
            return None
        return None if v >= cap else v

    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        if len(t) < 13:
            continue
        try:
            ts = datetime(int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4]), tzinfo=timezone.utc)
        except ValueError:
            continue
        spd = num(t, 6, 99)
        rows.append({
            "observed_at": iso(ts),
            "direction_deg": int(float(t[5])) if num(t, 5, 999) is not None else None,
            "speed_kt": round(spd * MS_TO_KT, 1) if spd is not None else None,
            "gust_kt": round(num(t, 7, 99) * MS_TO_KT, 1) if num(t, 7, 99) is not None else None,
            "pressure_mb": num(t, 12, 9999),
            "air_temp_c": num(t, 13, 999),
            "water_temp_c": num(t, 14, 999),
        })
        if len(rows) >= max_rows:
            break
    return rows


def ndbc_history(buoy, max_rows=18):
    url = f"https://www.ndbc.noaa.gov/data/realtime2/{buoy}.txt"
    try:
        r = requests.get(url, headers={"User-Agent": C.USER_AGENT}, timeout=15)
        r.raise_for_status()
        return parse_ndbc(r.text, max_rows=max_rows)
    except Exception as e:
        print(f"NDBC {buoy} failed: {e}")
        return []


# ---------------------------------------------------------------- ERDDAP (NDBC archive mirror)
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/cwwcNDBCMet.csv"


def parse_erddap(text):
    """CSV from ERDDAP cwwcNDBCMet (row 2 = units, NaN = missing) -> parse_ndbc-shaped rows."""
    import csv, io, math
    lines = text.splitlines()
    if len(lines) < 3:
        return []
    rows = []
    for r in csv.DictReader(io.StringIO("\n".join([lines[0]] + lines[2:]))):
        def num(k):
            try:
                v = float(r.get(k, "nan"))
                return None if math.isnan(v) else v
            except ValueError:
                return None
        wd, ws = num("wd"), num("wspd")
        if wd is None or ws is None:
            continue
        ts = datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
        gst, wv, dp, md = num("gst"), num("wvht"), num("dpd"), num("mwd")
        rows.append({"observed_at": iso(ts), "direction_deg": int(wd), "speed_kt": round(ws * MS_TO_KT, 1),
                     "gust_kt": None if gst is None else round(gst * MS_TO_KT, 1),
                     "wave_ft": None if wv is None else round(wv * 3.28084, 1),
                     "period_s": dp, "wave_dir_deg": None if md is None else int(md)})
    return rows


def erddap_buoy(bid, start, end, timeout=180):
    """Fallback for NDBC years with no published archive file. start/end: 'YYYY-MM-DD'."""
    q = (f"?station,time,wd,wspd,gst,wvht,dpd,mwd&station=%22{bid}%22"
         f"&time%3E={start}T00:00:00Z&time%3C={end}T23:59:59Z")
    r = requests.get(ERDDAP + q, headers={"User-Agent": C.USER_AGENT}, timeout=timeout)
    r.raise_for_status()
    return parse_erddap(r.text)


# ---------------------------------------------------------------- Synoptic
def parse_synoptic(payload):
    """-> {STID: {"temp_f", "speed_kt", "direction_deg", "observed_at"}}

    The /latest endpoint returns each variable as a dict {"value", "date_time"},
    not a list (the old monitor.py indexed v[0], which always failed silently).
    """
    out = {}
    for st in payload.get("STATION", []) or []:
        obs = st.get("OBSERVATIONS", {}) or {}

        def val(key):
            v = obs.get(key)
            if isinstance(v, dict):
                return v.get("value"), v.get("date_time")
            if isinstance(v, list) and v:            # timeseries shape, just in case
                return v[0], None
            return None, None

        temp, t_time = val("air_temp_value_1")
        spd, s_time = val("wind_speed_value_1")
        wdir, _ = val("wind_direction_value_1")
        dew, _ = val("dew_point_temperature_value_1")
        out[st.get("STID")] = {
            "temp_f": round(temp, 1) if temp is not None else None,
            "speed_kt": round(spd, 1) if spd is not None else None,
            "direction_deg": round(wdir) if wdir is not None else None,
            "dewpoint_f": round(dew, 1) if dew is not None else None,
            "elevation_ft": st.get("ELEVATION"),
            "observed_at": iso(t_time or s_time),
        }
    return out


def _synoptic(params):
    params = {"vars": "air_temp,wind_speed,wind_direction,dew_point_temperature",
              "units": "temp|F,speed|kts,height|ft", "within": 120, "token": C.SYNOPTIC_TOKEN, **params}
    r = requests.get("https://api.synopticdata.com/v2/stations/latest", params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    summ = data.get("SUMMARY", {})
    if summ.get("RESPONSE_CODE") not in (1, None):
        print(f"Synoptic says: {summ.get('RESPONSE_CODE')} {summ.get('RESPONSE_MESSAGE')}")
    return parse_synoptic(data)


def ridge_fallback():
    """Highest Synoptic station >1800 ft within 15 mi of Waddell that reports temperature (original fallback)."""
    if not C.SYNOPTIC_TOKEN:
        return None
    try:
        lat, lon = C.WADDELL_LATLON
        stations = _synoptic({"radius": f"{lat},{lon},15", "vars": "air_temp"})
        high = [(v.get("elevation_ft") or 0, k, v) for k, v in stations.items()
                if v.get("temp_f") is not None and (v.get("elevation_ft") or 0) > C.RIDGE_FALLBACK_MIN_FT]
        if high:
            elev, stid, v = max(high, key=lambda x: x[0])
            return {"stid": stid, "elevation_ft": elev, "temp_f": v["temp_f"]}
    except Exception as e:
        print(f"Ridge fallback failed: {http_error(e)}")
    return None


def synoptic_latest(stations):
    """One request for every Synoptic station — keeps us well inside free-tier limits."""
    if not C.SYNOPTIC_TOKEN:
        print("SYNOPTIC_TOKEN not set")
        return {}
    try:
        return _synoptic({"stid": ",".join(stations)})
    except Exception as e:
        print(f"Synoptic failed: {http_error(e)}")
        return {}


# ---------------------------------------------------------------- Oakland sounding (IEM)
M_TO_FT = 3.28084


def parse_sounding(payload, ridge_ft):
    """IEM RAOB JSON → ridge-height temp, marine-layer (inversion base) depth, inversion strength."""
    profs = payload.get("profiles") or []
    if not profs:
        return None
    prof = profs[0]
    levels = sorted(((lv["hght"], lv["tmpc"]) for lv in prof.get("profile", [])
                     if lv.get("hght") is not None and lv.get("tmpc") is not None), key=lambda x: x[0])
    if len(levels) < 3:
        return None
    target = ridge_ft / M_TO_FT
    ridge_c = None
    for (h0, t0), (h1, t1) in zip(levels, levels[1:]):
        if h0 <= target <= h1:
            ridge_c = t0 + (t1 - t0) * (target - h0) / ((h1 - h0) or 1)
            break
    low = [lv for lv in levels if lv[0] <= 3000]                   # lowest 3 km
    base = next((i for i in range(1, len(low)) if low[i][1] > low[i - 1][1]), None)
    base_ft = top_c = None
    if base is not None:
        base_ft = round(low[base - 1][0] * M_TO_FT)
        top_c = max(t for _, t in low[base:])
    return {
        "station": prof.get("station") or C.SOUNDING_STATION,
        "valid": iso(prof.get("valid")),
        "ridge_temp_f": c_to_f(ridge_c),
        "marine_layer_ft": base_ft,
        "inversion_strength_f": None if base is None else round((top_c - low[base - 1][1]) * 9 / 5, 1),
        "surface_temp_f": c_to_f(levels[0][1]),
    }


def fetch_sounding(now_utc, station=None):
    """Latest Oakland balloon within SOUNDING_MAX_AGE_H (tries 12Z today, 00Z today, 12Z yesterday)."""
    from datetime import timedelta
    station = station or C.SOUNDING_STATION
    day = now_utc.replace(minute=0, second=0, microsecond=0)
    for ts in [day.replace(hour=12), day.replace(hour=0), (day - timedelta(days=1)).replace(hour=12)]:
        if ts > now_utc or now_utc - ts > timedelta(hours=C.SOUNDING_MAX_AGE_H):
            continue
        try:
            r = requests.get("https://mesonet.agron.iastate.edu/json/raob.py",
                             params={"ts": ts.strftime("%Y%m%d%H%M"), "station": station},
                             headers={"User-Agent": C.USER_AGENT}, timeout=20)
            r.raise_for_status()
            snd = parse_sounding(r.json(), C.SOUNDING_RIDGE_FT)
            if snd and snd["ridge_temp_f"] is not None:
                return snd
        except Exception as e:
            print(f"Sounding {station} {ts:%Y-%m-%d %HZ} failed: {e}")
    return None


# ---------------------------------------------------------------- surf + tide
def surf_from(rows, now=None):
    """Latest wave observation (NDBC reports waves less often than wind)."""
    for r in rows or []:
        age_h = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00"))).total_seconds() / 3600
        if r.get("wave_ft") is not None and age_h <= 3:
            return {"height_ft": r["wave_ft"], "period_s": r.get("period_s"), "direction_deg": r.get("wave_dir_deg"),
                    "observed_at": r["observed_at"], "source": "Buoy 46012"}
    return None


# ---------------------------------------------------------------- swell (waves only; works for wave-only buoys too)
SWELL_BUOYS = {   # id: (name, lat, lon) — upstream first
    "46214": ("Point Reyes", 37.937, -123.463),
    "46026": ("San Francisco", 37.755, -122.839),
    "46012": ("Half Moon Bay", 37.361, -122.881),
    "46042": ("Monterey Bay", 36.785, -122.396),   # south of Waddell: first to see S/SW swell
}
WADDELL = (37.096, -122.280)


def parse_ndbc_waves(text, max_rows=40):
    """NDBC realtime2: WVHT (col 8, m), DPD (9, s), MWD (11, deg). Rows without waves are skipped."""
    rows = []
    for line in text.splitlines():
        t = line.split()
        if not t or line.startswith("#") or len(t) < 12 or t[8] == "MM":
            continue
        try:
            ts = datetime(int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4]), tzinfo=timezone.utc)
            h = float(t[8])
        except ValueError:
            continue
        if h >= 99:
            continue
        rows.append({"observed_at": iso(ts), "wave_ft": round(h * 3.28084, 1),
                     "period_s": None if t[9] == "MM" else float(t[9]),
                     "wave_dir_deg": None if t[11] == "MM" else int(float(t[11]))})
        if len(rows) >= max_rows:
            break
    return rows


def ndbc_waves(bid):
    try:
        r = requests.get(f"https://www.ndbc.noaa.gov/data/realtime2/{bid}.txt", headers={"User-Agent": C.USER_AGENT}, timeout=20)
        r.raise_for_status()
        return parse_ndbc_waves(r.text)
    except Exception as e:
        print(f"NDBC waves {bid} failed: {e}")
        return []


def _nm(a, b):
    import math
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3440.1 * 2 * math.asin(math.sqrt(h))


def swell_report(waves_by_buoy, now=None):
    """Latest swell per buoy, 3 h trend, and rough arrival time at Waddell (deep-water group speed ≈ 1.52 × period kt)."""
    now = now or datetime.now(timezone.utc)
    out = []
    for bid, (name, la, lo) in SWELL_BUOYS.items():
        rows = waves_by_buoy.get(bid) or []
        if not rows:
            continue
        r0 = rows[0]
        t0 = datetime.fromisoformat(r0["observed_at"].replace("Z", "+00:00"))
        if (now - t0).total_seconds() > 4 * 3600:
            continue
        old = [r for r in rows if 2.5 * 3600 <= (t0 - datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00"))).total_seconds() <= 3.5 * 3600]
        trend = None if not old else round(r0["wave_ft"] - old[0]["wave_ft"], 1)
        dist = _nm((la, lo), WADDELL)
        lead = None if not r0.get("period_s") else round(dist / (1.52 * r0["period_s"]), 1)
        wd = r0.get("wave_dir_deg")
        if bid == "46042" and not (wd is not None and 150 <= wd <= 250):
            lead = None                      # south of Waddell: only "upstream" for S/SW swell
        out.append({"id": bid, "name": name, "height_ft": r0["wave_ft"], "period_s": r0.get("period_s"),
                    "direction_deg": r0.get("wave_dir_deg"), "trend_3h_ft": trend, "distance_nm": round(dist),
                    "lead_h": lead, "observed_at": r0["observed_at"]})
    return out


def tide_now(tides, now_pt):
    """Where the tide is between the bracketing high/low predictions (local time strings 'YYYY-MM-DD HH:MM')."""
    import math
    pts = []
    for t in tides or []:
        try:
            pts.append((datetime.strptime(t["time"], "%Y-%m-%d %H:%M").replace(tzinfo=now_pt.tzinfo), t["height_ft"], t["type"]))
        except (KeyError, ValueError):
            continue
    pts.sort()
    for (ta, ha, ka), (tb, hb, kb) in zip(pts, pts[1:]):
        if ta <= now_pt <= tb:
            f = (now_pt - ta).total_seconds() / max((tb - ta).total_seconds(), 1)
            h = ha + (hb - ha) * (1 - math.cos(math.pi * f)) / 2          # cosine curve between extremes
            rising = kb == "high"
            lo, hi = min(ha, hb), max(ha, hb)
            level = "low" if h < lo + (hi - lo) / 3 else "high" if h > lo + 2 * (hi - lo) / 3 else "mid"
            good = level != "low" and (rising or level == "high")
            return {"height_ft": round(h, 1), "rising": rising, "level": level, "favorable": good,
                    "next": {"type": kb, "time": tb.strftime("%H:%M"), "height_ft": hb},
                    "note": ("Mid-to-high incoming: smoother, better-shaped peaks and more water over the rocks."
                             if good else "Low tide: the beach break dumps faster and the rocks are more exposed."
                             if level == "low" else "Dropping toward low: shape and depth get worse as it falls.")}
    return None


TIDE_STATION = "9413745"   # Santa Cruz, Monterey Bay (NOAA CO-OPS)


def parse_tides(payload):
    out = []
    for p in payload.get("predictions", []):
        out.append({"time": p["t"], "height_ft": round(float(p["v"]), 1), "type": "high" if p["type"] == "H" else "low"})
    return out


def fetch_tides(day_from, days=7):
    params = {"product": "predictions", "station": TIDE_STATION, "datum": "MLLW", "interval": "hilo",
              "units": "english", "time_zone": "lst_ldt", "format": "json", "application": "WaddellWind",
              "begin_date": day_from.strftime("%Y%m%d"), "range": 24 * days}
    import time
    for attempt in range(3):                     # CO-OPS returns the odd 502; a retry usually works
        try:
            r = requests.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", params=params,
                             headers={"User-Agent": C.USER_AGENT}, timeout=20)
            r.raise_for_status()
            tides = parse_tides(r.json())
            if tides:
                _tide_cache_save(tides)
            return tides
        except Exception as e:
            print(f"Tides failed (try {attempt + 1}): {e}")
            time.sleep(3 * (attempt + 1))
    cached = _tide_cache_load()
    print(f"Tides: using {len(cached)} cached predictions")
    return cached


TIDE_CACHE = os.environ.get("TIDE_CACHE", os.path.join(os.environ.get("OUT_DIR", "public"), "tides_cache.json"))


def _tide_cache_save(tides):
    try:
        with open(TIDE_CACHE, "w") as f:
            json.dump(tides, f, default=str)
    except OSError as e:
        print(f"Tide cache write failed: {e}")


def _tide_cache_load():
    """Predictions are fixed in advance, so a cached week stays valid through a CO-OPS outage."""
    try:
        with open(TIDE_CACHE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []
