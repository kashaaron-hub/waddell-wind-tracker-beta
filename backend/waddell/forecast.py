"""Model forecast from Open-Meteo (free, no key): HRRR hourly wind at the beach,
plus forecast SFO−SAC pressure gradient. Display-only: it does not change the status colour."""
from datetime import datetime

import requests

from . import config as C
from . import sources  # noqa: F401  (applies the IPv4 fix)

POINTS = {  # lat, lon
    "waddell": (37.0965, -122.2766),
    "sfo": (37.6190, -122.3749),
    "sac": (38.5125, -121.4935),
}
# Open-Meteo has renamed the HRRR id over time; try in order.
MODELS = ["ncep_hrrr_conus", "gfs_hrrr", "best_match"]
DAY_HOURS = range(8, 20)   # 8am–7pm PT


def parse_forecast(payload, model, today):
    """payload = Open-Meteo list response for [waddell, sfo, sac], timezone America/Los_Angeles."""
    w, sfo, sac = (p["hourly"] for p in payload)
    hours = []
    for i, t in enumerate(w["time"]):
        dt = datetime.fromisoformat(t)
        if dt.strftime("%Y-%m-%d") != today or dt.hour not in DAY_HOURS:
            continue
        spd, d, g = w["wind_speed_10m"][i], w["wind_direction_10m"][i], w["wind_gusts_10m"][i]
        ps, pc = sfo["pressure_msl"][i], sac["pressure_msl"][i]
        grad = round(ps - pc, 1) if ps is not None and pc is not None else None
        ride = (spd is not None and d is not None and spd >= C.WIND_MIN_KT
                and C.WIND_DIR_MIN <= d <= C.WIND_DIR_MAX)
        hours.append({"hour": dt.hour, "wind_kt": None if spd is None else round(spd, 1),
                      "gust_kt": None if g is None else round(g, 1),
                      "direction_deg": None if d is None else round(d),
                      "gradient_mb": grad, "rideable": ride})
    ride_hours = [h["hour"] for h in hours if h["rideable"]]
    winds = [h["wind_kt"] for h in hours if h["wind_kt"] is not None]
    grads = [h["gradient_mb"] for h in hours if h["gradient_mb"] is not None]
    return {
        "date": today,
        "model": model,
        "hours": hours,
        "window": {"start_hour": ride_hours[0], "end_hour": ride_hours[-1] + 1} if ride_hours else None,
        "peak_wind_kt": max(winds) if winds else None,
        "peak_gradient_mb": max(grads) if grads else None,
    }


COMPASS = {d: i * 22.5 for i, d in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}


def parse_nws_hourly(payload, today):
    """NWS forecastHourly → same shape as parse_forecast (no gusts or pressure in this product)."""
    hours = []
    for per in payload.get("properties", {}).get("periods", []):
        dt = datetime.fromisoformat(per["startTime"])
        if dt.strftime("%Y-%m-%d") != today or dt.hour not in DAY_HOURS:
            continue
        nums = [float(x) for x in str(per.get("windSpeed", "")).replace("to", " ").split() if x.replace(".", "").isdigit()]
        spd = round(max(nums) / 1.15078, 1) if nums else None                  # mph → kt, upper end of "10 to 15"
        d = COMPASS.get(per.get("windDirection"))
        ride = spd is not None and d is not None and spd >= C.WIND_MIN_KT and C.WIND_DIR_MIN <= d <= C.WIND_DIR_MAX
        hours.append({"hour": dt.hour, "wind_kt": spd, "gust_kt": None,
                      "direction_deg": None if d is None else round(d), "gradient_mb": None, "rideable": ride})
    ride_hours = [h["hour"] for h in hours if h["rideable"]]
    winds = [h["wind_kt"] for h in hours if h["wind_kt"] is not None]
    return {"date": today, "model": "NWS hourly forecast", "hours": hours,
            "window": {"start_hour": ride_hours[0], "end_hour": ride_hours[-1] + 1} if ride_hours else None,
            "peak_wind_kt": max(winds) if winds else None, "peak_gradient_mb": None}


def _nws_payload():
    """The raw NWS hourly payload. It already covers several days -- see fetch_forecast_days."""
    lat, lon = POINTS["waddell"]
    h = {"User-Agent": C.USER_AGENT, "Accept": "application/geo+json"}
    pt = requests.get(f"https://api.weather.gov/points/{lat},{lon}", headers=h, timeout=15)
    pt.raise_for_status()
    r = requests.get(pt.json()["properties"]["forecastHourly"], headers=h, timeout=20)
    r.raise_for_status()
    return r.json()


def fetch_nws_hourly(today):
    try:
        return parse_nws_hourly(_nws_payload(), today)
    except Exception as e:
        print(f"NWS hourly forecast failed: {e}")
        return None


def fetch_forecast_days(days):
    """One network fetch, parsed for each requested day -> {day: forecast or None}.

    Both feeds already return several days: the NWS hourly product covers about a week and
    Open-Meteo is asked for `forecast_days: 2`. Until 2026-12-20 the code fetched all of that and
    then filtered a single day away, which is why NDF-1 read "Tomorrow: no forecast yet" for the
    whole stretch between noon and sunset -- it was asking about tomorrow while the fetch was
    still pinned to today. Nothing new is requested here; what arrives is simply kept.
    """
    days = [str(d) for d in days]
    out = {d: None for d in days}
    try:
        payload = _nws_payload()
        for d in days:
            fc = parse_nws_hourly(payload, d)
            if fc and fc["hours"]:
                out[d] = fc
    except Exception as e:
        print(f"NWS hourly forecast failed: {e}")
    missing = [d for d in days if out[d] is None]
    for d in missing:                       # Open-Meteo fallback, per day (it is the cheap path)
        out[d] = fetch_open_meteo(d)
    return out


def fetch_forecast(today):
    """NWS hourly forecast first (reachable from GitHub runners); Open-Meteo HRRR as fallback."""
    fc = fetch_nws_hourly(today)
    if fc and fc["hours"]:
        return fc
    return fetch_open_meteo(today)


def fetch_open_meteo(today):
    params = {
        "latitude": ",".join(str(p[0]) for p in POINTS.values()),
        "longitude": ",".join(str(p[1]) for p in POINTS.values()),
        "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m,pressure_msl",
        "wind_speed_unit": "kn",
        "timezone": "America/Los_Angeles",
        "forecast_days": 2,
    }
    for model in MODELS:
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast",
                             params={**params, "models": model}, timeout=(5, 20))
            if r.status_code == 400:          # unknown model id → try next
                continue
            r.raise_for_status()
            return parse_forecast(r.json(), model, today)
        except requests.Timeout as e:
            print(f"Open-Meteo {model} timed out: {e}")
            return None                       # a different model id won't fix a network timeout
        except Exception as e:
            print(f"Open-Meteo {model} failed: {e}")
    return None
