"""Right-now fields for the top of the Waddell Wind page: sky, water, air temperature, wind direction, today's fog frames.

Display only. No model or call reads any of these. A field with nothing current behind it is None.
"""
from datetime import datetime, timedelta, timezone

from . import config as C
from . import sources as S

SKY_MAX_MIN, WIND_MAX_MIN = 90, 60
AIRPORTS = (("KHAF", "Half Moon Bay"), ("KWVI", "Watsonville"))       # the two either side of Waddell
LOW_CLOUD_FT = 1000             # cloud this low over an airport is fog on the bluff
WATER_MAX_H = 30                # the buoy off Ano Nuevo uploads about once a day; water moves slowly


def _age_min(iso, now):
    try:
        return (now - datetime.fromisoformat(iso.replace("Z", "+00:00"))).total_seconds() / 60
    except (AttributeError, ValueError):
        return 1e9


def sky(metars, fog_now, now, daylight=True):
    """Rain comes from the airport reports, sun against cloud from the satellite over Waddell, fog against higher cloud from the airports."""
    seen = [(sid, name, r) for sid, name in AIRPORTS
            if (r := next(iter((metars or {}).get(sid) or []), None)) and _age_min(r["observed_at"], now) <= SKY_MAX_MIN]
    sat = (fog_now or {}).get("coast")
    if not seen and sat is None:
        return None
    wet = [x for x in seen if any(k in x[2].get("wx", "") for k in ("RA", "DZ", "TS", "UP", "SN", "GR"))]
    base = lambda r: min([b for c, b in r.get("clouds") or [] if c in ("BKN", "OVC", "OVX") and b is not None], default=None)
    foggy = [x for x in seen if "FG" in x[2].get("wx", "") or (x[2].get("vis_mi") is not None and x[2]["vis_mi"] < 1)
             or ((b := base(x[2])) is not None and b <= LOW_CLOUD_FT)]
    covered = [x for x in seen if base(x[2]) is not None]
    told = [x for x in seen if x[2].get("clouds") or x[2].get("cover")]           # did the airport say anything about cloud?
    if wet and (sat is None or sat > 0.3):
        kind, src = "rain", wet[0]
    elif sat is not None:
        kind = "sunny" if sat <= 0.3 else ("foggy" if foggy else "cloudy") if sat > 0.7 else "partly"
        src = (foggy or told or seen or [None])[0]
    elif told:
        src = (foggy or covered or told)[0]
        kind = "foggy" if foggy else "cloudy" if covered else "sunny"
    else:
        return None
    label = {"sunny": "Sunny" if daylight else "Clear", "partly": "Patchy fog" if foggy else "Partly cloudy", "cloudy": "Cloudy", "foggy": "Foggy", "rain": "Rain"}[kind]
    by_sat = sat is not None and kind != "rain"
    return {"kind": kind, "label": label, "temp_f": None, "station": "Satellite over Waddell" if by_sat else src[1],
            "observed_at": S.iso(fog_now.get("time")) if by_sat else src[2]["observed_at"]}


def water(now):
    """Newest believable water temperature. The buoy 1.5 miles off Ano Nuevo first: in spring and summer Monterey runs about 5 F warmer."""
    mon = S.water_monterey()
    oa2 = S.water_oa2(now)
    if mon and _age_min(mon["observed_at"], now) > 6 * 60:
        mon = None
    # The buoy's thermometer sent nonsense in May and June 2026, so it must look like seawater and sit near Monterey.
    if oa2 and _age_min(oa2["observed_at"], now) <= WATER_MAX_H * 60 and 46 <= oa2["temp_f"] <= 70 and mon and -14 <= oa2["temp_f"] - mon["temp_f"] <= 4:
        return oa2
    return mon


def direction(an, hmb, now, least_an=3):
    """(degrees, station) from Ano Nuevo, else Half Moon Bay, else a faint Ano Nuevo wind. A calm report says 0 degrees, which is not north."""
    if _age_min(hmb.get("observed_at"), now) > 90:
        hmb = {}
    for o, who, least in ((an, "Año Nuevo", least_an), (hmb, "Half Moon Bay", 3), (an, "Año Nuevo", 0.1)):
        if o.get("direction_deg") is not None and (o.get("speed_kt") or 0) >= least:
            return o["direction_deg"], who
    return None, None


def attach(s, state, now_pt):
    now = now_pt.astimezone(timezone.utc)
    s["water"] = water(now)
    an = (s.get("nearby") or {}).get("069PG") or {}
    an_ok = an.get("speed_kt") is not None and _age_min(an.get("observed_at"), now) <= WIND_MAX_MIN
    if s.get("sky") and an_ok and an.get("temp_f") is not None:
        s["sky"]["temp_f"], s["sky"]["temp_station"] = an["temp_f"], "Año Nuevo"
    # at night a light wind at Ano Nuevo is often air draining off the hills, so it needs more speed to speak for the beach
    for est, least in ((s.get("now"), 3), (s.get("now_night"), 5)):
        if (est or {}).get("est_mph") is not None:
            est["direction_deg"], est["direction_from"] = direction(an if an_ok else {}, s.get("hmb") or {}, now, least)
    # today's satellite frames for the fog map, oldest first; the file is rewritten every 15 minutes, so keep one per half hour
    today, was = str(now_pt.date()), state.get("fog_frames") or {}
    frames = was.get("frames", []) if was.get("date") == today else []
    f = s.get("fog_now") or {}
    if f.get("grid"):
        slot = lambda t: (t[:2], int(t[3:]) // 30)
        t = now_pt.strftime("%H:%M")
        frames = [x for x in frames if slot(x["t"]) != slot(t)] + [{"t": t, **{k: f.get(k) for k in ("coast", "offshore", "mbay", "grid")}}]
    state["fog_frames"] = {"date": today, "frames": frames}
    s["fog_frames"] = frames
