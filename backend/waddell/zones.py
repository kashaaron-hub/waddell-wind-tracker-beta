"""Wind zones (light / normal / nuking), kite suggestions, named calls and window outlooks.

Zones use the Bluff average wind in mph. Gusts and lulls run ~5 mph either side of the average at
Waddell (2021–26 iKitesurf Bluff: median +5.3 / −5.3 mph), so when no measured gust/lull exists we use
that spread. Nuking also triggers on gusts ≥ 30 mph; a light zone with lulls under 12 mph is flagged "lully".
Window outlooks come from zone_transitions.json: how the category moved from each call time to later
windows on Apr–Sep 2021–26 days. Defaults assume an 80 kg rider on a surfboard (profiles come later).
"""
import json, os
from datetime import datetime, time

CUTOFF_MPH, NORMAL_MPH, NUKE_MPH = 16.7, 19.0, 25.0
NUKE_GUST_MPH, LULLY_MPH = 30.0, 12.0
SPREAD_MPH = 5.3
ZONES = ("none", "light", "normal", "nuking")
ZONE_LABEL = {"none": "Not enough wind", "light": "Light", "normal": "Normal", "nuking": "Nuking"}
DEFAULT_RIDER = {"weight_kg": 80, "board": "surfboard", "quiver_m": [12, 10, 8, 7, 6, 5]}

# Named calls (PT). Updates still run every 15 min; any zone change shows straight away.
CALLS = [("morning", time(9, 0), "Morning outlook"), ("midday", time(12, 30), "Midday call"),
         ("afternoon", time(15, 0), "Afternoon call"), ("evening", time(17, 0), "Evening call")]
WINDOWS = [("midday", 12.0, 14.0, "12–2"), ("afternoon", 14.0, 17.0, "2–5"), ("evening", 17.0, 19.5, "5–sunset")]
# share of days still calm at each call that turned out good (base rate when no morning chance is known)
CALM_GOOD_RATE = {"morning": 0.39, "midday": 0.26, "afternoon": 0.10, "evening": 0.03}

_T = None


def _table():
    global _T
    if _T is None:
        with open(os.path.join(os.path.dirname(__file__), "zone_transitions.json")) as f:
            _T = json.load(f)
    return _T


def zone(avg_mph, gust_mph=None, lull_mph=None):
    """Zone + display numbers for one reading. Returns None when there's no reading."""
    if avg_mph is None:
        return None
    gust = gust_mph if gust_mph is not None else avg_mph + SPREAD_MPH
    lull = lull_mph if lull_mph is not None else max(0.0, avg_mph - SPREAD_MPH)
    if avg_mph >= NUKE_MPH or (avg_mph >= NORMAL_MPH and gust >= NUKE_GUST_MPH):
        z = "nuking"
    elif avg_mph >= NORMAL_MPH:
        z = "normal"
    elif avg_mph >= CUTOFF_MPH:
        z = "light"
    else:
        z = "none"
    return {"zone": z, "label": ZONE_LABEL[z], "avg_mph": round(avg_mph), "gust_mph": round(gust), "lull_mph": round(lull),
            "lully": z == "light" and lull < LULLY_MPH, "measured_gust": gust_mph is not None,
            "kite": kite(z, avg_mph, gust)}


def kite(z, avg_mph, gust_mph):
    """Suggested kite for the default rider (80 kg, surfboard). Rough guide until rider profiles exist."""
    if z == "light":
        return {"size_m": 12, "text": "12m (big kite)"}
    if z == "normal":
        return {"size_m": 9 if avg_mph >= 22 else 10, "text": "9–10m" if avg_mph >= 22 else "10m"}
    if z == "nuking":
        if avg_mph >= 32 or gust_mph >= 38:
            return {"size_m": 5, "text": "5m"}
        if avg_mph >= 28 or gust_mph >= 34:
            return {"size_m": 6, "text": "6m"}
        return {"size_m": 7, "text": "7–8m"}
    return None


def current_call(now_pt):
    """The last named call at or before now, and the next one (None after the evening call)."""
    t = now_pt.time()
    last, nxt = None, None
    for cid, ct, label in CALLS:
        if t >= ct:
            last = (cid, ct, label)
        elif nxt is None:
            nxt = (cid, ct, label)
    fmt = lambda c: None if c is None else {"id": c[0], "label": c[2], "time": c[1].strftime("%-I:%M %p")}
    return fmt(last), fmt(nxt)


def window_outlook(call_id, now_zone, now_hour, good_chance=None):
    """Probabilities per remaining window: {window: {none, light, normal, nuking, likely, label}}."""
    T = _table().get(call_id or "morning", {})
    if now_zone == "none":
        p = good_chance if good_chance is not None else CALM_GOOD_RATE.get(call_id, 0.2)
        g, b = T.get("none_good", {}), T.get("none_bad", {})
        rows = {w: {k: p * g.get(w, {}).get(k, 0) + (1 - p) * b.get(w, {}).get(k, 0) for k in ZONES} for w in set(g) | set(b)}
    else:
        rows = {w: {k: v.get(k, 0) for k in ZONES} for w, v in T.get(now_zone, {}).items()}
    out = []
    for wid, a, b, label in WINDOWS:
        if b <= now_hour or wid not in rows:
            continue
        r = rows[wid]
        likely = max(ZONES, key=lambda k: r[k])
        rideable = r["light"] + r["normal"] + r["nuking"]
        out.append({"window": wid, "label": label, **{k: round(r[k] * 100) for k in ZONES},
                    "rideable_pct": round(rideable * 100), "likely": likely, "likely_label": ZONE_LABEL[likely]})
    return out


def forecast_windows(hours, sunset_hour=19.5, offset_kt=4.0):
    """Tomorrow: zone per window from hourly forecast NW wind (Bluff ≈ forecast + ~4 kt on NW days)."""
    out = []
    for wid, a, b, label in WINDOWS:
        b = min(b, sunset_hour)
        hs = [h for h in hours or [] if a <= (h.get("hour") or 0) < b and h.get("wind_kt") is not None
              and h.get("direction_deg") is not None and 270 <= h["direction_deg"] <= 340]
        allh = [h for h in hours or [] if a <= (h.get("hour") or 0) < b and h.get("wind_kt") is not None]
        if not allh:
            continue
        kt = max((h["wind_kt"] for h in hs), default=0) + (offset_kt if hs else 0)
        z = zone(kt * 1.15078 if hs else 0.0)
        out.append({"window": wid, "label": label, "zone": z["zone"], "zone_label": z["label"], "avg_mph": z["avg_mph"],
                    "kite": z["kite"]})
    return out
