"""Now at the Bluff: live rideable status + likely zone from live sensors only (no forecast models).

Trained on iKitesurf Bluff readings, Apr–Sep 2021–26 (19,500 half-hours, 10:00–19:30). Inputs mirror the
training exactly: latest buoy obs (46042, 46026), latest ASOS obs (KHAF, KSFO, KMRY, KSQL, KPAO, KOAK), the
reading about an hour earlier, and today's max / mean NW wind since 10am at 46042, 46026 and KHAF.
Status: red if rideable chance < 3% (missed 3.2% of rideable times in testing, right 98%), green from 85% (right 92%),
yellow in between. The zone is shown as the likely pair of neighbouring zones (right 85% on green).
"""
import math, os
from datetime import datetime, timedelta, timezone

import numpy as np

from waddell import zones as Z

_M = _MW = _MN = None
WINTER_MONTHS = (10, 11, 12, 1, 2, 3)      # the April-September model reads 2 mph high here and misses strong south wind
ASOS = ["KHAF", "KSFO", "KMRY", "KSQL", "KPAO", "KOAK"]
BUOYS = ["46042", "46026"]


# "Too close to tell": within this many mph of the rideable line the live estimate is close to a
# coin flip (measured 2026-12-18, nowcast_band.json). The width is a display choice; the figures
# quoted beside it are read from the artifact, never typed.
BAND_MPH = 2.0
RIDE_MPH = 16.7


def _band_figures():
    """(right inside the band, right outside it, share of half-hours in it) at BAND_MPH."""
    for r in _model().get("band") or []:
        if r["band_mph"] == BAND_MPH and r.get("in_band_right") is not None:
            return r["in_band_right"], r["outside_right"], r["share_in_band"]
    return None, None, None


def _accuracy_line():
    """Generated from the model's own held-out figures, never typed.

    The typed line said "red missed 3%... zone pair right 85%" from a build on truth that was
    corrected twice since. Figures live in the artifact (training/nowcast/build_nowcast.py).
    """
    t = _model().get("test")
    if not t:
        return "Tested on past summers; see the model card."
    return (f"Tested on past summers (each season predicted by the other five): red missed "
            f"{t['red_miss']:.0f}% of rideable times; green was right {t['green_right']:.0f}%; "
            f"the zone pair was right {t['zone_pair_right']:.0f}%.")


def _model():
    global _M
    if _M is None:
        import joblib
        _M = joblib.load(os.path.join(os.path.dirname(__file__), "nowcast_model.joblib"))
    return _M


def winter_model():
    """The October-March estimate (training/nowcast/build_winter.py), or None if the file is missing."""
    global _MW
    path = os.path.join(os.path.dirname(__file__), "nowcast_winter.joblib")
    if _MW is None and os.path.exists(path):
        import joblib
        _MW = joblib.load(path)
    return _MW


def night_model(now_pt):
    """The all-hours estimate for this half of the year (training/nowcast/build_night.py), or None if the file is missing."""
    global _MN
    path = os.path.join(os.path.dirname(__file__), "nowcast_night.joblib")
    if _MN is None and os.path.exists(path):
        import joblib
        _MN = joblib.load(path)
    return (_MN or {}).get("winter" if now_pt.month in WINTER_MONTHS else "season")


def off_hours(inputs, now_pt, sunset_pt):
    """Wind speed at the Bluff while nowcast() is off: before its first hour and after sunset. None while nowcast() is on.

    A speed only, with no rideable call, no kite and no status, and it is published apart from `now`, so nothing that
    reads `now` can mistake it for one (owner, 2027-01-01: speed and direction at any hour, rougher at night is fine).
    """
    M = night_model(now_pt)
    if not inputs or not M or start_hour(now_pt) <= now_pt.hour + now_pt.minute / 60 and now_pt < sunset_pt:
        return None
    f, used = features(inputs, now_pt)
    if why := _blocked(used):
        return {"est_mph": None, "blocked": why}
    import pandas as pd
    x = pd.DataFrame([[np.nan if f.get(c) is None else f[c] for c in M["features"]]], columns=M["features"], dtype=float)
    t = M["test"]
    return {"est_mph": round(max(0.0, float(M["mph_model"].predict(x)[0])), 1), "give_or_take_mph": 5, "sources": used,
            "accuracy": (f"Tested on night readings from {t['years']} past years: within 5 mph {t['within5']:.0f}% of the time, "
                         f"{t['windy_within5']:.0f}% when it was blowing 10 or more, when it read about {abs(t['windy_bias']):.0f} mph low.")}


def _blocked(used):
    """The sensor the estimate cannot do without, in plain words, or None."""
    if "KHAF" not in used:
        return "Half Moon Bay is not reporting"
    return None if any(u in used for u in BUOYS) else "The Monterey Bay and San Francisco buoys are not reporting"


def start_hour(now_pt):
    """First hour each model was trained on: 8 AM in winter, 10 AM in season."""
    return 8 if now_pt.month in WINTER_MONTHS and winter_model() else 10


def fetch_inputs(metars=None):
    """metars: sources.metars() output. It fills winds that api.weather.gov blanks or has not published yet."""
    from waddell import sources as S
    return {"buoys": {b: S.ndbc_history(b, max_rows=90) for b in BUOYS},
            "asos": {s: S.merge_series(S.nws_series(s, limit=72 if s == "KHAF" else 6), (metars or {}).get(s)) for s in ASOS}}


def _t(r):
    try:
        return datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00"))
    except Exception:
        return None


def _nw(spd, d):
    return None if spd is None or d is None else spd * math.cos(math.radians(d - 315))


def _x(spd, d):
    return None if spd is None or d is None else spd * math.sin(math.radians(d - 315))


def _rows(series, now):
    """Rows with a time and a speed, newest first, no older than 12 h and not from the future."""
    out = [(t, r) for r in series or [] if r.get("speed_kt") is not None and (t := _t(r)) and now - timedelta(hours=12) <= t <= now + timedelta(minutes=5)]
    return sorted(out, key=lambda x: x[0], reverse=True)


def features(inputs, now_pt):
    now = now_pt.astimezone(timezone.utc)
    f = {"h": now_pt.hour + now_pt.minute / 60, "doy": now_pt.timetuple().tm_yday}
    day_start = now_pt.replace(hour=9, minute=25, second=0, microsecond=0).astimezone(timezone.utc)  # 10:00 minus data delay
    used = []
    for name, series, is_buoy in [(b, inputs["buoys"].get(b), True) for b in BUOYS] + [(s, inputs["asos"].get(s), False) for s in ASOS]:
        rows = _rows(series, now)
        if not rows or now - rows[0][0] > timedelta(minutes=110):
            continue
        t0, r = rows[0]
        spd, d = r["speed_kt"], r.get("direction_deg")
        used.append(name)
        f[f"{name}_spd"], f[f"{name}_nw"], f[f"{name}_x"] = spd, _nw(spd, d), _x(spd, d)
        if is_buoy and r.get("gust_kt") is not None:
            f[f"{name}_gsp"] = r["gust_kt"] - spd
        if not is_buoy:
            f[f"{name}_t"] = r.get("temp_f")
        if name in ("46042", "46026", "KHAF"):
            old = [(abs((t0 - t).total_seconds() - 3600), rr) for t, rr in rows if 1800 <= (t0 - t).total_seconds() <= 5400]
            if old:
                rr = min(old, key=lambda x: x[0])[1]
                f[f"{name}_nw_m60"] = _nw(rr["speed_kt"], rr.get("direction_deg"))
            today = [_nw(rr["speed_kt"], rr.get("direction_deg")) for t, rr in rows if t >= day_start]
            today = [v for v in today if v is not None]
            if today:
                f[f"{name}_nwmax"], f[f"{name}_nwmean"] = max(today), sum(today) / len(today)
    return f, used


def _winter_line(t):
    return (f"Tested on past winters (each predicted by the others): typically {t['mph_med_err']:.1f} mph off, within 5 mph {t['within5']:.0f}% of the time. "
            f"When it said rideable it was right {t['est_rideable_right']:.0f}% of the time, but it missed {100 - t['est_rideable_caught']:.0f}% of rideable "
            f"half-hours, and it reads about {abs(t['mean_err_when_bluff_20plus']):.0f} mph low when the Bluff is over 20.")


def _band_note():
    """Why a reading near the line is not called, in the numbers that sized the band."""
    ib, ob, share = _band_figures()
    if ib is None:
        return (f"Within {BAND_MPH:g} mph of the rideable line this estimate is close to a coin "
                f"flip, so it is not called either way.")
    return (f"Within {BAND_MPH:g} mph of the rideable line this estimate was right "
            f"{ib:.0f}% of the time on past summers, against {ob:.0f}% outside it — about one "
            f"reading in {round(100 / share)} lands here, and those are not called either way.")


def nowcast(inputs, now_pt, sunset_pt):
    if not inputs:
        return None
    h = now_pt.hour + now_pt.minute / 60
    if h < start_hour(now_pt) or now_pt >= sunset_pt:
        return None                                  # trained 10:00–19:30 in season, 8:00–17:00 in winter
    winter = start_hour(now_pt) == 8
    M = winter_model() if winter else _model()
    f, used = features(inputs, now_pt)
    if why := _blocked(used):
        return {"status": "unknown", "headline": "Live sensors offline", "sources": used, "blocked": why}
    import pandas as pd
    x = pd.DataFrame([[np.nan if f.get(c) is None else f[c] for c in M["features"]]], columns=M["features"], dtype=float)
    p = M["model"].predict_proba(x)[0]               # none, light, normal, nuking
    p_ride = float(p[1:].sum())
    status = "red" if p_ride < M["red_below"] else "green" if p_ride >= M["green_from"] else "orange"
    # The estimate, and the band around the rideable line where it is not worth trusting.
    est = float(M["mph_model"].predict(x)[0]) if M.get("mph_model") is not None else None
    too_close = est is not None and abs(est - RIDE_MPH) <= BAND_MPH
    if too_close:
        status = "orange"
    pz = p[1:] / max(p[1:].sum(), 1e-9)
    top = int(pz.argmax()) + 1
    nb = 2 if top in (1, 3) else (1 if pz[0] > pz[2] else 3)
    pair = sorted({top, nb})
    names = [Z.ZONES[i] for i in pair]
    label = "–".join(Z.ZONE_LABEL[n] for n in names)
    rep = {"light": 18, "normal": 22, "nuking": 27}            # representative avg mph for kite advice
    k_top = Z.kite(Z.ZONES[top], rep[Z.ZONES[top]], rep[Z.ZONES[top]] + Z.SPREAD_MPH)
    k_alt = Z.kite(Z.ZONES[nb], rep[Z.ZONES[nb]], rep[Z.ZONES[nb]] + Z.SPREAD_MPH)
    kite = f"Rig the {k_top['text']}, have the {k_alt['text']} ready" if k_alt and k_alt["text"] != k_top["text"] else f"Rig the {k_top['text']}"
    if too_close:
        # No kite advice on a reading we are not calling: 64% right here against 94% outside.
        headline, kite = "Too close to tell · right on the edge", None
    elif status == "red":
        headline, kite = "Not rideable right now", None
    elif status == "orange":
        headline = f"Could go either way · if it's on: {label}"
    else:
        headline = f"Rideable · likely {label}"
    south = winter and any(r.get("direction_deg") is not None and 120 <= r["direction_deg"] <= 240 for _, r in _rows((inputs.get("asos") or {}).get("KHAF"), now_pt.astimezone(timezone.utc))[:1])
    if south and status != "red":                     # wind speed only: storm wind here is not a session to rig up for
        kite = None
        if status == "green":
            headline = "Strong south wind: experts only"
    return {"status": status, "headline": headline, "rideable_pct": round(p_ride * 100),
            "zone_pair": names, "zone_label": label, "zone_probs": {Z.ZONES[i]: round(float(p[i]) * 100) for i in range(4)},
            "est_mph": None if est is None else round(est, 1), "too_close": bool(too_close),
            "band_note": (_band_note() if not winter else "Right on the rideable line, where this estimate is close to a coin flip.") if too_close else None,
            "trained_for": "winter" if winter else "season",
            "kite_text": kite, "sources": used,
            "basis": (f"Live estimate from buoys 46042 & 46026 and {'2' if winter else '6'} coastal airports, trained on "
                      f"{'past winters' if winter else '6 summers'} of Bluff readings. Not a forecast."),
            "accuracy": _winter_line(M["test"]) if winter else _accuracy_line()}
