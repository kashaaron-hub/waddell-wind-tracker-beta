"""Named forecast models, selectable in the app.

    WWF-WFM-1  Original 3-stage rules (gradient, inversion, heat, eddy) from the first monitor.py
    WWF-WFM-2  Station model: 9am buoy rule + Half Moon Bay / Monterey Bay eddy check + live Bluff estimate
    WWF-NDF-1  Next-day forecast, shown after sunset until morning (forecast wind + day-to-day persistence)

WWF = Waddell Wind Finder · WFM = wind forecast model · NDF = next-day forecast.
Every model returns the same shape: status / headline / summary / checks (+ extras).
Coefficients and thresholds come from the 2026 season vs iKitesurf Waddell Bluff
(see claude/station-correlations-2026.md in the project).
"""
import math
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import config as C

PT = ZoneInfo("America/Los_Angeles")
MPH = 1.15078
GO_MPH = C.WIND_MIN_KT * MPH          # 14.5 kt = 16.7 mph

# ---------------------------------------------------------------- sun
def sunset_pt(day, lat=37.0965, lon=-122.2766):
    """NOAA sunset approximation (± a couple of minutes) for a local date."""
    n = day.timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha = math.degrees(math.acos(math.cos(math.radians(90.833)) / (math.cos(math.radians(lat)) * math.cos(decl))
                                - math.tan(math.radians(lat)) * math.tan(decl)))
    utc_min = 720 - 4 * (lon - ha) - eqt
    t = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(minutes=utc_min)
    return t.astimezone(PT)


def in_sector(deg, lo, hi):
    return deg is not None and lo <= deg <= hi


def f1(v, unit=""):
    return "—" if v is None else f"{v:.1f}{unit}"


def chk(cid, label, ok, detail):
    return {"id": cid, "stage": "model", "label": label, "ok": ok, "passes": bool(ok) if ok is not None else False,
            "detail": detail}


# ---------------------------------------------------------------- live Bluff estimate
EST_46012 = [6.849, 0.606, 0.025, 0.475, -0.040, 0.205, -0.168]   # const, buoyNW, buoyOther, hmbNW, hmbOther, h, h²
EST_46042 = [1.946, 0.887, 0.128, 0.108, 1.839, 0.028, -0.152]    # const, b42NW, b42Other, hmb, hmbSoutherly, h, h²


def bluff_estimate(b12, b42, hmb, now_pt):
    """Estimated Waddell Bluff average wind (mph) from free stations. Trained 10am–7pm; hour clamped to that range."""
    h = min(max(now_pt.hour + now_pt.minute / 60, 10), 19) - 14.5
    ests = []
    hmb_mph = None if hmb.get("speed_kt") is None else hmb["speed_kt"] * MPH
    hdir = hmb.get("direction_deg")
    if b12.get("speed_kt") is not None and hmb_mph is not None:
        bm = b12["speed_kt"] * MPH
        nwb = 1.0 if in_sector(b12.get("direction_deg"), 270, 335) else 0.0
        nwh = 1.0 if in_sector(hdir, 270, 360) else 0.0
        c = EST_46012
        ests.append(c[0] + c[1] * bm * nwb + c[2] * bm * (1 - nwb) + c[3] * hmb_mph * nwh + c[4] * hmb_mph * (1 - nwh)
                    + c[5] * h + c[6] * h * h)
    if b42.get("speed_kt") is not None and hmb_mph is not None:
        bm = b42["speed_kt"] * MPH
        nw = 1.0 if in_sector(b42.get("direction_deg"), 270, 345) else 0.0
        hs = 1.0 if in_sector(hdir, 130, 220) else 0.0
        c = EST_46042
        ests.append(c[0] + c[1] * bm * nw + c[2] * bm * (1 - nw) + c[3] * hmb_mph + c[4] * hs + c[5] * h + c[6] * h * h)
    if not ests:
        return None
    est = max(0.0, sum(ests) / len(ests))
    return {"mph": round(est, 1), "kt": round(est / MPH, 1), "sources": len(ests),
            "typical_error_mph": 3.5, "note": "Estimate from buoys + Half Moon Bay (2026 calibration)"}


# ---------------------------------------------------------------- calibrated chances (2026 replay vs iKitesurf Bluff, May–Aug)
# (good days, similar days) for each morning call. Small samples are shown to the user as "x of y days".
CHANCE_WFM1 = {"green": (2, 2), "orange": (12, 16), "red": (45, 104)}
CHANCE_WFM2 = {"green": (20, 20), "orange_13": (13, 14), "orange_10": (13, 17), "orange_lo": (4, 11),
               "red_lo": (4, 49), "red": (5, 11)}


# With satellite fog (coast cloud ≥ 70% at the morning check = "fog"), 2026 May–Aug
CHANCE_WFM2_FOG = {"green": (20, 20), "orange_strong_clear": (21, 24), "orange_strong_fog": (5, 7),
                   "orange_weak_clear": (3, 5), "orange_weak_fog": (1, 6), "red_clear": (3, 16), "red_fog": (6, 44)}


def wfm2_fog_key(status, est_kt, coast_cloud):
    fog = "_fog" if coast_cloud >= 0.7 else "_clear"
    if status == "green":
        return "green"
    if status == "orange":
        return ("orange_strong" if (est_kt or 0) >= 10 else "orange_weak") + fog
    return "red" + fog


def chance(table, key):
    g, n = table[key]
    pct = round(100 * g / n)
    pct = min(pct, 95) if n < 30 else pct                  # never claim certainty from a small sample
    return {"chance_pct": pct, "chance_basis": f"{g} of {n} similar 2026 mornings turned into a session"}


def wfm2_chance_key(status, est_kt):
    e = est_kt if est_kt is not None else 0
    if status == "green":
        return "green"
    if status == "orange":
        return "orange_13" if e >= 13 else "orange_10" if e >= 10 else "orange_lo"
    return "red_lo" if e < 6 else "red"


# ---------------------------------------------------------------- WWF-WFM-1 (original rules)
def wfm1(base, now_pt):
    sunset = sunset_pt(now_pt.date())
    return {
        "id": "WWF-WFM-1", "name": "WWF-WFM-1 Beta", "kind": "Original 3-stage rules",
        "status": base["status"], "headline": base["headline"],
        "summary": "Pressure gradient, inversion, inland heat and eddy rules from the original tracker.",
        "checks": base["checks"], "go_met": base["go_met"], "standby_met": base["standby_met"],
        "valid_until": sunset.isoformat(),
        "backtest_2026_may_aug": "9am call right 60% · go alerts 18/18 right · caught 31% of good days",
        **(chance(CHANCE_WFM1, base["status"]) if now_pt.hour < 11 else {}),
    }


# ---------------------------------------------------------------- WWF-WFM-2 (station model)
def wfm2(raw, base, now_pt):
    nws = raw.get("nws") or {}
    b12 = (raw.get("buoy") or [{}])[0] if raw.get("buoy") else {}
    b42 = (raw.get("buoy_46042") or [{}])[0] if raw.get("buoy_46042") else {}
    hmb = nws.get("KHAF") or {}
    hour = now_pt.hour + now_pt.minute / 60
    sunset = sunset_pt(now_pt.date())

    hmb_south = in_sector(hmb.get("direction_deg"), 130, 220) and (hmb.get("speed_kt") or 0) >= 4
    b42_south = in_sector(b42.get("direction_deg"), 130, 220) and (b42.get("speed_kt") or 0) >= 4
    eddy = hmb_south or b42_south
    buoy_nw = (b12.get("speed_kt") or 0) >= 8 and in_sector(b12.get("direction_deg"), 260, 335)
    est = bluff_estimate(b12, b42, hmb, now_pt)
    est_go = est is not None and est["mph"] >= GO_MPH
    est_building = est is not None and est["mph"] >= GO_MPH - 3

    checks = [
        chk("hmb_south", "Half Moon Bay not southerly", None if hmb.get("direction_deg") is None else not hmb_south,
            f"KHAF {f1(hmb.get('speed_kt'))} kt @ {hmb.get('direction_deg', '—')}° (southerly = eddy: 0 of 41 such days were good)"),
        chk("b42_south", "Monterey Bay buoy not southerly", None if b42.get("direction_deg") is None else not b42_south,
            f"46042 {f1(b42.get('speed_kt'))} kt @ {b42.get('direction_deg', '—')}°"),
        chk("buoy_nw", "Buoy 46012 ≥ 8 kt NW", None if b12.get("speed_kt") is None else buoy_nw,
            f"{f1(b12.get('speed_kt'))} kt @ {b12.get('direction_deg', '—')}° (9am rule: right 83% of 2026 days)"),
        chk("estimate", "Estimated Bluff ≥ 14.5 kt", None if est is None else est_go,
            "—" if est is None else f"≈ {est['kt']} kt ({est['mph']} mph) ± ~3 kt"),
    ]
    morning = hour < 11
    after_sunset = now_pt >= sunset
    if eddy:
        status, headline = "red", "Eddy: southerly at " + ("Half Moon Bay" if hmb_south else "Monterey Bay")
    elif after_sunset:
        status, headline = "red", "After sunset: see WWF-NDF-1 for tomorrow"
    elif morning:
        status, headline = ("orange", "Load the car: wind likely later") if buoy_nw else ("red", "Probably not today")
        if est_go:
            status, headline = "green", "Wind is good: get out there"
    else:                                   # after the morning call: live status, not a prediction
        if est_go:
            status, headline = "green", "Wind is good: get out there"
        elif est_building:
            status, headline = "orange", "Building: be ready"
        else:
            status, headline = "red", "Red light: not enough wind"
    coast = (raw.get("fog_now") or {}).get("coast")
    checks.append(chk("fog", "Coast clear of fog (satellite)", None if coast is None else coast < 0.7,
                      "—" if coast is None else f"{int(coast * 100)}% cloud Año Nuevo–Waddell (clear by 10am: 67% of days good; never cleared: 13%)"))
    if morning and not eddy and coast is not None:
        extra = chance(CHANCE_WFM2_FOG, wfm2_fog_key(status, est and est["kt"], coast))
        extra["chance_basis"] += " (with satellite fog)"
    elif morning and not eddy:
        extra = chance(CHANCE_WFM2, wfm2_chance_key(status, est and est["kt"]))
    else:
        extra = chance(CHANCE_WFM2, "red_lo") if morning else {}
    # the morning headline follows the calibrated chance, so words and numbers never disagree
    if morning and not eddy and status != "green" and extra.get("chance_pct") is not None:
        p = extra["chance_pct"]
        foggy = coast is not None and coast >= 0.7
        if p >= 65:
            status, headline = "orange", "Load the car: wind likely later"
        elif p >= 40:
            status, headline = "orange", "Maybe: stay posted" + (" (waiting on the fog)" if foggy else "")
        else:
            status, headline = "red", "Probably not today" + (": coast fogged in" if foggy else "")
    return {
        **extra,
        "id": "WWF-WFM-2", "name": "WWF-WFM-2 Beta", "kind": "Station model (buoys + Half Moon Bay)",
        "status": status, "headline": headline,
        "summary": ("Morning: buoy 46012 ≥ 8 kt NW with no southerly at Half Moon Bay → likely on. "
                    "Day: estimated Bluff wind from buoys + Half Moon Bay ≥ 14.5 kt → go."),
        "checks": checks, "go_met": status == "green" and not after_sunset,
        "bluff_estimate": est, "eddy": eddy, "go_window_end": sunset.isoformat(),
        "backtest_2026_may_aug": "9am rule right 83% · caught 83% of good days (tuned on 2026; confirm next season)",
    }


# ---------------------------------------------------------------- WWF-NDF-1 (next-day forecast)
MONTH_BASE = {3: 0.35, 4: 0.40, 5: 0.57, 6: 0.43, 7: 0.55, 8: 0.39, 9: 0.35}   # 2026 Bluff good-day rate
P_AFTER_GOOD, P_AFTER_BAD = 0.75, 0.23                                       # 2026 May–Aug persistence


def ndf1(raw, base, now_pt, today_good):
    """Tomorrow's chance of a good session, from tonight's forecast + persistence. Shown after sunset."""
    tomorrow = (now_pt + timedelta(days=1 if now_pt.hour >= 12 else 0)).date()
    fc = raw.get("forecast") or {}
    hours = fc.get("hours") or [] if fc.get("date") == str(tomorrow) else []
    month_p = MONTH_BASE.get(tomorrow.month, 0.3)
    prior = P_AFTER_GOOD if today_good else (P_AFTER_BAD if today_good is False else month_p)
    nw_hours = [h for h in hours if h.get("wind_kt") is not None and in_sector(h.get("direction_deg"), 270, 340)]
    peak = max((h["wind_kt"] for h in nw_hours), default=None)
    first_strong = next((h["hour"] for h in nw_hours if h["wind_kt"] >= 10), None)
    # forecast adjustment (heuristic until calibrated against archived forecasts; models under-read the Bluff)
    if not hours:
        adj, why = 0.0, "no forecast for tomorrow yet"
    elif peak is None:
        adj, why = -0.25, "forecast shows no NW wind"
    elif peak >= 12:
        adj, why = +0.20, f"forecast NW peak {peak:.0f} kt"
    elif peak >= 8:
        adj, why = +0.05, f"forecast NW peak {peak:.0f} kt (models usually read low here)"
    else:
        adj, why = -0.15, f"forecast NW peak only {peak:.0f} kt"
    p = min(0.95, max(0.05, 0.5 * prior + 0.5 * month_p + adj))
    pct = round(p * 100 / 5) * 5
    status = "green" if pct >= 65 else "orange" if pct >= 40 else "red"
    expected_kt = None if peak is None else round(peak + 4)                       # Bluff ≈ forecast + ~4 kt on NW days
    fog_clear = None if first_strong is None else f"{max(first_strong - 1, 10)}:00–{first_strong}:00"
    return {
        "id": "WWF-NDF-1", "name": "WWF-NDF-1 Beta", "kind": "Next-day forecast (evening)",
        "status": status, "headline": f"Tomorrow: {pct}% chance",
        "forecast_date": str(tomorrow), "chance_pct": pct,
        "expected_peak_kt": expected_kt, "expected_start": None if first_strong is None else f"{first_strong}:00",
        "fog_clear_estimate": fog_clear,
        "summary": (f"{pct}% chance of ≥ 14.5 kt at the Bluff tomorrow"
                    + (f", peaking near {expected_kt} kt" if expected_kt else "")
                    + (f", wind likely from about {first_strong}:00" if first_strong else "")
                    + ". Check back after 9:00 AM for the morning model (WWF-WFM-2), which is much more accurate."),
        "checks": [
            chk("persistence", "Today's session", None if today_good is None else today_good,
                "good today → 75% next day; bad today → 23% (2026)" if today_good is not None else "today's outcome unknown"),
            chk("season", "Season base rate", month_p >= 0.45, f"{int(month_p * 100)}% of {tomorrow:%B} days were good in 2026"),
            chk("forecast", "Forecast wind", None if not hours else adj > 0, why),
        ],
        "check_back": "9:00 AM",
        "calibration": "Heuristic: persistence + season are calibrated on 2026; forecast weighting not yet backtested.",
    }


def day_phase(now_pt):
    """tomorrow: sunset → 7am (next-day forecast) · morning: 7–11am (prediction) · today: 11am → sunset (live)."""
    sunset = sunset_pt(now_pt.date())
    if now_pt >= sunset or now_pt.hour < 7:
        return "tomorrow"
    return "morning" if now_pt.hour < 11 else "today"


def default_model(now_pt):
    return "WWF-NDF-1" if day_phase(now_pt) == "tomorrow" else "WWF-WFM-2"
