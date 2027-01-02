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
from . import accuracy
from . import figures as FG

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


_BUOY_RULE = FG.buoy_rule()          # generated; was a figure typed from the 2026 season alone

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
# ---------------------------------------------------------------- winter (off-season) mode
# Nov 1 – Feb 21, same switch as WFM-1. Post-frontal clearing wind, not thermal draw.
# Thresholds come from rider knowledge + WFM-1 winter rules; NOT yet tested against winter Bluff data.
WIN_DIR = (285, 335)          # WNW–NW sweet spot; past ~335° is gusty/side-offshore at Waddell (Gazos better)
WIN_GO_KT, WIN_BUILD_KT = 17, 12
WIN_GUST_SPREAD = 9           # gust − average, kt
WIN_REBOUND_MB = 1.5          # pressure rise over 3 h after the front
REBOUND_DIR = (270, 345)      # rising pressure only counts with buoy wind from W–NNW: 5 winters, 9am "Maybe" with
                              # buoy N–E (offshore) 1 of 42 good, S–W 0 of 39, W–NNW 36 of 98 (2026-12-07)
SW_DIR = (200, 240)           # SSW–SW: frontal wind, side-onshore at Waddell — rideable for experts only
SW_GO_KT = 17
EXPERTS_ONLY = ("Experts only: frontal SSW/SW wind. Expect rain squalls, big lulls and violent gusts, fast direction "
                "shifts, heavy disorganised surf and cold water. If the wind shuts off you're self-rescuing in big surf. "
                "Inside Monterey Bay (Seabright / Twin Lakes / Rio Del Mar) is the safer south-wind call.")
UNTESTED = "Winter mode: rules from rider knowledge, not yet tested against winter Bluff data"


def _buoy(raw):
    for key, bid in (("buoy", "46012"), ("buoy_46026", "46026")):
        rows = raw.get(key) or []
        if rows and rows[0].get("speed_kt") is not None:
            return bid, rows[0]
    return None, {}


ALERT_QUIET_UNTIL = 6       # alerts only: no notification before this hour. The CALL itself has no clock --
# early wind is the strongest signal there is (rideable at the Bluff 7-9am -> good day on all 73 such days, 2021-26).


def wfm2_winter(raw, now_pt):
    nws = raw.get("nws") or {}
    hmb, sfo = nws.get("KHAF") or {}, nws.get("KSFO") or {}
    b42 = (raw.get("buoy_46042") or [{}])[0] if raw.get("buoy_46042") else {}
    bid, b = _buoy(raw)
    spd, d, gust = b.get("speed_kt"), b.get("direction_deg"), b.get("gust_kt")
    spread = None if spd is None or gust is None else round(gust - spd, 1)
    sunset = sunset_pt(now_pt.date())
    nw = in_sector(d, *WIN_DIR)
    too_north = d is not None and (d > WIN_DIR[1] or d < 20)
    south = (in_sector(d, 130, 220) and (spd or 0) >= 8) or (in_sector(hmb.get("direction_deg"), 130, 220) and (hmb.get("speed_kt") or 0) >= 8)
    eddy = in_sector(b42.get("direction_deg"), 130, 220) and (b42.get("speed_kt") or 0) >= 4 and not south
    rebound = sfo.get("pressure_change_3h")
    # One buoy can read inside the NW sector while the wind is already too north at the beach:
    # Dec 1 2026 was buoy 330 deg, Half Moon Bay 340, Monterey 350 -- a false green. Require a second
    # station to agree before going green. This only ever downgrades green to yellow, never to red.
    seen = [x for x in (d, hmb.get("direction_deg"), b42.get("direction_deg")) if x is not None]
    nw_votes = sum(in_sector(x, *WIN_DIR) for x in seen)
    consensus = len(seen) < 2 or nw_votes >= 2
    gust_ok = None if spread is None else spread <= WIN_GUST_SPREAD
    checks = [
        chk("w_front", "Front has cleared (no southerly)", None if d is None else not south,
            f"buoy {bid or '—'} {f1(spd)} kt @ {d if d is not None else '—'}° · Half Moon Bay {f1(hmb.get('speed_kt'))} kt @ {hmb.get('direction_deg', '—')}°"),
        chk("w_dir", f"Direction {WIN_DIR[0]}–{WIN_DIR[1]}° (WNW–NW)", None if d is None else nw,
            "—" if d is None else (f"{d}° — too north for Waddell: gusty, side-offshore; Gazos is usually cleaner" if too_north else f"{d}°")),
        chk("w_speed", f"Buoy ≥ {WIN_GO_KT} kt", None if spd is None else spd >= WIN_GO_KT, f"{f1(spd)} kt"),
        chk("w_gust", f"Gusts ≤ {WIN_GUST_SPREAD} kt over average", gust_ok, "—" if spread is None else f"gust {f1(gust)} kt, spread {spread} kt"),
        chk("w_rebound", f"Pressure rising ≥ {WIN_REBOUND_MB} mb / 3 h (SFO)", None if rebound is None else rebound >= WIN_REBOUND_MB,
            "—" if rebound is None else f"{rebound:+.1f} mb in 3 h"),
        chk("w_cons", "A second station agrees it's NW", None if len(seen) < 2 else consensus,
            " · ".join(f"{n} {x if x is not None else '—'}°" for n, x in
                       (("buoy", d), ("Half Moon Bay", hmb.get("direction_deg")), ("Monterey", b42.get("direction_deg"))))),
        chk("w_eddy", "Monterey Bay not southerly", None if b42.get("direction_deg") is None else not eddy,
            f"46042 {f1(b42.get('speed_kt'))} kt @ {b42.get('direction_deg', '—')}°"),
    ]
    reason = None
    if now_pt >= sunset:
        status, headline = "red", "After sunset: see tomorrow's forecast"
    elif spd is None:
        status, headline = "orange", "No buoy reading: can't call it"
    elif in_sector(d, *SW_DIR) and spd >= SW_GO_KT:
        status, headline = "orange", "Experts only: SSW/SW frontal wind at Waddell"
        reason = EXPERTS_ONLY
    elif south and (spd or 0) >= WIN_BUILD_KT:
        status, headline = "red", "Southerly: Waddell's off. Try inside Monterey Bay (Seabright / Twin Lakes / Rio Del Mar)"
        reason = "Pre-frontal south wind. Watch for the snap to WNW/NW with pressure rising: that's the clearing wind arriving at Waddell."
    elif south:
        status, headline = "red", "Front hasn't cleared: wind still southerly"
        reason = "Watch for the snap to WNW/NW with pressure rising: that's the clearing wind arriving."
    elif too_north and spd >= WIN_BUILD_KT:
        status, headline = "red", "Too north for Waddell: try Gazos"
        reason = f"Turns green if it backs to {WIN_DIR[1]}° or less while holding {WIN_GO_KT}+ kt."
    elif nw and spd >= WIN_GO_KT and gust_ok is not False and not eddy and consensus:
        status, headline = "green", "Clearing wind is on: get out there"
    elif nw and spd >= WIN_GO_KT and gust_ok is not False and not eddy:
        status, headline = "orange", "Only the buoy says NW: the other stations read further north"
        reason = ("Turns green when Half Moon Bay or Monterey also back into "
                  f"{WIN_DIR[0]}-{WIN_DIR[1]}°. One buoy inside the sector has called false greens "
                  "on days the beach was too north and gusty.")
    elif nw and spd >= WIN_GO_KT:
        status, headline = "orange", "Strong but very gusty" if gust_ok is False else "Strong NW, eddy in the bay"
        reason = "Turns green if the gusts settle (spread under 9 kt)." if gust_ok is False else "Turns green if Monterey Bay swings back NW."
    elif (nw and spd >= WIN_BUILD_KT) or (rebound is not None and rebound >= WIN_REBOUND_MB and in_sector(d, *REBOUND_DIR)):
        status, headline = "orange", "Maybe: clearing wind filling in"
        reason = f"Turns green if buoy {bid} reaches {WIN_GO_KT} kt from {WIN_DIR[0]}–{WIN_DIR[1]}°. Check back in an hour."
    elif rebound is not None and rebound >= WIN_REBOUND_MB:
        status, headline = "red", "Pressure rising, but wind from the wrong direction"
        reason = f"Clearing wind comes from the W–NNW. Buoy {bid} reads {d}°; check back if it swings to {REBOUND_DIR[0]}–{REBOUND_DIR[1]}°."
    else:
        status, headline = "red", "Not enough wind"
    return {
        "id": "WWF-WFM-2", "name": "WWF-WFM-2 Beta", "kind": "Winter mode: post-frontal clearing",
        "mode": "winter", "untested": UNTESTED,
        "status": status, "headline": headline, "if_condition": reason,
        "summary": (f"Winter: green when the front has cleared and buoy {bid or '46012'} holds {WIN_GO_KT}+ kt from "
                    f"{WIN_DIR[0]}–{WIN_DIR[1]}° without big gusts. Past {WIN_DIR[1]}° is too north for Waddell."),
        "checks": checks, "go_met": status == "green", "bluff_estimate": None, "eddy": eddy,
        "go_window_end": sunset.isoformat(),
    }


from waddell import zones as Z


def wfm2(raw, base, now_pt, winter=False):
    if winter:
        return wfm2_winter(raw, now_pt)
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
            f"KHAF {f1(hmb.get('speed_kt'))} kt @ {hmb.get('direction_deg', '—')}° (9am southerly: 14% of such days good, 2021–26)"),
        chk("b42_south", "Monterey Bay buoy not southerly", None if b42.get("direction_deg") is None else not b42_south,
            f"46042 {f1(b42.get('speed_kt'))} kt @ {b42.get('direction_deg', '—')}°"),
        chk("buoy_nw", "Buoy 46012 ≥ 8 kt NW", None if b12.get("speed_kt") is None else buoy_nw,
            f"{f1(b12.get('speed_kt'))} kt @ {b12.get('direction_deg', '—')}°"
            + (f" ({_BUOY_RULE})" if _BUOY_RULE else "")),
        chk("estimate", "Estimated Bluff ≥ 14.5 kt", None if est is None else est_go,
            "—" if est is None else f"≈ {est['kt']} kt ({est['mph']} mph) ± ~3 kt"),
    ]
    morning = hour < 12.5                     # outlook until the 12:30 midday call (rideable typically starts ~11:30)
    after_sunset = now_pt >= sunset
    # Monterey Bay buoy southerly: 1 of 67 such days good (2021–26) → red.
    # Half Moon Bay southerly alone: 14% good (37 of 258) → yellow, so good days aren't written off.
    soft_eddy = hmb_south and not b42_south
    if b42_south:
        status, headline = "red", "Eddy: southerly at Monterey Bay"
    elif soft_eddy and not after_sunset:
        status, headline = "orange", "Eddy risk: southerly at Half Moon Bay"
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
    if soft_eddy and not after_sunset:
        extra = {**extra, "if_condition": ("Could go either way: 14% of days with a southerly at Half Moon Bay still turned on "
                 "(2021–26). If Half Moon Bay swings back to NW before about 1pm, chances rise to ~40%; the Bluff usually "
                 "turns on about 2 hours after that.")}
        if morning:
            extra.update(chance_pct=14, chance_basis="37 of 258 Apr–Sep 2021–26 days with a 9am southerly at Half Moon Bay turned into a session")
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
    # Before the 9:15 call there is no trained forecast yet, and the station rules alone said "Probably not
    # today" on 57% of the days the model later called green. Hold the hard red until then; the Monterey
    # southerly eddy red stays (1 of 67 such days was good, 2021-26).
    if hour < 9.25 and status == "red" and not b42_south and not after_sunset:
        status, headline = "orange", "Not called yet: first call at 9:00"
    # zones, named calls and window outlook
    zn = Z.zone(est["mph"]) if est else None
    call, next_call = Z.current_call(now_pt)
    call_id = call["id"] if call else "morning"
    p_good = extra.get("chance_pct") / 100 if morning and extra.get("chance_pct") is not None else None
    now_zone = "none" if (eddy or not zn) else zn["zone"]      # an eddy counts as calm for the outlook
    outlook = [] if after_sunset else Z.window_outlook(call_id, now_zone, hour, p_good)
    nxt = f"next call {next_call['time']}" if next_call and not after_sunset else None
    note = None
    if status == "green" and zn and zn["zone"] != "none":
        headline = f"{zn['label']}: ~{zn['avg_mph']} mph ({zn['lull_mph']}–{zn['gust_mph']}) · {zn['kite']['text']}"
        if zn["lully"]:
            headline += " · lully"
    elif morning and not after_sunset and not eddy:
        note = ("Not called yet: conditions are still developing. "
                + (f"Check back for the {next_call['label'].lower()} at {next_call['time']}" if next_call else "Check back later")
                + ", or get a notification when the call is made.")
    elif not after_sunset and nxt:
        note = f"Updates every 15 min until sunset; {nxt}. Waddell can change fast."
    return {
        **extra,
        "id": "WWF-WFM-2", "name": "WWF-WFM-2 Beta", "kind": "Station model (buoys + Half Moon Bay)",
        "status": status, "headline": headline,
        "zone_now": zn, "call": call, "next_call": next_call, "outlook": outlook, "call_note": note,
        "summary": ("Morning: buoy 46012 ≥ 8 kt NW with no southerly at Half Moon Bay → likely on. "
                    "Day: estimated Bluff wind from buoys + Half Moon Bay ≥ 14.5 kt → go."),
        "checks": checks, "go_met": status == "green" and not after_sunset,
        "bluff_estimate": est, "eddy": eddy, "go_window_end": sunset.isoformat(),
        "accuracy": accuracy.line("station_rules", now_pt, eddy=bool(eddy)),
    }


# ---------------------------------------------------------------- WWF-NDF-1 (next-day forecast)
# Generated from all six corrected seasons (training/check_figures.py). These were typed from the
# 2026 season alone and were still driving the chance a season later: 2026 read June at 43% and July
# at 55%, six seasons read them at 51% and 49%. The fallbacks are the six-season averages, used only
# if check_figures.json is missing.
MONTH_BASE = {m: (FG.month_good_rate(m) or d) for m, d in
              {3: 0.49, 4: 0.55, 5: 0.61, 6: 0.51, 7: 0.49, 8: 0.50, 9: 0.32}.items()}
_PG, _PB = FG.persistence()
P_AFTER_GOOD, P_AFTER_BAD = _PG or 0.70, _PB or 0.30


def forecast_for(raw, day):
    """The forecast for exactly `day`, from whichever days were fetched.

    Before 2026-12-20 this read `raw["forecast"]` alone, which `fetch_raw` pinned to TODAY until
    sunset -- so from noon, when NDF-1 starts asking about tomorrow, the dates never matched and
    it reported "no forecast yet" for about five hours every day. `raw["forecasts"]` now carries
    both days; the single-day key is still honoured so the backtest and older callers work.
    """
    d = str(day)
    by_day = raw.get("forecasts") or {}
    fc = by_day.get(d)
    if fc and (fc.get("hours") or []):
        return fc
    one = raw.get("forecast") or {}
    return one if one.get("date") == d else {}


def ndf1_target(now_pt):
    """The day NDF-1 forecasts: ALWAYS tomorrow.

    Until 2026-12-21 this was `+1 day only from noon`, so before noon NDF-1 answered about TODAY
    -- duplicating the 9am call with a weaker heuristic instead of saying anything about the next
    day. Harmless while a rider had to pick NDF-1 by hand; not harmless behind a Tomorrow view,
    which would show today's answer under a Tomorrow heading for five hours each morning.

    The forecast is there for it: both days are fetched (`forecast.fetch_forecast_days`) from the
    moment each model run lands. The *chance* is weaker before sunset, because NDF-1's persistence
    input is yesterday's outcome until today's is known (`monitor.main`) -- so a morning answer is
    honest about the forecast and thin on persistence, which is what "still shows what it knows"
    means. It is not a reason to answer about the wrong day.
    """
    return (now_pt + timedelta(days=1)).date()


def _day_label(target, now_pt):
    """What to call the day being forecast. It is not always tomorrow: before noon NDF-1 targets
    TODAY (the next session is today), and until 2026-12-20 it still said "Tomorrow" about it."""
    return "Tomorrow" if target > now_pt.date() else "Today"


def ndf1_winter(raw, now_pt):
    tomorrow = ndf1_target(now_pt)
    lbl = _day_label(tomorrow, now_pt)
    fc = forecast_for(raw, tomorrow)
    hours = fc.get("hours") or []
    day = [h for h in hours if 10 <= (h.get("hour") or 0) <= 17 and h.get("wind_kt") is not None]
    nw = [h for h in day if in_sector(h.get("direction_deg"), *WIN_DIR)]
    north = [h for h in day if h.get("direction_deg") is not None and (h["direction_deg"] > WIN_DIR[1] or h["direction_deg"] < 20)]
    south = [h for h in day if in_sector(h.get("direction_deg"), 130, SW_DIR[1])]
    peak_nw = max((h["wind_kt"] for h in nw), default=None)
    peak_n = max((h["wind_kt"] for h in north), default=None)
    reason = None
    if not day:
        status, headline, why = "orange", f"{lbl}: no forecast yet", f"no forecast for {lbl.lower()} yet"
    elif peak_nw is not None and peak_nw >= WIN_BUILD_KT:
        status, headline = "orange", f"{lbl}: possible clearing session"
        why = f"forecast NW peak {peak_nw:.0f} kt"
        reason = (f"Turns green in the morning if the front has cleared and the buoy holds {WIN_GO_KT}+ kt from "
                  f"{WIN_DIR[0]}–{WIN_DIR[1]}°. Check back after 9:00 AM.")
    elif peak_n is not None and peak_n >= WIN_BUILD_KT:
        status, headline = "red", f"{lbl}: too north for Waddell (Gazos?)"
        why = f"forecast N/NNW peak {peak_n:.0f} kt"
    elif south and len(south) >= len(day) / 2:
        peak_s = max(h["wind_kt"] for h in south)
        sw = [h for h in day if in_sector(h.get("direction_deg"), *SW_DIR) and h["wind_kt"] >= SW_GO_KT]
        if sw:
            status, headline = "orange", f"{lbl}: experts only (SSW/SW frontal wind)"
            why = f"forecast SSW/SW up to {max(h['wind_kt'] for h in sw):.0f} kt. " + EXPERTS_ONLY
            reason = EXPERTS_ONLY
        elif peak_s >= WIN_BUILD_KT:
            status, headline = "red", f"{lbl}: southerly, try inside Monterey Bay"
            why = f"forecast S/SW peak {peak_s:.0f} kt: Seabright / Twin Lakes / Rio Del Mar work on south wind, Waddell doesn't"
        else:
            status, headline, why = "red", f"{lbl}: front still coming through", "forecast southerly most of the day"
    else:
        status, headline, why = "red", f"{lbl}: probably not", "forecast shows no strong NW wind"
    return {
        "id": "WWF-NDF-1", "name": "WWF-NDF-1 Beta", "kind": "Next-day forecast (evening), winter mode",
        "mode": "winter", "untested": UNTESTED,
        "status": status, "headline": headline, "if_condition": reason, "forecast_date": str(tomorrow),
        "summary": f"Winter forecast for tomorrow: {why}. Clearing winds are hard to time a day out; the morning call settles it.",
        "checks": [chk("w_fc", "Forecast WNW–NW ≥ 12 kt", None if not day else (peak_nw or 0) >= WIN_BUILD_KT, why)],
        "check_back": "9:00 AM",
    }


def ndf1(raw, base, now_pt, today_good, winter=False):
    """Tomorrow's chance of a good session, from tonight's forecast + persistence. Shown after sunset."""
    if winter:
        return ndf1_winter(raw, now_pt)
    tomorrow = ndf1_target(now_pt)
    lbl = _day_label(tomorrow, now_pt)
    fc = forecast_for(raw, tomorrow)
    hours = fc.get("hours") or []
    month_p = MONTH_BASE.get(tomorrow.month, 0.3)
    prior = P_AFTER_GOOD if today_good else (P_AFTER_BAD if today_good is False else month_p)
    nw_hours = [h for h in hours if h.get("wind_kt") is not None and in_sector(h.get("direction_deg"), 270, 340)]
    peak = max((h["wind_kt"] for h in nw_hours), default=None)
    first_strong = next((h["hour"] for h in nw_hours if h["wind_kt"] >= 10), None)
    # forecast adjustment (heuristic until calibrated against archived forecasts; models under-read the Bluff)
    if not hours:
        adj, why = 0.0, f"no forecast for {lbl.lower()} yet"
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
        "status": status, "headline": f"{lbl}: {pct}% chance",
        "forecast_date": str(tomorrow), "chance_pct": pct,
        "needs_hourly_forecast": True,      # without it this chance is persistence + season only
        "expected_peak_kt": expected_kt, "expected_start": None if first_strong is None else f"{first_strong}:00",
        "fog_clear_estimate": fog_clear,
        "summary": (f"{pct}% chance of ≥ 14.5 kt at the Bluff {lbl.lower()}"
                    + (f", peaking near {expected_kt} kt" if expected_kt else "")
                    + (f", wind likely from about {first_strong}:00" if first_strong else "")
                    + ". Check back after 9:00 AM for the morning model (WWF-WFM-2), which is much more accurate."),
        "checks": [
            # Before sunset today's outcome is unknown and monitor.py hands over YESTERDAY's. It still
            # helps (2 days back: 58% good after good, 39% after bad), but it must be named as such.
            chk("persistence", "Today's session" if now_pt >= sunset_pt(now_pt.date()) else "Yesterday's session (today's not known yet)",
                None if today_good is None else today_good,
                (FG.persistence_sentence() or f"good today → {P_AFTER_GOOD * 100:.0f}% next day")
                if today_good is not None else "outcome unknown"),
            chk("season", "Season base rate", month_p >= 0.45,
                FG.month_sentence(tomorrow.month) or f"{int(month_p * 100)}% of {tomorrow:%B} days were good"),
            chk("forecast", "Forecast wind", None if not hours else adj > 0, why),
        ],
        "check_back": "9:00 AM",
        "windows": Z.forecast_windows(hours) if hours else [],
        "calibration": "Heuristic: persistence and season are measured over six seasons of Bluff data; forecast weighting not yet backtested.",
    }


def day_phase(now_pt):
    """tomorrow: sunset → midnight (next-day forecast) · morning: midnight–11am (today's prediction) · today: 11am →
    sunset (live). Until 2026-12-22 "tomorrow" ran to 7am, so the notes described the day after the one coming."""
    if now_pt >= sunset_pt(now_pt.date()):
        return "tomorrow"
    return "morning" if now_pt.hour < 11 else "today"


def default_model(now_pt):
    """NDF-1 leads from sunset to midnight only.

    Until 2026-12-22 day_phase was "tomorrow" through to 7am, which was fine while NDF-1 targeted
    the upcoming session. Since 2026-12-21 it always targets tomorrow, so after midnight it is
    describing the day AFTER the one a rider is waking up for. From midnight the upcoming session
    is today, and today's model leads.
    """
    return "WWF-NDF-1" if now_pt >= sunset_pt(now_pt.date()) else "WWF-WFM-2"


# ---------------------------------------------------------------- WWF-NDF-2 (trained evening model)
def ndf2_card(res, now_pt):
    """Rider-facing card for WWF-NDF-2, from waddell.ndf2.run()'s result. None if it has no call.

    Approved by the user 2026-12-22 to lead the evening call in place of NDF-1's hand-set formula.
    NDF-1 is NOT removed -- it keeps its own card and keeps logging, so the two can be compared on
    live evenings through the beta season.

    Every figure in the summary comes from the bundle's held-out test block, never typed. The one
    number deliberately absent is a peak-speed estimate: NDF-1 prints `forecast + 4 kt`, which was
    never backtested, and NDF-2 was trained to answer "good day or not", not "how windy".
    """
    if not res or not (m := res.get("model")) or not m.get("status"):
        return None
    from . import ndf2 as N2
    target = datetime.fromisoformat(res["date"]).date()
    lbl = _day_label(target, now_pt)
    fig = N2.test_figures(m.get("variant")) or {}
    pct = m["chance"]
    n_missing = len(m.get("missing") or [])
    checks = [
        chk("forecast", "Day-before forecast run", True,
            f"00Z HRRR for {target:%b %-d}, 13:00–16:00 PT, {res['features_present']} of "
            f"{res['features_total']} inputs present"),
        chk("model", "Trained on six seasons", True,
            f"{res.get('hrrr_run', 'run')} · greens right {fig.get('green_right', 0) * 100:.0f}%, "
            f"{fig.get('red_miss', 0) * 100:.0f}% of good days called red, held out"),
    ]
    if n_missing:
        # Surfaced, never hidden. Whether a partial grid is trustworthy is unmeasured
        # (work-queue item 10b), so this states the gap rather than judging it.
        checks.append(chk("inputs", "Missing inputs", None,
                          f"{n_missing} of {res['features_total']} forecast inputs absent"))
    return {
        "id": "WWF-NDF-2", "name": "WWF-NDF-2 Beta", "kind": "Next-day forecast (evening), trained",
        "status": m["status"], "headline": f"{lbl}: {pct}% chance",
        "forecast_date": res["date"], "chance_pct": pct,
        # The page asks the CARD what it depends on rather than checking its id, so a view never
        # has to know which evening models exist. NDF-2 reads the 00Z HRRR run, not the NWS hourly
        # feed, so a missing hourly chart costs the graph and not the call.
        "needs_hourly_forecast": False,
        "summary": (f"{pct}% chance of ≥ 14.5 kt at the Bluff {lbl.lower()}, from the forecast run "
                    f"published this afternoon. Trained on six seasons; the morning model "
                    f"(WWF-WFM-2) is still the more accurate call after 9:00 AM."),
        "checks": checks,
        "check_back": "9:00 AM",
        "windows": [],
        "chance_basis": "trained model (6 summers), chance checked against real outcomes",
        "calibration": (f"Held out, each season predicted from the other five: greens right "
                        f"{fig.get('green_right', 0) * 100:.1f}%, {fig.get('red_miss', 0) * 100:.1f}% "
                        f"of good days called red, {fig.get('decided', 0) * 100:.0f}% of evenings "
                        f"decided. Cutoffs target " + ("5% / 95%." if m.get("variant") == "six" else "6% / 94%, the same policy as the 9am call.")),
    }
