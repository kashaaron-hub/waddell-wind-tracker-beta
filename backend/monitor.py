"""Cron entry point (GitHub Actions, every 15 min).

1. Builds status JSON → public/status.json (read by the web app / iOS app).
2. Sends the original 3-stage Telegram alerts, once each per day:
     Stage 1  Standby    8–11am, spring/summer, when standby rules pass
     Stage 2  Go time    11am–7pm, when go rules pass
     Stage 2b Downgrade  from 11:30am, if Stage 1 fired but Stage 2 hasn't
   State persists in public/state.json on the `status` branch (the old local file was wiped every run).
   Hours are real Pacific time incl. daylight saving (the old `utc - 8` was an hour off all season).
"""
import json
import os
from datetime import datetime, timezone

import requests

from waddell import config as C
from waddell import models as M
from waddell.engine import PT, build_status
from waddell import summaries as NOTES

ALERT_MODEL = os.environ.get("ALERT_MODEL", "WWF-WFM-2")   # which model sends Telegram alerts

OUT_DIR = os.environ.get("OUT_DIR", "public")
STATUS_FILE = os.path.join(OUT_DIR, "status.json")
STATE_FILE = os.path.join(OUT_DIR, "state.json")


def load_state(today):
    prev = {}
    try:
        with open(STATE_FILE) as f:
            prev = json.load(f)
        if prev.get("date") == today:
            return prev
    except (OSError, ValueError):
        pass
    # new day: carry yesterday's outcome forward for the next-day model
    return {"date": today, "stage1_fired": False, "stage2_fired": False, "stage2b_fired": False,
            "wfm2_green_runs": 0, "today_good": None,
            "yesterday_good": prev.get("today_good", prev.get("yesterday_good")),
            "prev_ndf": prev.get("ndf_tonight"),           # last night's forecast for (new) today
            "last_review": prev.get("review") or prev.get("last_review"),
            "log": [], "morning_status": None, "morning_headline": None}


def telegram(text):
    if not (C.TELEGRAM_BOT_TOKEN and C.TELEGRAM_CHAT_ID):
        print("Telegram not configured; would send:\n" + text)
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{C.TELEGRAM_BOT_TOKEN}/sendMessage",
                          json={"chat_id": C.TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=10)
        return r.status_code == 200
    except Exception as e:
        print(f"Telegram failed: {type(e).__name__}")
        return False


def alerts_due(s, state, now_pt):
    """Pure: which alert (if any) to send now. Returns (state_key, message) or None."""
    if ALERT_MODEL == "WWF-WFM-2" and "models" in s:
        return alerts_wfm2(s, state, now_pt)
    h, m = now_pt.hour, now_pt.minute
    g, b = s["gradient"], s["buoy"]
    if h in C.STAGE1_HOURS and s["standby_met"] and not state["stage1_fired"]:
        return "stage1_fired", (
            "🪙 *Waddell Standby Alert (Stage 1)*\n"
            f"Pressure preload is locked (+{g['delta_mb']} mb) and buoy flow has clocked NW ({b['speed_kt']} kts).\n"
            "Inversion profile is solid. Pack your gear, likely Go Time later!")
    in_go = h >= C.STAGE2_HOURS.start and now_pt < M.sunset_pt(now_pt.date())
    if in_go and s["go_met"] and not state["stage2_fired"]:
        return "stage2_fired", (
            "👍 *Waddell GO TIME! (Stage 2 Confirmed)*\n"
            f"*Wind*: {b['speed_kt']} kts @ {b['direction_deg']}° (gust {b['gust_kt']})\n"
            f"*SFO-SAC Gradient*: +{g['delta_mb']} mb\nLoad up and head out!")
    if ((h, m) >= C.STAGE2B_AT and in_go and state["stage1_fired"]
            and not state["stage2_fired"] and not state["stage2b_fired"]):
        return "stage2b_fired", (
            "👎 *Waddell Update (Stage 2b)*\n"
            f"Morning setup has stalled out ({s['headline']}). Hold off for now!")
    return None


def mph(kt):
    return "—" if kt is None else f"{round(kt * 1.15078)} mph"


def alerts_wfm2(s, state, now_pt):
    """WWF-WFM-2 alerts: morning 'likely on', confirmed go (2 runs in a row), and a stalled-morning update."""
    m = s["models"]["WWF-WFM-2"]; est = m.get("bluff_estimate") or {}
    h = now_pt.hour
    sunset = M.sunset_pt(now_pt.date())
    blowing = m.get("go_met", m["status"] == "green")      # a green FORECAST is not wind
    if m.get("engine"):                                     # a trained call is showing
        likely = m["status"] == "green" or (m["status"] == "orange" and (m.get("chance_pct") or 0) >= 65)
        if m["engine"] == "later" and m["status"] == "red" and state["stage1_fired"] and not blowing \
                and not state["stage2_fired"] and not state["stage2b_fired"]:
            return "stage2b_fired", f"👎 *Waddell update*: {m['headline']}. Hold off for now."
        if m["engine"] not in ("early", "last_night", "later", "winter") and h < 11 and likely and not blowing and not state["stage1_fired"]:
            return "stage1_fired", ("🪙 *Waddell: load the car* (WWF-WFM-2)\n"
                                    f"{m.get('chance_pct')}% chance of a session today: {m.get('chance_basis', '')}.\n"
                                    f"Bluff estimate now ≈ {mph(est.get('kt'))}. Watch for the go alert.")
        if not blowing:
            return None
    if 8 <= h < 11 and m["status"] == "orange" and (m.get("chance_pct") or 0) >= 65 and not state["stage1_fired"]:
        return "stage1_fired", ("🪙 *Waddell: load the car* (WWF-WFM-2)\n"
                                f"Buoy set up NW, no southerly at Half Moon Bay. Bluff estimate now ≈ {mph(est.get('kt'))}.\n"
                                f"{m.get('chance_pct')}% chance: {m.get('chance_basis', '')}. Watch for the go alert.")
    if blowing and M.ALERT_QUIET_UNTIL <= h and now_pt < sunset and state.get("wfm2_green_runs", 0) >= 2 and not state["stage2_fired"]:
        return "stage2_fired", ("👍 *Waddell: wind is good, get out there* (WWF-WFM-2)\n"
                                f"Bluff estimated ≈ {mph(est.get('kt'))} (± ~3) for 30+ min.\n"
                                f"Buoy {mph(s['buoy']['speed_kt'])} @ {s['buoy']['direction_deg']}°. Head out!")
    if (h, now_pt.minute) >= (12, 30) and state["stage1_fired"] and not state["stage2_fired"] and not state["stage2b_fired"] \
            and m["status"] == "red":
        return "stage2b_fired", f"👎 *Waddell update*: morning setup stalled ({m['headline']}). Hold off for now."
    return None


def simulated_season_alerts():
    """The alerts a typical in-season green day would send (load the car, then go), built by the real alert code."""
    from datetime import datetime
    day = datetime(2026, 6, 20, tzinfo=PT)
    est = {"kt": 17.4, "mph": 20.0}
    s_am = {"models": {"WWF-WFM-2": {"status": "orange", "chance_pct": 78, "headline": "Load the car",
            "chance_basis": "21 of 24 past mornings like this turned good", "bluff_estimate": est}},
            "buoy": {"speed_kt": 12.0, "direction_deg": 310}}
    s_pm = {"models": {"WWF-WFM-2": {"status": "green", "headline": "Normal: ~21 mph (16–26) · 10m", "bluff_estimate": est}},
            "buoy": {"speed_kt": 16.0, "direction_deg": 305}}
    fresh = {"stage1_fired": False, "stage2_fired": False, "stage2b_fired": False}
    out = [alerts_wfm2(s_am, dict(fresh), day.replace(hour=9, minute=30)),
           alerts_wfm2(s_pm, dict(fresh, stage1_fired=True, wfm2_green_runs=2), day.replace(hour=14))]
    return [m for _, m in filter(None, out)]


SIM_KEYS = ["wt_mry", "h_fc_nw_mean", "grad", "fog_coast_09", "sac_t", "h_grad_off_sal", "marine_layer_ft"]   # season profile


def winter_dir_check(s):
    """Background comparison (not used in calls): winter direction verdict by the current rule (46012 alone, 285–335°)
    and by the north-edge hybrid (46012 unless it reads 325–335°; then the circular mean of 46012 + Monterey Bay buoy
    + Half Moon Bay airport must also be 285–335°). See model-scoreboard.md."""
    import math
    b = (s.get("buoy") or {}).get("direction_deg")
    if b is None:
        return None
    st = {x.get("id"): x.get("direction_deg") for x in ((s.get("eddy") or {}).get("stations") or [])}
    dirs = [d for d in (b, st.get("46042"), st.get("KHAF")) if d is not None]
    avg = math.degrees(math.atan2(sum(math.sin(math.radians(d)) for d in dirs), sum(math.cos(math.radians(d)) for d in dirs))) % 360
    cur = 285 <= b <= 335
    hyb = (285 <= b < 325) or (325 <= b <= 335 and 285 <= avg <= 335)
    return {"buoy_dir": b, "avg3": round(avg), "current_ok": cur, "hybrid_ok": hyb}


def history_record(s, now_pt):
    """One compact line per run, for scoring calls against the Bluff day by day (eddy signals, models, nowcast)."""
    def mdl(ms):
        return {k: {"status": v.get("status"), "headline": v.get("headline"), "chance": v.get("chance_pct")} for k, v in (ms or {}).items()}
    e = s.get("eddy") or {}
    nw = s.get("now") or {}
    return {"t": now_pt.strftime("%Y-%m-%dT%H:%M"), "mode": s.get("mode"),
            "models": mdl(s.get("models")), "models_alt": mdl(s.get("models_alt")),
            "eddy": {st["id"]: [st.get("speed_kt"), st.get("direction_deg"), st.get("southerly")] for st in e.get("stations", [])},
            "eddy_wfm1": e.get("wfm1_detected"),
            "now": {k: nw.get(k) for k in ("status", "rideable_pct", "zone_probs", "est_mph", "trained_for")} if nw else None,
            "surf": [(s.get("surf_est") or {}).get(k) for k in ("low_ft", "high_ft", "buoy_ft", "period_s")],
            "swell": {b["id"]: [b.get("height_ft"), b.get("period_s"), b.get("direction_deg")] for b in s.get("swell") or []},
            # The forecast as it stood at this moment, so a forecast history accumulates from
            # today. NDF-1's own calibration string says the forecast weighting is "not yet
            # backtested", and it cannot be: nothing has ever stored what the forecast SAID on a
            # past day, so there is no archive to score against the Bluff. Logging it costs a few
            # bytes a run and is the only way a trained evening model (queue item 17) ever gets
            # training data. Compact on purpose -- the hourly curve is recoverable from the peak,
            # the first strong hour and the model name.
            "fc": ({"for": f.get("date"), "model": f.get("model"),
                    "peak_kt": f.get("peak_wind_kt"), "grad_mb": f.get("peak_gradient_mb"),
                    "window": (f.get("window") or {}).get("start_hour")}
                   if (f := (s.get("forecast") or {})) else None),
            "fog": (s.get("fog_now") or {}).get("coast"), "grad": (s.get("gradient") or {}).get("delta_mb"),
            "buoy": [(s.get("buoy") or {}).get("speed_kt"), (s.get("buoy") or {}).get("direction_deg")],
            "summer_ml": ({"date": sm.get("date"), "hrrr_run": sm.get("hrrr_run"), "present": sm.get("features_present"),
                           "sim": {k: (sm.get("features") or {}).get(k) for k in SIM_KEYS},
                           "dwp": [(sm.get("features") or {}).get("dwp_valley"), (sm.get("features") or {}).get("dwp_n")],
                           "warn": sm.get("input_warnings") or None,
                           "models": {k: [v.get("chance"), v.get("status")] for k, v in (sm.get("models") or {}).items()}}
                          if (sm := s.get("summer_ml")) else None),
            "winter_dir": winter_dir_check(s),
            # NDF-2's own call is already in `models` (apply_ndf2 adds the card), so this block is
            # the run metadata rather than the call: which 00Z run it used and how much of the grid
            # arrived. A dead or partial forecast feed is invisible in the call alone -- the model
            # still answers -- so `present` is what tells us afterwards why an evening read oddly.
            "ndf2": ({"date": n2.get("date"), "hrrr_run": n2.get("hrrr_run"),
                      "present": n2.get("features_present"),
                      "complete": n2.get("complete"), "waiting": n2.get("waiting"),
                      "variant": (n2.get("model") or {}).get("variant"), "week": (n2.get("model") or {}).get("week"), "avg_week": (n2.get("model") or {}).get("avg_week"),
                      "challengers": n2.get("challengers"),
                      "missing": len(((n2.get("model") or {}).get("missing")) or []),
                      "chance": (n2.get("model") or {}).get("chance"),
                      "raw": (n2.get("model") or {}).get("raw_chance"),
                      "status": (n2.get("model") or {}).get("status")}
                     if (n2 := s.get("ndf2")) else None),
            "early": ({"date": ea.get("date"), "hrrr_run": ea.get("hrrr_run"), "present": ea.get("features_present"),
                       "chance": (ea.get("model") or {}).get("chance"), "status": (ea.get("model") or {}).get("status")}
                      if (ea := s.get("early")) else None),
            "later": s.get("later"), "winter_today": s.get("winter_today"), "winter_next": s.get("winter_next"),
            "timing": s.get("timing"), "south_today": s.get("south_today"), "south_next": s.get("south_next"),
            "second": ((((s.get("summer_ml") or {}).get("models") or {}).get("hybrid") or {}).get("second") or {}).get("raw"),
            # [speed_kt, direction, gust_kt, observed_at] per nearby land station; None if it was down
            "near": ({k: ([v.get("speed_kt"), v.get("direction_deg"), v.get("gust_kt"), v.get("observed_at")] if v else None)
                      for k, v in nb.items()} if (nb := s.get("nearby")) else None),
            # [speed_kt, direction, observed_at] at the MBARI buoy off Ano Nuevo; None if it was down
            "oa2": ([o.get("speed_kt"), o.get("direction_deg"), o.get("observed_at")] if (o := s.get("oa2")) else None),
            "night": (s.get("now_night") or {}).get("est_mph"),      # live estimate outside the hours `now` runs
            "sky": (s.get("sky") or {}).get("kind"), "water": [(s.get("water") or {}).get("temp_f"), (s.get("water") or {}).get("station")],
            "an_nw9": (s.get("upwind_nw") or {}).get("nw"),       # Ano Nuevo held NW for a full hour by 9am
            "ndf_engine": s.get("ndf_engine"),
            "engines": s.get("engines"), "active_engine": s.get("active_engine"),
            "summer_calls": ({c: {w: [v.get("rideable_pct"), v.get("status"), v.get("zone_pair"),
                                      v.get("avg_mph"), v.get("nuke_pct")] for w, v in r["windows"].items()}
                              for c, r in (sc.get("calls") or {}).items()} if (sc := s.get("summer_calls")) else None)}


def append_history(s, now_pt):
    try:
        d = os.path.join(OUT_DIR, "history"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, now_pt.strftime("%Y-%m") + ".jsonl"), "a") as f:
            f.write(json.dumps(history_record(s, now_pt), separators=(",", ":"), default=str) + "\n")
    except Exception as e:
        print(f"History append failed: {e}")


def attach_hybrid(s, state, now_pt):
    """Hybrid 9am call, start times, winter and south wind, from what this run already fetched. Shared with training/replay_page.py."""
    try:                     # the hybrid 9am call and the winter calls (waddell/hybrid.py)
        from waddell import hybrid as HY, ndf2 as ND2
        sm = s.get("summer_ml") or {}
        today = str(now_pt.date())
        feats = lambda k: (state.get(k) or {}).get("features") if (state.get(k) or {}).get("date") == today else None
        if (sm.get("models") or {}).get("base"):
            sm["models"]["hybrid"] = HY.nine(sm["models"]["base"], sm.get("features") or {}, feats("early"), feats("last_night"))
        from waddell import timing as TM
        if s.get("mode") != "winter":      # when it starts, beside whichever call is showing (timing.py)
            hy = (sm.get("models") or {}).get("hybrid") or {}
            nx, (src, bn) = s.get("ndf2") or {}, s.get("before_nine") or (None, None)
            s["timing"] = {"date": today, "nine": TM.start("nine", sm.get("features") or {}, hy.get("status"), hy.get("avg")) if hy else None}
            for k, kind, r in (("before", "early" if src == "early" else "evening", bn if src else None), ("next", "evening", nx)):
                m = (r or {}).get("model") or {}
                s["timing"][k] = TM.start(kind, r.get("features") or {}, m.get("status"), m.get("avg")) if m.get("status") else None
        if s.get("mode") == "winter":
            eve = state.get("last_night") or {}
            if eve.get("date") == today and eve.get("winter"):
                run9 = ND2.run_nine_winter(now_pt, state=state)
                s["winter_today"] = HY.winter(now_pt.date(), eve["winter"], run9)
                s["south_today"] = TM.south(now_pt.date(), eve["winter"], run9)
            nx = s.get("ndf2") or {}
            if nx.get("winter"):
                s["winter_next"] = {**(HY.winter(datetime.fromisoformat(nx["date"]).date(), nx["winter"]) or {}), "date": nx["date"]}
                s["south_next"] = {**(TM.south(datetime.fromisoformat(nx["date"]).date(), nx["winter"]) or {}), "date": nx["date"]}
    except Exception as e:
        print(f"Hybrid failed (the single models stay in charge): {type(e).__name__}: {e}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.environ.get("TEST_ALERT") == "true":            # manual run: prove alerts reach the phone
        msgs = simulated_season_alerts()
        ok = [telegram("🧪 *TEST* (simulated in-season green day, not real conditions)\n" + m) for m in msgs]
        print(f"Test alerts: {len(msgs)} built, {sum(ok)} delivered" + ("" if all(ok) else " (check TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID secrets)"))
        return
    now = datetime.now(timezone.utc)
    now_pt = now.astimezone(PT)
    state = load_state(now_pt.strftime("%Y-%m-%d"))
    prior = state.get("today_good") if now_pt >= M.sunset_pt(now_pt.date()) else state.get("yesterday_good")
    s = build_status(now, prior_good=prior)
    try:                     # trained summer model, background only (not shown): today's 9am call, once per day
        from waddell import summer_ml as SML
        s["summer_ml"] = SML.run(now_pt, sounding={"marine_layer_ft": (s.get("inversion") or {}).get("marine_layer_ft")}, state=state,
                                 history_dir=os.path.join(OUT_DIR, "history"))
        s["summer_calls"] = SML.run_calls(now_pt, state, s.get("summer_ml"))
        s["window_strength"] = SML.strength_readout(s["summer_calls"])
    except Exception as e:
        print(f"Summer model (shadow) failed: {type(e).__name__}: {e}")
    try:                     # WWF-NDF-2: the trained evening model. Leads from sunset in season;
                             # NDF-1 keeps its card and its log line either way (user, 2026-12-22).
        from waddell import ndf2 as ND2
        s["ndf2"] = ND2.run(now_pt, state=state)
        s["before_nine"] = ND2.before_nine(now_pt, state=state)      # today's call until 9:15
        s["early"] = state.get("early") or s["before_nine"][1]
    except Exception as e:
        print(f"Evening model (NDF-2) failed, NDF-1 keeps the evening: {type(e).__name__}: {e}")
    try:                     # PG&E stations beside Waddell: logged only, read by nothing (2026-12-25)
        from waddell import sources as SRC, config as CFG
        s["nearby"] = SRC.nearby_wind(CFG.NEARBY_STATIONS)
    except Exception as e:
        print(f"Nearby stations failed (logging only, nothing depends on it): {type(e).__name__}: {e}")
    try:                     # MBARI buoy off Ano Nuevo: logged only, read by nothing (2026-12-29)
        from waddell import sources as SRC
        s["oa2"] = SRC.oa2_wind(now_pt)
    except Exception as e:
        print(f"OA2 buoy failed (logging only, nothing depends on it): {type(e).__name__}: {e}")
    try:                     # has Ano Nuevo turned NW? One line beside a yellow 9:15 call (engines.UPWIND_LINE); changes no call
        from waddell import sources as SRC
        if 9 <= now_pt.hour < 13:
            was, today = state.get("upwind_nw") or {}, str(now_pt.date())
            nw = was.get("nw") if was.get("date") == today else None
            if not nw:                                       # the 8:50 reading can arrive late, so ask again until it is a yes
                got = SRC.nw_by_nine("069PG", now_pt.date())
                nw = nw if got is None else got
            s["upwind_nw"] = state["upwind_nw"] = {"date": today, "nw": nw}
    except Exception as e:
        print(f"Ano Nuevo check failed (the line stays off): {type(e).__name__}: {e}")
    try:                     # the Week tab, 2 to 7 days out. Fetched by week_ahead.py just before this; changes no call (2027-01-01)
        from waddell import week as WK
        s["week"] = WK.block(os.path.join(OUT_DIR, "week.json"))
    except Exception as e:
        print(f"Week ahead failed (the Week tab says so): {type(e).__name__}: {e}")
    try:                     # what the top of the page shows: water, air temperature, wind direction, this morning's fog
        from waddell import conditions as CO
        CO.attach(s, state, now_pt)
    except Exception as e:
        print(f"Current conditions failed (those fields stay blank): {type(e).__name__}: {e}")
    attach_hybrid(s, state, now_pt)
    try:
        from waddell import engines as ENG2
        ENG2.apply_ndf2(s, now_pt, s.get("ndf2"))
    except Exception as e:
        print(f"Evening switch failed (NDF-1 stays in charge): {type(e).__name__}: {e}")
    try:                     # after midday: will it still turn on? Logged from 12:00, leads from 12:30 when it is quiet
        from waddell import later as LT
        h = now_pt.hour + now_pt.minute / 60
        s["later"] = LT.call(s.get("now_feats"), (s.get("summer_ml") or {}).get("features"), h) if 12 <= h <= 18.5 else None
    except Exception as e:
        print(f"Rest-of-day model failed (rules stay in charge): {type(e).__name__}: {e}")
    try:                     # engine switch: which engine drives the day call (default: the live rules)
        from waddell import engines as ENG
        ENG.apply(s, now_pt)
    except Exception as e:
        print(f"Engine switch failed (rules stay in charge): {type(e).__name__}: {e}")
    with open(STATUS_FILE, "w") as f:
        json.dump(s, f, indent=2)
    append_history(s, now_pt)
    print(f"[{s['season']} · {s['phase']}] {s['status'].upper()}: {s['headline']}")
    for c in s["checks"]:
        print(f"  {'✓' if c['passes'] else '✗'} {c['stage']:<7} {c['label']}: {c['detail']}")

    # track today's outcome for tomorrow's forecast: 2+ consecutive green runs of WWF-WFM-2 ≈ 30 min of go wind
    # a "good day" is 2 h of rideable wind between 10:00 and 19:00, so only that window counts toward the flag
    # go_met is the station rules' reading of the wind. `status` may be a green FORECAST from the trained call,
    # which until 2026-12-22 counted as wind here: it would have sent "get out there" and marked the day good.
    w = s["models"]["WWF-WFM-2"]
    green = bool(w.get("go_met", w["status"] == "green")) and 10 <= now_pt.hour < 19
    state["wfm2_green_runs"] = state.get("wfm2_green_runs", 0) + 1 if green else 0
    if state["wfm2_green_runs"] >= 4:                       # ~1 h+ estimated go wind
        state["today_good"] = True
    elif now_pt >= M.sunset_pt(now_pt.date()) and state.get("today_good") is None:
        state["today_good"] = False
    # ---- day log, morning call, evening review, forecaster's notes
    state.setdefault("log", []).append(NOTES.snapshot(s, now_pt))
    state["log"] = state["log"][-110:]
    from waddell import fog as FG
    s["fog"] = FG.interpret([x for x in state["log"] if x.get("coast") is not None]) if s.get("fog_now") else None
    m2 = s["models"]["WWF-WFM-2"]
    if s["day_phase"] == "morning" and (now_pt.hour, now_pt.minute) >= (9, 15) and not state.get("morning_status"):
        state["morning_status"], state["morning_headline"] = m2["status"], m2["headline"]
    review = None
    if s["day_phase"] == "tomorrow" and now_pt.hour >= 12:      # this evening: review today
        prevf = {"ndf_chance": (state.get("prev_ndf") or {}).get("chance"),
                 "ndf_date": (state.get("prev_ndf") or {}).get("date"),
                 "morning_status": state.get("morning_status"), "morning_headline": state.get("morning_headline")}
        review = NOTES.review_text(prevf, state.get("today_good"), state.get("log"))
        state["review"] = review
        nd = s["models"]["WWF-NDF-1"]
        state["ndf_tonight"] = {"date": nd["forecast_date"], "chance": nd.get("chance_pct"), "headline": nd.get("headline")}
    else:
        review = state.get("last_review")
    phase = "tomorrow" if s["day_phase"] == "tomorrow" else s["day_phase"]
    draft = NOTES.template_notes(s, phase, review)
    key = f"{phase}|{s.get('active_engine')}|" + "|".join(v["status"] for v in s["models"].values())
    cached = state.get("ai_notes") or {}
    notes = draft
    if NOTES.API_KEY and s.get("mode") != "winter":      # winter: template notes until the winter model is tested
        fresh = cached.get("key") == key and (now - datetime.fromisoformat(cached["at"])).total_seconds() < 3600
        if fresh:
            notes = cached["notes"]
        else:
            ai = NOTES.ai_notes(s, phase, review, draft)
            if ai:
                notes = ai
                state["ai_notes"] = {"key": key, "at": now.isoformat(), "notes": ai}
    s["notes"] = notes
    s["review"] = review
    with open(STATUS_FILE, "w") as f:
        json.dump(s, f, indent=2)

    print(f"Default model {s['default_model']}: " + " | ".join(f"{k}: {v['status']} – {v['headline']}" for k, v in s["models"].items()))
    due = alerts_due(s, state, now_pt)
    if due and s.get("surf_warning"):          # big surf goes first, above the wind news
        due = (due[0], f"⚠️ *{s['surf_warning']['text']}*\n\n" + due[1])
    if due and telegram(due[1]):
        state[due[0]] = True
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


if __name__ == "__main__":
    main()
