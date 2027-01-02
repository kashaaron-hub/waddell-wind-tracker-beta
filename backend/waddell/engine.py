"""Waddell decision engine: the original 3-stage algorithm (monitor.py), as a pure function.

evaluate(raw, now) is used by the live monitor AND the backtest, so both run identical rules.

    Stage 1  Standby  (spring/summer, checked 8–11am)  → orange
    Stage 2  Go time  (checked 11am–7pm, any season)   → green
    Blocked / not met                                  → red
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import config as C
from . import forecast as F
from . import sources as S
from . import models as M
from . import fog as FG
from . import nowcast as NC

PT = ZoneInfo("America/Los_Angeles")


def in_sector(deg, rng):
    return deg is not None and rng[0] <= deg <= rng[1]


def check(cid, stage, label, ok, detail, required=True):
    """ok: True / False / None (no data). Non-required checks pass when data is missing,
    matching the original script, which skipped a blocker it couldn't evaluate."""
    passes = bool(ok) if ok is not None else not required
    return {"id": cid, "stage": stage, "label": label, "ok": ok, "passes": passes, "detail": detail}


def f1(v, unit=""):
    return "—" if v is None else f"{v:.1f}{unit}"


def evaluate(raw, now, season_override=None):
    now_pt = now.astimezone(PT)
    season = season_override or C.season(now_pt.month, now_pt.day)
    nws = raw.get("nws") or {}
    syn = raw.get("synoptic") or {}
    p = lambda sid: (nws.get(sid) or {}).get("pressure_mb")

    # ---------------- inputs
    sfo, sac = p("KSFO"), p("KSAC")
    grad = round(sfo - sac, 2) if sfo is not None and sac is not None else None
    acv, mry = p("KACV"), p("KMRY")
    grad_acv_mry = round(acv - mry, 2) if acv is not None and mry is not None else None
    sac_temp = (nws.get("KSAC") or {}).get("temp_f")

    pg, haf = syn.get(C.COAST_STATION) or {}, nws.get("KHAF") or {}
    if pg.get("temp_f") is not None:
        coast_id, coast_t = C.COAST_STATION, pg["temp_f"]
        coast_dew = pg.get("dewpoint_f") if pg.get("dewpoint_f") is not None else haf.get("dewpoint_f")
    else:
        coast_id, coast_t, coast_dew = ("KHAF" if haf.get("temp_f") is not None else None), haf.get("temp_f"), haf.get("dewpoint_f")

    ridge = syn.get(C.RIDGE_STATION) or {}
    ridge_id, ridge_t = C.RIDGE_STATION, ridge.get("temp_f")
    if ridge_t is None and raw.get("ridge_fallback"):
        ridge_id, ridge_t = raw["ridge_fallback"]["stid"], raw["ridge_fallback"]["temp_f"]
    snd = raw.get("sounding") or {}
    if ridge_t is None and snd.get("ridge_temp_f") is not None:
        ridge_id, ridge_t = f"OAK balloon {C.SOUNDING_RIDGE_FT} ft", snd["ridge_temp_f"]
    inv = round(ridge_t - coast_t, 1) if ridge_t is not None and coast_t is not None else None
    spread = round(coast_t - coast_dew, 1) if coast_t is not None and coast_dew is not None else None

    hist = raw.get("buoy") or []
    b = hist[0] if hist else {}
    spd, wdir, gust = b.get("speed_kt"), b.get("direction_deg"), b.get("gust_kt")
    # NDBC can keep serving its last row for days after a buoy goes down. On 2026-12-15 46012 froze at
    # 13.6 kt / 330 deg and every winter call for the next four days was made off that dead reading, with
    # nothing anywhere flagging it. Treat anything older than STALE_BUOY_H as missing: the models already
    # handle a missing buoy ("No buoy reading: can't call it") and that is the honest answer.
    buoy_age_h = None
    if b.get("observed_at"):
        try:
            seen = datetime.fromisoformat(str(b["observed_at"]).replace("Z", "+00:00"))
            buoy_age_h = (now - seen).total_seconds() / 3600.0
        except ValueError:
            buoy_age_h = None
    buoy_stale = buoy_age_h is not None and buoy_age_h > C.STALE_BUOY_H
    if buoy_stale:
        spd = wdir = gust = None
    gust_spread = round(gust - spd, 1) if gust is not None and spd is not None else None

    wind_obs = lambda sid: syn.get(sid) or nws.get(sid) or {}       # Synoptic if available, else NWS (KWVI)
    eddy_src = next((s for s in C.EDDY_STATIONS if wind_obs(s).get("direction_deg") is not None), None)
    e = wind_obs(eddy_src) if eddy_src else {}
    eddy_on = bool(eddy_src) and in_sector(e.get("direction_deg"), C.EDDY_DIR) and (e.get("speed_kt") or 0) >= C.EDDY_MIN_KT

    # ---------------- Stage 1: standby (spring/summer)
    standby_applies = season in ("spring", "summer")
    s1 = []
    if standby_applies:
        pre_ok = None if grad is None and grad_acv_mry is None else (
            (grad or -99) >= C.PRELOAD_SFO_SAC_MB or (grad_acv_mry or -99) >= C.PRELOAD_ACV_MRY_MB)
        s1.append(check("preload", "standby", "Pressure preload", pre_ok,
                        f"SFO−SAC {f1(grad)} (≥{C.PRELOAD_SFO_SAC_MB}) or ACV−MRY {f1(grad_acv_mry)} (≥{C.PRELOAD_ACV_MRY_MB}) mb"))
        if season == "summer":
            need = C.SUMMER_SAC_MIN_F_8AM if now_pt.hour <= 8 else C.SUMMER_SAC_MIN_F_9AM
            s1.append(check("heating", "standby", "Inland heating", None if sac_temp is None else sac_temp >= need,
                            f"SAC {f1(sac_temp, '°F')} (≥{need:.0f}°F)", required=False))
        s1.append(check("buoy_aligned", "standby", "Buoy clocked NW",
                        None if spd is None else (in_sector(wdir, C.STANDBY_DIR) and spd >= C.STANDBY_MIN_KT),
                        f"{f1(spd)} kt @ {wdir if wdir is not None else '—'}° (≥{C.STANDBY_MIN_KT:.0f} kt, {C.STANDBY_DIR[0]}–{C.STANDBY_DIR[1]}°)"))
        s1.append(check("storm", "standby", "No storm gusts", None if gust_spread is None else gust_spread <= C.STORM_GUST_SPREAD_KT,
                        f"gust spread {f1(gust_spread)} kt (≤{C.STORM_GUST_SPREAD_KT:.0f})", required=False))
        s1.append(check("inversion", "standby", "Inversion present", None if inv is None else inv > 0,
                        f"{ridge_id} {f1(ridge_t, '°')} − {coast_id or 'coast'} {f1(coast_t, '°')} = {f1(inv, '°F')}", required=False))
        fog = None if spread is None or inv is None else (spread <= C.FOG_SPREAD_F and inv < C.FOG_INVERSION_F)
        s1.append(check("fog", "standby", "No fog lock", None if fog is None else not fog,
                        f"temp−dew spread {f1(spread, '°F')}, inversion {f1(inv, '°F')}", required=False))
        s1.append(check("eddy", "standby", "No eddy", not eddy_on if eddy_src else None,
                        f"{eddy_src or 'no station'}: {f1(e.get('speed_kt'))} kt @ {e.get('direction_deg', '—')}°", required=False))

    # ---------------- Stage 2: go
    thr = C.GRADIENT_MIN_MB[season]
    rng = C.wind_dir(season)
    s2 = [
        check("gradient", "go", "SFO−SAC gradient", None if grad is None else grad >= thr, f"{f1(grad)} mb (≥{thr})"),
        check("wind", "go", "Beach wind", None if spd is None else spd >= C.WIND_MIN_KT, f"{f1(spd)} kt (≥{C.WIND_MIN_KT})"),
        check("direction", "go", "Wind direction", None if wdir is None else in_sector(wdir, rng),
              f"{wdir if wdir is not None else '—'}° ({rng[0]}–{rng[1]}°)"),
    ]
    if season == "winter":
        s2.append(check("gusts", "go", "Gust spread (winter)", None if gust_spread is None else gust_spread <= C.WINTER_GUST_SPREAD_KT,
                        f"{f1(gust_spread)} kt (≤{C.WINTER_GUST_SPREAD_KT})", required=False))
    if season == "summer":
        heat = None if sac_temp is None or coast_t is None else (
            sac_temp >= C.SUMMER_SAC_MIN_F and sac_temp - coast_t >= C.SUMMER_HEAT_SPREAD_F)
        s2.append(check("inland_heat", "go", "Inland heat engine", heat,
                        f"SAC {f1(sac_temp, '°F')} (≥{C.SUMMER_SAC_MIN_F:.0f}), SAC−coast {f1(None if heat is None else sac_temp - coast_t, '°F')} (≥{C.SUMMER_HEAT_SPREAD_F:.0f})",
                        required=False))
    s2.append(check("eddy", "go", "No eddy", not eddy_on if eddy_src else None,
                    f"{eddy_src or 'no station'}: {f1(e.get('speed_kt'))} kt @ {e.get('direction_deg', '—')}°", required=False))

    standby_met = all(c["passes"] for c in s1) if standby_applies else None
    go_met = all(c["passes"] for c in s2)

    # ---------------- overall flag
    first_fail = next((c for c in s2 if not c["passes"]), None)
    if go_met:
        status, headline = "green", "Go time"
    elif standby_met:
        status, headline = "orange", "Standby: likely on later"
    elif eddy_on:
        status, headline = "red", "Eddy active"
    else:
        blocker = next((c for c in s1 if not c["passes"] and c["id"] in ("fog", "inversion", "storm")), None)
        status, headline = "red", (blocker or first_fail)["label"] + (" failed" if blocker else " not met")

    reasons = [f"{'✓' if c['passes'] else '✗'} {c['label']}: {c['detail']}" for c in s2 if c["ok"] is not None]

    return {
        "status": status,
        "headline": headline,
        "season": season,
        "phase": ("standby" if now_pt.hour in C.STAGE1_HOURS else
                  "go" if C.STAGE2_HOURS.start <= now_pt.hour and now_pt < M.sunset_pt(now_pt.date()) else "off-hours"),
        "standby_met": standby_met,
        "go_met": go_met,
        "checks": s1 + s2,
        "reasons": reasons,
        "gradient": {"sfo_mb": sfo, "sac_mb": sac, "delta_mb": grad, "threshold_mb": thr, "met": bool(grad is not None and grad >= thr),
                     "acv_mry_mb": grad_acv_mry, "observed_at": (nws.get("KSFO") or {}).get("observed_at")},
        "buoy": {"speed_kt": spd, "gust_kt": gust, "direction_deg": wdir, "trend_kt": buoy_trend(hist),
                 "threshold_kt": C.WIND_MIN_KT, "dir_range": list(rng),
                 "met": bool(spd is not None and spd >= C.WIND_MIN_KT and in_sector(wdir, rng)),
                 "observed_at": b.get("observed_at"),
                 "age_h": None if buoy_age_h is None else round(buoy_age_h, 1), "stale": buoy_stale},
        "inversion": {"coast_station": coast_id, "coast_temp_f": coast_t, "coast_dewpoint_f": coast_dew,
                      "mountain_station": ridge_id, "mountain_temp_f": ridge_t, "delta_f": inv,
                      "present": bool(inv is not None and inv > 0), "fog_spread_f": spread,
                      "marine_layer_ft": snd.get("marine_layer_ft"),
                      "balloon_inversion_f": snd.get("inversion_strength_f"),
                      "balloon_valid": snd.get("valid")},
        "eddy": eddy_card(raw, wind_obs, eddy_on, eddy_src),
    }


def buoy_trend(hist):
    """Change in wind speed over ~1 h (NDBC skips rows, so match by timestamp, not index)."""
    if len(hist) < 2 or hist[0].get("speed_kt") is None:
        return None
    ts = lambda h: datetime.fromisoformat(h["observed_at"].replace("Z", "+00:00"))
    t0 = ts(hist[0])
    ago = min(hist[1:], key=lambda h: abs((t0 - ts(h)).total_seconds() - 3600))
    return round(hist[0]["speed_kt"] - ago["speed_kt"], 1)


def forecast_day(now_pt):
    """Today until sunset, then tomorrow (the evening check is for the next session)."""
    from datetime import timedelta
    return (now_pt + timedelta(days=1 if now_pt >= M.sunset_pt(now_pt.date()) else 0)).strftime("%Y-%m-%d")


def _forecasts(now_pt):
    """{"forecast": the display day, "forecasts": {day: forecast}} for today and tomorrow."""
    from datetime import timedelta
    today = now_pt.strftime("%Y-%m-%d")
    tomorrow = (now_pt + timedelta(days=1)).strftime("%Y-%m-%d")
    got = F.fetch_forecast_days([today, tomorrow])
    return {"forecast": got.get(forecast_day(now_pt)), "forecasts": got}


def fetch_raw(now_pt):
    syn = (S.synoptic_latest([C.COAST_STATION, C.RIDGE_STATION] + C.EDDY_STATIONS)
           if C.SYNOPTIC_ENABLED and C.SYNOPTIC_TOKEN else {})
    metars = S.metars(sorted(set(NC.ASOS) | {"KWVI"}))
    return {
        "metars": metars,
        "nws": {sid: S.nws_obs(sid) for sid in C.NWS_STATIONS},
        "buoy": S.ndbc_history(C.BUOY_ID),
        "buoy_46042": S.ndbc_history("46042"),
        "buoy_46026": S.ndbc_history("46026"),
        "waves": {bid: S.ndbc_waves(bid) for bid in S.SWELL_BUOYS},
        "synoptic": syn,
        "ridge_fallback": None if not syn or (syn.get(C.RIDGE_STATION) or {}).get("temp_f") is not None else S.ridge_fallback(),
        # Both days, from one fetch. `forecast` stays the display day (today until sunset) so the
        # page's chart is unchanged; `forecasts` lets NDF-1 read whichever day it actually targets,
        # which before 2026-12-20 it could not do between noon and sunset.
        **_forecasts(now_pt),
        "sounding": S.fetch_sounding(now_pt.astimezone(timezone.utc)),
        "tides": S.fetch_tides(now_pt.date(), days=9),
        "nowcast": NC.fetch_inputs(metars),
        # satellite cloud mask: daylight only (5 min back so the file exists)
        "fog_now": (FG.fetch_fractions(now_pt.astimezone(timezone.utc) - timedelta(minutes=5), grid=True)
                    if 6 <= now_pt.hour and now_pt < M.sunset_pt(now_pt.date()) else None),
    }


def surf_estimate(swell):
    """Rough breaking-wave height at Waddell from buoy 46012 (fallback 46026). Not calibrated: Waddell faces W–NW swell
    head-on, so long-period swell breaks at roughly 0.8–1.15× the buoy height and short-period wind swell smaller.
    To be checked against Surfline / rider reports and tuned."""
    by = {b["id"]: b for b in swell or []}
    b = by.get("46012") or by.get("46026")
    if not b or b.get("height_ft") is None:
        return None
    hs, per = b["height_ft"], b.get("period_s") or 0
    d = b.get("direction_deg") if b.get("direction_deg") is not None else (by.get("46026") or {}).get("direction_deg")
    lo_f, hi_f = (0.8, 1.15) if per >= 12 else (0.65, 0.95) if per >= 9 else (0.5, 0.8)
    if d is not None and not 230 <= d <= 330:            # S or N swell: Waddell is partly shadowed
        lo_f, hi_f = lo_f * 0.7, hi_f * 0.7
    lo, hi = max(1, round(hs * lo_f)), max(2, round(hs * hi_f))
    hi = max(hi, lo + 1)
    mid = (lo + hi) / 2
    size = ("ankle–knee" if mid < 2 else "waist" if mid < 3 else "chest–shoulder" if mid < 4.5 else "head high"
            if mid < 6 else "overhead" if mid < 8 else "2× overhead" if mid < 13 else "3× overhead+")
    return {"low_ft": lo, "high_ft": hi, "size": size, "buoy": b["id"], "buoy_ft": hs, "period_s": per, "direction_deg": d,
            "note": f"Rough estimate from buoy {b['id']} ({hs} ft @ {per:.0f} s); not yet checked against the beach."}


SURF_CAUTION_FT = 6     # estimated surf at Waddell (middle of the range): bigger than this is experts only (user, 2026-12-02)
SURF_DANGER_FT = 10     # dangerous for almost everyone


def surf_warning(est, wind_status, winter):
    """Big-surf caution shown above the wind call. Does not change the wind call itself."""
    if not est:
        return None
    lo, hi = est["low_ft"], est["high_ft"]
    mid = (lo + hi) / 2
    if mid < SURF_CAUTION_FT:
        return None
    chop = " plus leftover chop from the storm front" if winter else ""
    wind_ok = wind_status in ("green", "orange")
    if mid >= SURF_DANGER_FT:
        text = (f"Dangerous surf: about {lo}–{hi} ft at Waddell{chop}. "
                + ("The wind looks good, but these waves are too big for almost everyone. " if wind_ok else "")
                + "Check local surf forecasts before heading out to the Bluff!")
        return {"level": "danger", "text": text, "low_ft": lo, "high_ft": hi}
    text = (f"Big surf: about {lo}–{hi} ft at Waddell{chop}, experts only. "
            + ("The wind looks good, but plan for a heavy shore break. " if wind_ok else "")
            + "Check local surf forecasts before heading out.")
    return {"level": "caution", "text": text, "low_ft": lo, "high_ft": hi}


def eddy_card(raw, wind_obs, eddy_on, eddy_src):
    """Eddy card: the free signals that mark the eddy. SCXC1 / F2595 (original doc) are Synoptic-only, so not shown.
    9am southerly ≥ 4 kt, Apr–Sep 2021–26: Half Moon Bay 14% of days good (vs 66%), Monterey Bay buoy 1% (vs 54%),
    Watsonville ~no signal (30% vs 49%, rarely southerly at 9am; 49% vs 49% at 11am).
    WFM-1's own eddy rule is unchanged (first of SCXC1/KWVI/F2595 reporting, which is KWVI)."""
    b42 = (raw.get("buoy_46042") or [{}])[0] if raw.get("buoy_46042") else {}
    rows = []
    for sid, label, o, min_kt in [("KHAF", "Half Moon Bay", wind_obs("KHAF"), 4.0),
                                  ("46042", "Monterey Bay buoy", b42, 4.0),
                                  ("KWVI", "Watsonville", wind_obs("KWVI"), C.EDDY_MIN_KT)]:
        d, spd = o.get("direction_deg"), o.get("speed_kt")
        rows.append({"id": sid, "label": label, "direction_deg": d, "speed_kt": spd,
                     "southerly": in_sector(d, C.EDDY_DIR) and (spd or 0) >= min_kt})
    return {"detected": eddy_on or rows[0]["southerly"] or rows[1]["southerly"], "wfm1_detected": eddy_on,
            "source": eddy_src, "stations": rows}


def fresh_rows(rows, now, max_h=C.STALE_BUOY_H):
    """Buoy rows recent enough to act on. NDBC serves a dead buoy's last row for ever."""
    out = []
    for r in rows or []:
        try:
            age = (now - datetime.fromisoformat(str(r["observed_at"]).replace("Z", "+00:00"))).total_seconds() / 3600
        except (KeyError, ValueError):
            continue
        if age <= max_h:
            out.append(r)
    return out


def build_status(now=None, raw=None, prior_good=None):
    """raw lets tests inject data instead of fetching. prior_good: was the most recent session day good?"""
    now = now or datetime.now(timezone.utc)
    now_pt = now.astimezone(PT)
    raw = raw if raw is not None else fetch_raw(now_pt)
    # Drop stale buoy rows once, here, before any model sees them. The 2026-12-19 fix blanked them inside
    # evaluate() only, so the buoy card said "stale" while WWF-WFM-2 went on calling "Maybe" off 46012's last
    # reading (13.6 kt at 330 deg, 2026-12-15) for a week. evaluate() still gets 46012's old rows, because it
    # reports how old they are; the models get only what is current.
    raw = {**raw, **{k: fresh_rows(raw.get(k), now) for k in ("buoy_46042", "buoy_46026") if k in raw}}
    live = {**raw, "buoy": fresh_rows(raw.get("buoy"), now)}
    auto_winter = C.season(now_pt.month, now_pt.day) == "winter"

    def model_set(winter):
        season = None if winter == auto_winter else ("winter" if winter else "spring")
        ev = evaluate(raw, now, season)
        ms = {m["id"]: m for m in (M.wfm1(ev, now_pt), M.wfm2(live, ev, now_pt, winter=winter),
                                     M.ndf1(live, ev, now_pt, prior_good, winter=winter))}
        return ev, ms

    out, models = model_set(auto_winter)
    _, alt = model_set(not auto_winter)
    default = M.default_model(now_pt)
    out["models"] = models
    out["mode"] = "winter" if auto_winter else "season"
    out["models_alt"] = alt            # the other mode, for the temporary test toggle in the app
    out["default_model"] = default
    out["sunset"] = M.sunset_pt(now_pt.date()).isoformat()
    phase = M.day_phase(now_pt)
    out["day_phase"] = phase
    out["surf"] = S.surf_from(raw.get("buoy"), now)
    out["fog_now"] = raw.get("fog_now")
    out["hmb"] = {k: (raw.get("nws") or {}).get("KHAF", {}) .get(k) if (raw.get("nws") or {}).get("KHAF") else None
                  for k in ("speed_kt", "direction_deg", "observed_at")}
    _all_tides = raw.get("tides") or []
    _lo = (now_pt - timedelta(hours=12)).strftime("%Y-%m-%d %H:%M")
    _hi = (now_pt + timedelta(hours=48)).strftime("%Y-%m-%d %H:%M")
    out["tides_week"] = _all_tides                      # the Week tab; `tides` stays two days for everything else
    out["tides"] = [t for t in _all_tides if _lo <= t.get("time", "") <= _hi]
    out["swell"] = S.swell_report(raw.get("waves") or {}, now)
    out["tide_now"] = S.tide_now(_all_tides, now_pt)
    out["surf_est"] = surf_estimate(out["swell"])
    _w2 = models["WWF-WFM-2"]
    out["surf_warning"] = surf_warning(out["surf_est"], _w2["status"], _w2.get("mode") == "winter")
    sw = next((b for b in out["swell"] if b["id"] == "46012"), None) or (out["swell"][-1] if out["swell"] else None)
    tn = out["tide_now"]
    wind_on = models["WWF-WFM-2"]["status"] == "green"
    if sw and tn and not wind_on and 3 <= sw["height_ft"] <= 12 and (sw["period_s"] or 0) >= 10 and tn["favorable"]:
        out["surf_call"] = (f"Light wind, but the surf could be worth it: {sw['height_ft']} ft @ {sw['period_s']:.0f} s "
                            f"with a {tn['level']}, {'rising' if tn['rising'] else 'falling'} tide.")
    else:
        out["surf_call"] = None
    out["alert_channel_url"] = C.ALERT_CHANNEL_URL
    # once today's session is decided (confirmed good, or late afternoon without wind), preview tomorrow too
    out["show_tomorrow"] = phase == "tomorrow" or (phase == "today" and (
        prior_good is True or (now_pt.hour >= 16 and models["WWF-WFM-2"]["status"] == "red")))
    out["bluff_estimate"] = models["WWF-WFM-2"]["bluff_estimate"]
    # "Now at the Bluff": live sensors only (buoys + coastal airports), not a forecast model
    try:
        out["now"] = NC.nowcast(raw.get("nowcast"), now_pt, M.sunset_pt(now_pt.date()))
    except Exception as e:                      # never let the live card break the status
        print(f"Nowcast failed: {e}"); out["now"] = None
    try:                                        # the same live readings, for the rest-of-day call (later.py)
        out["now_feats"] = NC.features(raw["nowcast"], now_pt)[0] if raw.get("nowcast") and now_pt.hour >= 10 and now_pt < M.sunset_pt(now_pt.date()) else None
    except Exception as e:
        print(f"Live features failed: {e}"); out["now_feats"] = None
    try:                                        # speed only, for the hours `now` is off; no call or alert reads it
        out["now_night"] = NC.off_hours(raw.get("nowcast"), now_pt, M.sunset_pt(now_pt.date()))
    except Exception as e:
        print(f"Night estimate failed: {e}"); out["now_night"] = None
    out["bluff_blocked"] = (out["now"] or out["now_night"] or {}).get("blocked")
    from . import conditions as CO                                    # sky for the top of the page
    out["sky"] = CO.sky(raw.get("metars"), raw.get("fog_now"), now, daylight=now_pt.hour >= 6 and now_pt < M.sunset_pt(now_pt.date()))
    if out["now"] and auto_winter and out["now"].get("trained_for") != "winter":
        out["now"]["caveat"] = "Trained on Apr–Sep wind; winter readings are rougher."
    # top-level flag follows the default model (older clients read these)
    out["rules_status"], out["rules_headline"] = out["status"], out["headline"]
    out["status"], out["headline"] = models[default]["status"], models[default]["headline"]
    nws = raw.get("nws") or {}
    missing = [s for s in ("KSFO", "KSAC") if not (nws.get(s) or {}).get("pressure_mb")]
    if not raw.get("buoy"):
        missing.append(f"Buoy {C.BUOY_ID}")
    if C.SYNOPTIC_ENABLED and not raw.get("synoptic"):
        missing.append("Synoptic")
    # `forecast` stays the display day so the existing chart is unchanged. `forecast_next` carries
    # TOMORROW whenever it differs, so a next-day view can draw its graph during the day instead of
    # waiting for sunset. Nothing renders it yet: this is the data being made ready, not a change
    # to what riders see.
    nxt = (raw.get("forecasts") or {}).get((now_pt + timedelta(days=1)).strftime("%Y-%m-%d"))
    return {"generated_at": S.iso(now), **out, "forecast": raw.get("forecast"),
            "forecast_next": nxt if (nxt or {}).get("date") != (raw.get("forecast") or {}).get("date") else None,
            "missing_sources": missing}
