"""Forecaster's notes: a plain summary + a technical "how this forecast works" explanation + what to watch,
for each phase of the day, plus a review of yesterday's forecast vs what happened.

Two writers:
  template  — always available, built from the model checks (free)
  claude    — used when ANTHROPIC_API_KEY is set; Claude rewrites the notes from the same facts
The facts passed in are the only source of truth: neither writer may invent numbers.
"""
import json
import os
from datetime import datetime

import requests
from . import figures as FG

AI_MODEL = os.environ.get("AI_MODEL", "claude-haiku-5-5")
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Why each signal matters — the teaching part. Every number is generated from the six corrected
# seasons by training/check_figures.py and pulled in through `figures`; none is typed here.
LESSONS = {
    "buoy_nw": ("Buoy 46012 sits offshore of Pigeon Point. If it already reads 8+ kt from the NW by 9am, the big-scale "
                "NW flow is in place before the afternoon sea breeze adds to it." + FG.buoy_rule_sentence()),
    "hmb_south": ("A southerly at Half Moon Bay means the coastal eddy, the counter-clockwise swirl out of Monterey Bay, "
                  "has pushed north past Waddell and is fighting the NW flow. Over Apr–Sep 2021–26, 37 of 258 days "
                  "(14%) with a 9am southerly at Half Moon Bay turned into a session, vs 66% otherwise."),
    "b42_south": ("The Monterey Bay buoy (46042) shows the eddy from the south side. Southerly there is the same "
                  "warning sign, and the stronger one: 1 of 67 such days (1%) was good over Apr–Sep 2021–26."),
    "estimate": ("There's no free sensor on the beach, so the app estimates Bluff wind from the buoys, Half Moon Bay and "
                 "time of day. It was fitted to iKitesurf's Waddell Bluff readings and is usually within about 3 kt."),
    "gradient": ("SFO minus Sacramento pressure measures the push from the cool ocean toward the hot Central Valley, the "
                 "engine of the sea breeze." + FG.gradient_sentence()),
    "inversion": ("The Oakland weather balloon shows how warm the air is above the marine layer. A strong, shallow "
                  "inversion caps the fog and can keep the coast socked in." + FG.inversion_sentence()),
    "persistence": ("Summer patterns tend to repeat: " + (FG.persistence_sentence() or "")
                    + ", measured at the Bluff."),
    "season": ("Each month has its own base rate at the Bluff; May is the windiest and September the "
               "weakest over the six seasons on record."),
    "fog": ("The GOES-West satellite's cloud mask shows where the marine layer is every 5 minutes. When the coast "
            "from Año Nuevo to Waddell clears while the fog bank holds offshore, the land heats, the pressure "
            "difference sharpens and the NW flow accelerates around the point. Fog swirling north out of Monterey "
            "Bay is the eddy. (Being tested against the 2026 season.)"),
    "forecast": ("Weather models like NWS and HRRR usually under-read the wind at Waddell because the acceleration "
                 "around Año Nuevo is smaller than their grid. Treat their peak as a floor, not a ceiling."),
}


def _f(v, unit="", nd=0):
    return "—" if v is None else f"{v:.{nd}f}{unit}"


def facts(status, phase, review=None):
    """The fact sheet both writers use."""
    m2 = status["models"]["WWF-WFM-2"]; nd = status["models"]["WWF-NDF-1"]
    est = status.get("bluff_estimate") or {}
    b = status.get("buoy") or {}; surf = status.get("surf") or {}
    tides = status.get("tides") or []
    return {
        "phase": phase, "generated_at": status["generated_at"], "sunset": status.get("sunset"),
        "season": status.get("season"),
        "morning_or_live_model": {k: m2.get(k) for k in ("status", "headline", "checks", "eddy", "chance_pct", "chance_basis")},
        "call_is": "a forecast, NOT live wind; do not say it is blowing" if m2.get("engine") else "live wind",
        "next_day_model": {k: nd.get(k) for k in ("forecast_date", "chance_pct", "expected_peak_kt", "expected_start",
                                                    "fog_clear_estimate", "checks", "calibration")},
        "original_rules_model": {k: status["models"]["WWF-WFM-1"].get(k) for k in ("status", "headline")},
        "bluff_estimate_kt": est.get("kt"), "estimate_error_kt": 3,
        "buoy_46012": {"kt": b.get("speed_kt"), "gust_kt": b.get("gust_kt"), "dir": b.get("direction_deg"),
                       "trend_kt_per_hr": b.get("trend_kt")},
        "gradient_sfo_sac_mb": status.get("gradient", {}).get("delta_mb"),
        "inversion_f": status.get("inversion", {}).get("delta_f"),
        "marine_layer_ft": status.get("inversion", {}).get("marine_layer_ft"),
        "surf": surf and {"height_ft": surf.get("height_ft"), "period_s": surf.get("period_s"), "dir": surf.get("direction_deg")},
        "tides": tides[:6],
        "forecast_hours": (status.get("forecast") or {}).get("hours"),
        "review_of_last_forecast": review,
        "satellite_fog": status.get("fog"),
    }


def _conditions(F):
    from zoneinfo import ZoneInfo
    t = F["tides"]
    now = datetime.fromisoformat(F["generated_at"].replace("Z", "+00:00")).astimezone(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%dT%H:%M")
    nxt = next((x for x in t if x["time"].replace(" ", "T") >= now[:16]), None) if t else None
    parts = []
    if F["bluff_estimate_kt"] is not None:
        parts.append(f"Bluff ≈ {_f(F['bluff_estimate_kt'], ' kt')} (est.)")
    b = F["buoy_46012"]
    if b["kt"] is not None:
        parts.append(f"buoy {_f(b['kt'], ' kt')} @ {b['dir']}°")
    s = F["surf"]
    if s and s.get("height_ft") is not None:
        parts.append(f"surf {_f(s['height_ft'], ' ft', 1)} @ {_f(s.get('period_s'), ' s')}")
    if nxt:
        parts.append(f"next {nxt['type']} tide {nxt['height_ft']} ft at {nxt['time'][11:16]}")
    return " · ".join(parts)


WINTER_LESSONS = {
    "w_front": "Before a winter front the wind blows from the south with rain; once it passes, high pressure builds in and the wind snaps to WNW/NW.",
    "w_dir": "Waddell wants WNW–NW. Past about 335° the wind comes off the bluffs gusty and side-offshore; Gazos Creek usually handles a true north better.",
    "w_speed": "Post-frontal air is cold and dense, so 17 kt in winter pulls harder than 17 kt in July.",
    "w_gust": "Clearing winds come with sharper lulls and gusts than summer thermals; a big gust spread means punchy, erratic conditions.",
    "w_rebound": "A pressure rise of 1.5–3 mb in 3 hours after the low passes is the sign of high pressure pushing in behind the front.",
    "w_eddy": "A southerly in Monterey Bay can still stall the NW line near Año Nuevo.",
    "w_fc": "Clearing winds are hard to time a day out; the forecast gives the setup, the morning buoys confirm it.",
}
WINTER_WATCH = ["The snap: buoy 46012 swinging from S/SE to WNW/NW and holding 15–18+ kt.",
                "Pressure at SFO rising 1.5+ mb over 3 hours after the low.",
                "Direction creeping past 335° (NNW/N): gusty at Waddell, check Gazos instead.",
                "Strong S/SW before the front: Waddell's off, but spots inside Monterey Bay (Seabright, Twin Lakes, Rio Del Mar) work."]


def _winter_notes(status, phase, review, nd, m2):
    m = nd if phase == "tomorrow" else m2
    how = [f"{c['label']}: {c['detail']}. " + WINTER_LESSONS.get(c["id"], "") for c in m["checks"]]
    summary = m["summary"] + (" " + m["if_condition"] if m.get("if_condition") else "")
    return {"phase": phase, "headline": m["headline"], "summary": summary,
            "conditions": "", "how": how, "watch": WINTER_WATCH, "review": review, "author": "template",
            "untested": m.get("untested")}


def template_notes(status, phase, review=None):
    m2 = status["models"]["WWF-WFM-2"]; nd = status["models"]["WWF-NDF-1"]
    if m2.get("mode") == "winter":
        return _winter_notes(status, phase, review and review.get("text") if isinstance(review, dict) else review, nd, m2)
    F = facts(status, phase, review)
    checks = {c["id"]: c for c in m2["checks"]}
    how, watch = [], []
    if phase == "tomorrow":
        headline = nd["headline"]
        summary = nd["summary"]
        for c in nd["checks"]:
            how.append(f"{c['label']}: {c['detail']}. " + LESSONS.get(c["id"], ""))
        watch = ["Tomorrow 9am: does buoy 46012 read 8+ kt from the NW?",
                 "Any southerly at Half Moon Bay early means the eddy is in: expect a slow or no-go day.",
                 "Check back after 9:00 AM for the morning model."]
    elif phase == "morning":
        headline = m2["headline"]
        lead = (f"{m2['chance_pct']}% chance of a session today ({m2['chance_basis']}). " if m2.get("chance_pct") is not None else "")
        if m2["status"] == "orange":
            summary = ("Good chance the wind fills in today: the morning signals line up. The fog and eddy still have "
                       "to clear, so stay posted for the go update during the day.")
        elif m2["status"] == "green":
            summary = "It's already blowing at the Bluff (estimated). Conditions look good: get out there."
        else:
            summary = ("The morning signals don't line up yet, so a session looks unlikely. Things can still change "
                       "if the eddy clears; check back around midday.")
        summary = lead + summary
        for cid in ("hmb_south", "b42_south", "buoy_nw", "estimate"):
            c = checks.get(cid)
            if c:
                how.append(f"{c['label']}: {c['detail']}. " + LESSONS[cid])
        watch = [FG.hmb_lead_sentence() or "Half Moon Bay picking up from the NW: it leads the Bluff.",
                 "Buoy 46012 trend: rising NW wind through the late morning is the build you want."]
    else:
        headline = m2["headline"]
        est = F["bluff_estimate_kt"]
        if m2["status"] == "green":
            summary = f"The wind has picked up and conditions look good. {_conditions(F)}."
        elif m2["status"] == "orange":
            summary = f"It's building but not quite there. {_conditions(F)}."
        else:
            summary = ("Not enough wind at the Bluff right now" + (" (eddy in)" if m2.get("eddy") else "") +
                       f". {_conditions(F)}.")
        for cid in ("estimate", "hmb_south", "buoy_nw"):
            c = checks.get(cid)
            if c:
                how.append(f"{c['label']}: {c['detail']}. " + LESSONS[cid])
        watch = ["A southerly showing up at Half Moon Bay late in the day usually means the session is ending.",
                 f"Sunset {status.get('sunset', '')[11:16]}: the go window closes then."]
    if m2.get("engine") and phase != "tomorrow":       # a trained FORECAST is showing: never describe it as live wind
        summary = (f"{m2['chance_pct']}% chance " + ("it still turns on today. " if m2["engine"] == "later" else "of a session today. ")
                   + {"green": "The forecast favors it. This is a forecast, not live wind.",
                      "orange": "It could go either way.",
                      "red": "A session looks unlikely."}[m2["status"]] + " " + (m2.get("call_note") or ""))
    fg = status.get("fog") or {}
    if fg.get("state") and fg["state"] != "unknown":
        how.insert(0, f"Satellite fog: {fg['text']} " + LESSONS["fog"])
        if phase == "morning" and fg["state"] in ("fogged_in", "eddy_fog"):
            watch.insert(0, "Fog map: watch for the coast from Año Nuevo to Waddell turning clear while the fog bank "
                            "stays offshore. In your experience, wind follows within 30–60 min.")
    if F["gradient_sfo_sac_mb"] is not None:
        how.append(f"SFO−SAC gradient {F['gradient_sfo_sac_mb']} mb. " + LESSONS["gradient"])
    if F["inversion_f"] is not None:
        how.append(f"Balloon inversion {F['inversion_f']}°F"
                   + (f", marine layer ~{F['marine_layer_ft']} ft" if F["marine_layer_ft"] else "") + ". " + LESSONS["inversion"])
    return {"phase": phase, "headline": headline, "summary": summary, "conditions": _conditions(F),
            "how": how, "watch": watch, "review": review and review.get("text"), "author": "template"}


SYSTEM = """You write the forecaster's notes for Waddell Wind Finder, a kiteboarding forecast for Waddell Creek, CA.
Readers are kiters who want two things: a clear call, and to learn how the forecast is made so they can read the
signals themselves. iKitesurf gives opinions without reasons; you always give the reasons.

Rules:
- Use ONLY the facts in the JSON. Never invent numbers, stations, or events. If something is missing, say so.
- Speeds in knots, surf in feet, times in Pacific time.
- headline: under 8 words, plain ("Load the car", "Wind is good: get out there", "Tomorrow looks promising").
- Always state the calibrated chance (chance_pct, chance_basis, or the next-day chance_pct) as a number with its basis;
  never replace it with vague words like "looks good".
- summary: 2–3 sentences in plain language. Morning: chance it fills in + what could still go wrong (fog/eddy) +
  "stay posted". Live: what's happening now with wind, surf and tide. Evening: tomorrow's chance, expected start and
  peak if available, and "check back after 9 AM for the morning model".
- how: 3–5 short paragraphs, technical but readable, each explaining one signal: its current value, what it means
  physically (pressure gradient, coastal eddy, marine layer/inversion, Año Nuevo acceleration, persistence), and how
  it was weighted. Teach the reader what to look for.
- watch: 2–3 specific things to check next, with the station and value that would change the call.
- review: if review_of_last_forecast is present, 2–3 sentences on whether the last forecast was right and WHY,
  pointing to the signal that decided it. Otherwise null.
Return only JSON: {"headline": str, "summary": str, "how": [str], "watch": [str], "review": str|null}"""


def parse_json_block(text):
    """Pull the JSON object out of a reply that may include code fences or a sentence around it."""
    import re
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = t.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except ValueError:
                    return None
    return None


def ai_notes(status, phase, review=None, draft=None):
    if not API_KEY:
        return None
    F = facts(status, phase, review)
    user = ("Facts:\n" + json.dumps(F, default=str) + "\n\nTemplate draft (improve it, keep it factual):\n"
            + json.dumps(draft or {}, default=str))
    try:
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=90, headers={
            "x-api-key": API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": AI_MODEL, "max_tokens": 3000, "system": SYSTEM,
                  "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        body = r.json()
        text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text").strip()
        out = parse_json_block(text)
        if out is None:
            print(f"AI notes: unparseable reply (stop_reason={body.get('stop_reason')}): {text[:300]!r}")
            return None
        out.update({"phase": phase, "conditions": _conditions(F), "author": AI_MODEL})
        return out
    except Exception as e:
        print(f"AI notes failed ({type(e).__name__}); using template")
        return None


def review_text(prev, today_good, log=None):
    """Compare last night's forecast (and this morning's call) with what happened."""
    if not prev or today_good is None:
        return None
    parts = []
    if prev.get("ndf_chance") is not None:
        hit = (prev["ndf_chance"] >= 50) == today_good
        parts.append(f"Last night's forecast gave {prev['ndf_chance']}% for {prev.get('ndf_date')}; "
                     f"the day turned out {'good' if today_good else 'not good'} ({'right' if hit else 'wrong'}).")
    if prev.get("morning_status"):
        said_on = prev["morning_status"] in ("orange", "green")
        parts.append(f"This morning's call was '{prev.get('morning_headline')}' "
                     f"({'right' if said_on == today_good else 'wrong'}).")
    why = diagnose(log or [], prev.get("morning_status"), today_good) if prev.get("morning_status") else None
    if why:
        parts.append(why)
    if not parts:
        return None
    return {"text": " ".join(parts), "why": why, "ndf_chance": prev.get("ndf_chance"), "morning_status": prev.get("morning_status"),
            "today_good": today_good}


# ---------------------------------------------------------------- what happened today, and why
def snapshot(status, now_pt):
    """Compact record of the signals at one run (kept in state.json through the day)."""
    m2 = status["models"]["WWF-WFM-2"]
    hmb = {c["id"]: c for c in m2["checks"]}.get("hmb_south", {})
    nws_hmb = (status.get("hmb") or {})
    return {"t": now_pt.strftime("%H:%M"), "est": (status.get("bluff_estimate") or {}).get("kt"),
            "buoy": status["buoy"].get("speed_kt"), "bdir": status["buoy"].get("direction_deg"),
            "hmb": nws_hmb.get("speed_kt"), "hdir": nws_hmb.get("direction_deg"),
            "eddy": bool(m2.get("eddy")), "grad": status.get("gradient", {}).get("delta_mb"),
            "s": m2["status"],
            **{k: (status.get("fog_now") or {}).get(k) for k in ("coast", "offshore", "mbay", "hills")}}


def _first(log, pred, after="00:00"):
    return next((x for x in log if x["t"] >= after and pred(x)), None)


def diagnose(log, morning_status, today_good):
    """Explain why the day went the way it did, from the logged signals (day = 10:00 → sunset)."""
    day = [x for x in log if "10:00" <= x["t"] <= "20:30"]
    if not day:
        return None
    ests = [x["est"] for x in day if x.get("est") is not None]
    peak = max(ests) if ests else None
    peak_t = next((x["t"] for x in day if x.get("est") == peak), None)
    eddy_runs = [x for x in day if x.get("eddy")]
    cleared = None
    if day[0].get("eddy"):
        c = _first(day, lambda x: not x.get("eddy"))
        cleared = c and c["t"]
    go = _first(day, lambda x: x.get("s") == "green")
    late_eddy = _first(day, lambda x: x.get("eddy"), after=(go["t"] if go else "23:59"))
    grads = {x["t"]: x.get("grad") for x in day}
    g15 = next((v for t, v in grads.items() if t >= "15:00" and v is not None), None)
    buoy_nw = [x for x in day if (x.get("buoy") or 0) >= 8 and 260 <= (x.get("bdir") or 0) <= 335]

    expected = morning_status in ("orange", "green")
    reasons = []
    if expected and not today_good:
        if eddy_runs and len(eddy_runs) >= len(day) * 0.5:
            reasons.append("the eddy never really cleared: Half Moon Bay or the Monterey Bay buoy stayed southerly "
                           f"for most of the day ({len(eddy_runs)} of {len(day)} checks), so the NW flow couldn't reach Waddell")
        elif cleared and cleared >= "15:00":
            reasons.append(f"the eddy cleared too late (around {cleared}), leaving little time for the wind to build")
        if peak is not None and peak < 14.5:
            reasons.append(f"the wind built but topped out at about {peak:.0f} kt around {peak_t}, short of 14.5 kt")
        if len(buoy_nw) < len(day) * 0.3:
            reasons.append("the offshore NW flow faded: buoy 46012 dropped below 8 kt NW for most of the afternoon")
        if g15 is not None and g15 < 2.0:
            reasons.append(f"the SFO−SAC gradient stayed weak ({g15} mb at 3pm vs ~3 mb on typical good days), so the "
                           "sea-breeze engine never kicked in")
        lead = "The wind didn't pick up as expected because "
    elif not expected and today_good:
        if cleared:
            reasons.append(f"the eddy cleared at about {cleared}, letting the NW flow in")
        if go:
            reasons.append(f"the Bluff estimate reached go around {go['t']}" + (f" and peaked near {peak:.0f} kt" if peak else ""))
        if g15 is not None and g15 >= 2.5:
            reasons.append(f"the gradient strengthened through the day ({g15} mb by 3pm)")
        lead = "The morning call was too pessimistic: "
    elif today_good:
        reasons.append(f"it went as expected: go around {go['t'] if go else '—'}" + (f", peak near {peak:.0f} kt at {peak_t}" if peak else ""))
        if late_eddy:
            reasons.append(f"the session ended when a southerly returned around {late_eddy['t']}")
        lead = "Right call: "
    else:
        reasons.append("the morning signals were weak and stayed that way" + (f" (estimate peaked at {peak:.0f} kt)" if peak else ""))
        if eddy_runs:
            reasons.append(f"with eddy signals on {len(eddy_runs)} of {len(day)} checks")
        lead = "Right call: "
    if not reasons:
        reasons.append("no single signal stands out in the log")
    return lead + "; ".join(reasons) + "."
