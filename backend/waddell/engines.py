"""Engine switch: which engine drives the day call riders see. Riders never pick a model; we flip one setting.

Engines (all run on every update and are logged, so they can be compared on real days):
    rules      the live WFM-2 station rules (default)
    ml_hybrid  ml_base plus a second opinion on hard days (hybrid.py); falls back to ml_base
    ml_base    trained summer model, 9am call
    ml_band    trained summer model + band closeness
    ml_plain   the 9am model before marine-layer depth, sunlight and visibility were added (2026-12-22)
    ml_analog  trained summer model, past years weighted by how much they resemble this season so far

To switch: set ACTIVE_ENGINE below (or the WADDELL_ENGINE environment variable in the workflow). Nothing changes on
riders' phones except the call itself.

Scope: a trained engine drives the morning call (9:15 until 12:30) in season. Winter mode always uses the rules (the trained
engines are summer models).

BEFORE 9:15 today's call comes from the forecast alone (_early): the 5am run once it lands, last
night's NDF-2 call until then (user, 2026-12-22).

AFTER 12:30 live wind leads when it is blowing; when it is not, later.py says whether it still will
(user's go-ahead, 2026-12-22).

The EVENING call is switched separately, by WADDELL_NDF_ENGINE / apply_ndf2 below: WWF-NDF-2, the
trained evening model, leads from sunset in season (user's approval, 2026-12-22), with WWF-NDF-1
kept alongside as a card and in the log. Winter evenings stay with NDF-1 for the same reason winter
days stay with the rules.
"""
import os

from . import accuracy, hybrid, later, models, ndf2, timing, watch
from . import zones as Z

ACTIVE_ENGINE = os.environ.get("WADDELL_ENGINE", "ml_hybrid")   # 2026-12-11: the trained model drives the morning call; "rules" = the station-rules fallback
ML_ENGINES = {"ml_hybrid": "hybrid", "ml_base": "base", "ml_band": "band", "ml_analog": "analog", "ml_plain": "plain"}
HEADLINE = {"green": "Likely on today", "orange": "Could go either way", "red": "Unlikely today"}


# User, 2026-12-28: say so on a yellow day when Ano Nuevo has turned northwest. An observation, never a reason to change
# the call. No odds are shown: on the days the live model leaves yellow the difference is inside noise
# (training/anonuevo_line.py).
UPWIND_LINE = "Año Nuevo has turned NW: the wind there held northwest for a full hour before 9am. It can still swing back."


def summary(s):
    """Every engine's day call, for the log and status.json (not shown to riders)."""
    w2 = (s.get("models") or {}).get("WWF-WFM-2") or {}
    out = {"rules": {"status": w2.get("status"), "chance": w2.get("chance_pct")}}
    n2 = (s.get("models") or {}).get("WWF-NDF-2")      # apply() rebuilds this dict after apply_ndf2 ran
    if n2:
        out["ndf2"] = {"status": n2.get("status"), "chance": n2.get("chance_pct")}
    for eng, variant in ML_ENGINES.items():
        r = ((s.get("summer_ml") or {}).get("models") or {}).get(variant)
        if r:
            out[eng] = {"status": r.get("status"), "chance": r.get("chance"), "eddy": r.get("eddy")}
    return out


EARLY = os.environ.get("WADDELL_EARLY", "on")          # "off" goes back to the station rules before 9:15
LATER = os.environ.get("WADDELL_LATER", "on")          # "off" goes back to the station rules after 12:30
EARLY_WORDS = {
    "early": ("Early call", "From the 5am forecast. The 9:15 call adds live wind, pressure and fog readings."),
    "last_night": ("Last night's call", "Last night's forecast for today. The early call updates it around 6:30am.")}


def confirm(last, now):
    """(headline words, sentence) comparing the early call with last night's; the words are None when the usual
    ones will do. User, 2026-12-22: the early call is there "to confirm overnight forecast is still looking good"."""
    if not last:
        return None, None
    was, is_, move = last["status"], now["status"], f"last night {last['chance']}%, now {now['chance']}%"
    if was == is_:
        return {"green": ("Still looking good", f"Confirms last night's forecast ({move})."),
                "orange": ("Still undecided", f"No clearer than last night ({move})."),
                "red": ("Still unlikely", f"Same as last night's forecast ({move}).")}[is_]
    rank = {"red": 0, "orange": 1, "green": 2}
    up = rank[is_] > rank[was]
    if (now["chance"] > last["chance"]) != up:          # the two calls have their own cutoffs, so these can disagree
        better = weaker = "Updates"
    else:
        better, weaker = "Better than", "Weaker than"
    if up:
        return ("Now likely on today" if is_ == "green" else "Looking better, still undecided"), f"{better} last night's forecast ({move})."
    return ("No longer likely" if is_ == "red" else "Less certain than last night"), f"{weaker} last night's forecast ({move})."


def _early(s, now_pt, w2):
    """Before the 9:15 call (or if it failed), today's call from the forecast alone. Returns the source used.

    It never talks over live wind: if the station rules say it is already blowing, they keep the page."""
    src, res = s.get("before_nine") or (None, None)
    m = (res or {}).get("model") or {}
    if EARLY != "on" or src not in EARLY_WORDS or not m.get("status") or res.get("date") != str(now_pt.date()) or w2.get("go_met"):
        return "rules"
    label, note = EARLY_WORDS[src]
    words = HEADLINE[m["status"]]
    if src == "early":
        head, said = confirm(res.get("last_night"), m)
        words = head or words
        note = f"{said} {note}" if said else note
    for k in ("backtest_2026_may_aug", "if_condition"):
        w2.pop(k, None)
    w2["timing"] = _timing(s, now_pt, "before")
    w2.update(status=m["status"], chance_pct=m["chance"], engine=src, call_note=note,
              headline=f"{label}: {words[0].lower()}{words[1:]} · {m['chance']}% chance",
              chance_basis="trained on 6 summers, checked against real outcomes",
              kind="Trained model, forecast only (6 summers of Bluff data)", accuracy=ndf2.record(m["variant"]))
    if s.get("default_model", "WWF-WFM-2") == "WWF-WFM-2":
        s["status"], s["headline"] = w2["status"], w2["headline"]
    s["active_engine"] = src
    return src


def _timing(s, now_pt, key):
    t = s.get("timing") or {}
    return (t.get(key) or {}).get("text") if t.get("date") == str(now_pt.date()) else None


SOUTH_HEAD = "Experts only: south storm wind"


def _south(s, now_pt, w2):
    """A likely south-wind day in winter: its own call, never green, with the safety text (user, 2026-12-23: "good to
    know + extra info"). It gives way to a northwest green and to the live SW call, and after 3pm it stays only while
    the stations still read southerly. Returns True if it took the page."""
    r, nw, rule = s.get("south_today") or {}, s.get("winter_today") or {}, w2.get("headline") or ""
    if WINTER != "on" or r.get("status") != "green" or nw.get("status") == "green" or w2.get("status") == "green" or rule.startswith("Experts only") \
            or now_pt >= models.sunset_pt(now_pt.date()) or (now_pt.hour >= 15 and not rule.startswith("Southerly")):
        return False
    info, rec = timing.south_info(r)
    w2.update(status="orange", chance_pct=r["chance"], engine="winter", go_met=False, headline=f"{SOUTH_HEAD} · {r['chance']}% chance",
              chance_basis="trained on five winters", kind="Trained winter model, south wind", summary=info, timing=info,
              if_condition=timing.SOUTH_SAFETY, call_note=f"Stations right now: {rule}.", accuracy=rec, untested=WINTER_NOTE)
    if s.get("default_model", "WWF-WFM-2") == "WWF-WFM-2":
        s["status"], s["headline"] = w2["status"], w2["headline"]
    s["active_engine"] = "winter"
    return True


def _south_note(r):
    if (r or {}).get("status") not in ("green", "orange"):
        return None
    return f"South storm wind is also {'likely' if r['status'] == 'green' else 'possible'} ({r['chance']}% chance): experts only."


WINTER = os.environ.get("WADDELL_WINTER", "on")        # "off" goes back to the winter station rules and NDF-1
WINTER_NOTE = "Winter model is new: tested on five past winters, not yet on live days."
WINTER_WORDS = {"green": "Clearing wind likely today", "orange": "Clearing wind possible today", "red": "Unlikely today"}


def _winter(s, now_pt, w2):
    """Winter: the trained winter call from midnight to 3pm, then the station rules as before.

    The station rules' own green at 9 and 11am was good on only 5 of 14 days the model called undecided, so before
    1pm it does not overrule the model. From 1pm, when the wind is due, a live green leads unless the model is red;
    then the two disagree and the day shows as undecided."""
    if _south(s, now_pt, w2):
        return "winter"
    r = s.get("winter_today")
    if WINTER != "on" or not (r or {}).get("status") or now_pt.hour >= 15:
        return "rules"
    live, rule = w2.get("status") == "green", w2.get("headline")
    if (rule or "").startswith("Experts only"):         # SSW/SW frontal wind: this model only knows northwest days
        return "rules"
    if live and now_pt.hour >= 13 and r["status"] != "red":
        return "rules"
    clash = live and r["status"] == "red"
    w2.update(status="orange" if clash else r["status"], chance_pct=r["chance"], engine="winter", go_met=live and r["status"] == "green",
              headline=("Stations look good, forecast disagrees" if clash else WINTER_WORDS[r["status"]]) + f" · {r['chance']}% chance",
              chance_basis="trained on five winters", kind="Trained winter model",
              summary=f"Chance of 2+ rideable hours of northwest clearing wind today, from the {'9am' if r['kind'] == 'day' else 'last evening'} forecast run.",
              call_note=f"Stations right now: {rule}.", accuracy=hybrid.winter_record(r["kind"]), untested=WINTER_NOTE, timing=_south_note(s.get("south_today")))
    if (w2.get("if_condition") or "").startswith("Turns green"):      # the rules' own trigger, not this call's
        w2.pop("if_condition")
    if s.get("default_model", "WWF-WFM-2") == "WWF-WFM-2":
        s["status"], s["headline"] = w2["status"], w2["headline"]
    s["active_engine"] = "winter"
    return "winter"


def _south_card(card, w, r):
    """The south call or note on tomorrow's winter card."""
    lbl = card["headline"].split(":")[0]
    if r.get("status") == "green" and w["status"] != "green":
        info, rec = timing.south_info(r)
        card.update(status="orange", chance_pct=r["chance"], headline=f"{lbl}: experts only, south storm wind · {r['chance']}% chance",
                    summary=info, if_condition=timing.SOUTH_SAFETY, calibration=rec, timing=None)
    else:
        card["timing"] = _south_note(r)


def _winter_card(card, w):
    """Turn NDF-2's card into the winter model's call. Its summer figures do not apply, so they all go."""
    word = {"green": "clearing wind likely", "orange": "clearing wind possible", "red": "probably not"}[w["status"]]
    lbl = card["headline"].split(":")[0]
    card.update(winter=True, status=w["status"], chance_pct=w["chance"], headline=f"{lbl}: {word} · {w['chance']}% chance",
                kind="Next-day forecast (evening), winter model", chance_basis="trained on five winters",
                summary=f"{w['chance']}% chance of 2+ rideable hours of northwest clearing wind {lbl.lower()}, from this afternoon's forecast run.",
                checks=[c for c in card.get("checks") or [] if c.get("id") == "forecast"], calibration=hybrid.winter_record("evening"), check_back="10:30 AM", untested=WINTER_NOTE)


def _later(s, now_pt, w2):
    """From 12:30 until an hour before sunset, when it is not blowing: will it still turn on? (later.py)"""
    r = s.get("later")
    hour = now_pt.hour + now_pt.minute / 60
    left = (models.sunset_pt(now_pt.date()) - now_pt).total_seconds() / 3600
    if LATER != "on" or not r or w2.get("go_met") or hour > 18.5 or left < 1:
        return "rules"
    w2.pop("if_condition", None)
    w2["timing"] = timing.still_ahead((s.get("timing") or {}).get("nine"), hour) if (s.get("timing") or {}).get("date") == str(now_pt.date()) and r["status"] != "red" else None
    w2.update(status=r["status"], chance_pct=r["chance"], engine="later",
              headline=f"Quiet now: {later.WORDS[r['status']]} · {r['chance']}% chance",
              chance_basis="from six summers at this time of day",
              call_note="It is not blowing right now. This is the chance of at least one more rideable hour before 7:30pm, updated every 15 minutes.",
              kind="Trained model, rest of today (6 summers of Bluff data)", accuracy=later.record(r["variant"]))
    if s.get("default_model", "WWF-WFM-2") == "WWF-WFM-2":
        s["status"], s["headline"] = w2["status"], w2["headline"]
    s["active_engine"] = "later"
    return "later"


def _outlook(s, now_pt, w2):
    """The "Rest of today" chips from the trained window models, so they agree with the call above them.
    Before the 9:15 call those models have not run; show no chips rather than the station rules' guess."""
    if w2.get("engine") in ("early", "last_night"):
        w2["outlook"] = []
        return
    calls = (s.get("summer_calls") or {}).get("calls") or {}
    last = next((calls[c] for c in ("evening", "afternoon", "midday", "morning") if calls.get(c)), None)
    if not last or (s.get("summer_calls") or {}).get("date") != str(now_pt.date()):
        if w2.get("engine"):                # a trained call is leading: no chips beats contradicting ones
            w2["outlook"] = []
        return
    out = []
    for wid, a, b, label in Z.WINDOWS:
        v = (last["windows"] or {}).get(wid)
        if not v or b <= now_pt.hour + now_pt.minute / 60:
            continue
        ride, raw = v["rideable_pct"], max(sum(v["probs"][k] for k in ("light", "normal", "nuking")), 1)
        z = {k: round(v["probs"][k] / raw * ride) for k in ("light", "normal", "nuking")}      # split the checked chance
        z["none"] = 100 - ride
        likely = "none" if ride < 50 else max(("light", "normal", "nuking"), key=lambda k: z[k])
        out.append({"window": wid, "label": label, **z, "rideable_pct": ride, "likely": likely, "likely_label": Z.ZONE_LABEL[likely]})
    w2["outlook"] = out


def apply(s, now_pt, engine=None):
    """Put the right trained call on the page for this hour, then make the window chips match it."""
    used = _apply(s, now_pt, engine)
    w2 = (s.get("models") or {}).get("WWF-WFM-2") or {}
    if (engine or ACTIVE_ENGINE) in ML_ENGINES and w2.get("mode") != "winter" and now_pt < models.sunset_pt(now_pt.date()):
        _outlook(s, now_pt, w2)
    return used


def _apply(s, now_pt, engine=None):
    """If a trained engine is active and has today's call, it drives the WFM-2 day call in the morning window.
    Returns the engine actually used."""
    engine = engine or ACTIVE_ENGINE
    s["engines"] = summary(s)
    s["active_engine"] = "rules"
    if engine not in ML_ENGINES:
        return "rules"
    w2 = (s.get("models") or {}).get("WWF-WFM-2")
    r = ((s.get("summer_ml") or {}).get("models") or {}).get(ML_ENGINES[engine])
    if engine == "ml_hybrid" and not r:
        r = ((s.get("summer_ml") or {}).get("models") or {}).get("base")
    if not w2:
        return "rules"
    if w2.get("mode") == "winter":
        return _winter(s, now_pt, w2)
    mins = now_pt.hour * 60 + now_pt.minute
    if mins < 9 * 60 + 15 or (not r and mins < 12 * 60 + 30):
        return _early(s, now_pt, w2)
    if mins >= 12 * 60 + 30:
        return _later(s, now_pt, w2)
    status = r["status"]
    head = HEADLINE[status] + (": eddy morning" if r.get("eddy") and status == "orange" else "")
    w2.update(status=status, chance_pct=r["chance"], headline=f"{head} · {r['chance']}% chance",
              chance_basis="trained model (6 summers), chance checked against real outcomes", engine=engine)
    # The rules' own notes said "Not called yet" and, on a Half Moon Bay southerly, "14% of such days":
    # neither belongs under a call that has been made.
    w2["timing"] = _timing(s, now_pt, "nine")
    w2["call_note"] = "Called at 9:15 from live readings and the latest forecast. From 12:30 the page follows the live wind."
    if r.get("second") and r.get("main_status") != status:
        w2["call_note"] = ("A second set of models " + ("is confident on a day the main model could not call. " if status == "green"
                           else "says the opposite of the main model, so this stays undecided. ")) + w2["call_note"]
    if not r.get("eddy"):
        w2.pop("if_condition", None)
    # The station-rule path set `backtest_2026_may_aug` on this same dict. Leaving it there
    # showed the fallback's 2026 figure under the trained model's call, attributed to the
    # wrong engine. Replace it with this engine's own generated figure.
    w2.pop("backtest_2026_may_aug", None)
    w2["accuracy"] = accuracy.line("trained_model", now_pt, eddy=bool(r.get("eddy")))
    # Undecided days get one instruction instead of a shrug (user, 2026-12-20): what to watch,
    # when, and the number that moves it. Every figure is generated (waddell/watch_item.json);
    # the helpers return None if the artifact is missing, and the call itself is untouched.
    if status == "orange":
        w2["watch_odds"], w2["watch"] = watch.odds(), watch.line()
        w2["watch_detail"], w2["watch_target"] = watch.detail(), watch.target()
        w2["watch_below"] = watch.below()
        up = s.get("upwind_nw") or {}
        if up.get("nw") and up.get("date") == str(now_pt.date()):
            w2["upwind"] = UPWIND_LINE
    w2.update(kind="Trained model (6 summers of Bluff data)")   # name stays WWF-WFM-2: riders see one model,
    # whichever engine is behind it. Which engine ran is in `active_engine` in the log, not in the rider-facing name.
    if s.get("default_model", "WWF-WFM-2") == "WWF-WFM-2":
        s["status"], s["headline"] = w2["status"], w2["headline"]
    s["active_engine"] = engine
    return engine


# ---------------------------------------------------------------- evening call: NDF-2 leads, NDF-1 stays
NDF2_ENGINE = os.environ.get("WADDELL_NDF_ENGINE", "ndf2")   # "ndf1" puts the old formula back in charge


def apply_ndf2(s, now_pt, res, engine=None):
    """Add WWF-NDF-2's card and, in season, make it the default evening model. Returns what leads.

    Approved by the user 2026-12-22. Two things this deliberately does NOT do:
      * It does not remove or alter WWF-NDF-1. Both cards are served and both keep logging, so they
        can be compared on live evenings through the beta season. The three-version rule was dropped
        by the user the same day, so there is no cap on challengers running alongside.
      * Its SUMMER model does not lead in winter. There the card carries the winter model (hybrid.winter),
        which missed 3 of 54 good winter days against NDF-1's 9 and can call a green. With no winter
        result, NDF-1 keeps the default.
    """
    engine = engine or NDF2_ENGINE
    s["ndf_engine"] = "ndf1"
    card = models.ndf2_card(res, now_pt) if res else None
    if not card:
        return "ndf1"
    if s.get("mode") == "winter":
        w = s.get("winter_next") or {}
        if WINTER == "on" and w.get("status") and w.get("date") == card.get("forecast_date"):
            _winter_card(card, w)
            r = s.get("south_next") or {}
            if r.get("date") == w["date"]:
                _south_card(card, w, r)
        else:
            card["untested"] = "Trained on April to September only. Its winter calls have not been checked."
    elif res.get("date") == card.get("forecast_date"):
        card["timing"] = ((s.get("timing") or {}).get("next") or {}).get("text")
    s.setdefault("models", {})[card["id"]] = card
    s["engines"] = {**(s.get("engines") or {}),
                    "ndf2": {"status": card["status"], "chance": card["chance_pct"]}}
    if engine != "ndf2" or (s.get("mode") == "winter" and not card.get("winter")):
        return "ndf1"
    s["ndf_engine"] = "ndf2"
    if now_pt >= models.sunset_pt(now_pt.date()):
        s["default_model"] = card["id"]
    return "ndf2"
