"""Engine switch: which engine drives the day call riders see. Riders never pick a model; we flip one setting.

Engines (all run on every update and are logged, so they can be compared on real days):
    rules      the live WFM-2 station rules (default)
    ml_base    trained summer model, 9am call
    ml_band    trained summer model + band closeness
    ml_plain   the 9am model before marine-layer depth, sunlight and visibility were added (2026-12-22)
    ml_analog  trained summer model, past years weighted by how much they resemble this season so far

To switch: set ACTIVE_ENGINE below (or the WADDELL_ENGINE environment variable in the workflow). Nothing changes on
riders' phones except the call itself.

Scope today: a trained engine drives the morning call (9:15 until the 12:30 midday call) in season; the rest of the
day stays on the rules until the window engines are wired the same way. Winter mode always uses the rules (the trained
engines are summer models).

The EVENING call is switched separately, by WADDELL_NDF_ENGINE / apply_ndf2 below: WWF-NDF-2, the
trained evening model, leads from sunset in season (user's approval, 2026-12-22), with WWF-NDF-1
kept alongside as a card and in the log. Winter evenings stay with NDF-1 for the same reason winter
days stay with the rules.
"""
import os

from . import accuracy, models, watch

ACTIVE_ENGINE = os.environ.get("WADDELL_ENGINE", "ml_base")   # 2026-12-11: the trained model drives the morning call; "rules" = the station-rules fallback
ML_ENGINES = {"ml_base": "base", "ml_band": "band", "ml_analog": "analog", "ml_plain": "plain"}
HEADLINE = {"green": "Likely on today", "orange": "Could go either way", "red": "Unlikely today"}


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


def apply(s, now_pt, engine=None):
    """If a trained engine is active and has today's call, it drives the WFM-2 day call in the morning window.
    Returns the engine actually used."""
    engine = engine or ACTIVE_ENGINE
    s["engines"] = summary(s)
    s["active_engine"] = "rules"
    if engine not in ML_ENGINES:
        return "rules"
    w2 = (s.get("models") or {}).get("WWF-WFM-2")
    r = ((s.get("summer_ml") or {}).get("models") or {}).get(ML_ENGINES[engine])
    if not w2 or not r or w2.get("mode") == "winter":
        return "rules"
    mins = now_pt.hour * 60 + now_pt.minute
    if not (9 * 60 + 15 <= mins < 12 * 60 + 30):
        return "rules"
    status = r["status"]
    head = HEADLINE[status] + (": eddy morning" if r.get("eddy") and status == "orange" else "")
    w2.update(status=status, chance_pct=r["chance"], headline=f"{head} · {r['chance']}% chance",
              chance_basis="trained model (6 summers), chance checked against real outcomes", engine=engine)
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
      * It does not lead in WINTER. NDF-2 is trained on Apr-Sep days only; putting it in charge of a
        December evening would be an out-of-season model making a rider-facing call. In winter its
        card is still added and still logged -- so the comparison data accumulates -- but NDF-1
        keeps the default, exactly as the trained 9am engines leave winter to the rules.
    """
    engine = engine or NDF2_ENGINE
    s["ndf_engine"] = "ndf1"
    card = models.ndf2_card(res, now_pt) if res else None
    if not card:
        return "ndf1"
    if s.get("mode") == "winter":
        card["untested"] = "Trained on April to September only. Its winter calls have not been checked."
    s.setdefault("models", {})[card["id"]] = card
    s["engines"] = {**(s.get("engines") or {}),
                    "ndf2": {"status": card["status"], "chance": card["chance_pct"]}}
    if engine != "ndf2" or (s.get("mode") == "winter"):
        return "ndf1"
    s["ndf_engine"] = "ndf2"
    if now_pt >= models.sunset_pt(now_pt.date()):
        s["default_model"] = card["id"]
    return "ndf2"
