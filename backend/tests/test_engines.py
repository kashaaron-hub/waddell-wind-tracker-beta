from datetime import datetime
from zoneinfo import ZoneInfo

from waddell import engines as ENG

PT = ZoneInfo("America/Los_Angeles")


def _s(mode="summer"):
    return {"default_model": "WWF-WFM-2", "status": "orange", "headline": "rules",
            "models": {"WWF-WFM-2": {"status": "orange", "headline": "rules", "chance_pct": 50, "mode": mode}},
            "summer_ml": {"models": {"base": {"status": "green", "chance": 88, "eddy": False},
                                     "analog": {"status": "orange", "chance": 40, "eddy": True}}}}


def test_rules_by_default_and_all_engines_logged():
    s = _s()
    assert ENG.apply(s, datetime(2026, 7, 1, 10, 0, tzinfo=PT), "rules") == "rules"
    assert s["status"] == "orange" and set(s["engines"]) == {"rules", "ml_base", "ml_analog"}


def test_trained_engine_drives_morning_call_only():
    s = _s()
    assert ENG.apply(s, datetime(2026, 7, 1, 10, 0, tzinfo=PT), "ml_base") == "ml_base"
    assert s["status"] == "green" and s["models"]["WWF-WFM-2"]["chance_pct"] == 88 and "88%" in s["headline"]
    s = _s()
    assert ENG.apply(s, datetime(2026, 7, 1, 14, 0, tzinfo=PT), "ml_base") == "rules" and s["status"] == "orange"
    s = _s()
    ENG.apply(s, datetime(2026, 7, 1, 10, 0, tzinfo=PT), "ml_analog")
    assert s["headline"].startswith("Could go either way: eddy morning")


def test_winter_always_rules():
    s = _s("winter")
    assert ENG.apply(s, datetime(2026, 12, 7, 10, 0, tzinfo=PT), "ml_base") == "rules"


def test_trained_engine_replaces_the_fallbacks_accuracy_line():
    """The station-rule path sets backtest_2026_may_aug on the same dict. It used to survive
    the handover, so the trained model's call carried the fallback's 2026 figure."""
    s = _s()
    s["models"]["WWF-WFM-2"]["backtest_2026_may_aug"] = "9am rule right 83% · caught 83%"
    ENG.apply(s, datetime(2026, 7, 1, 10, 0, tzinfo=PT), "ml_base")
    w2 = s["models"]["WWF-WFM-2"]
    assert "backtest_2026_may_aug" not in w2
    assert "summer thermal" in w2["accuracy"] and "greens" in w2["accuracy"]   # its own figure, not the fallback's
    assert "9am rule" not in w2["accuracy"]


def test_eddy_morning_track_record_follows_the_engines_own_eddy_flag():
    s = _s()
    ENG.apply(s, datetime(2026, 7, 1, 10, 0, tzinfo=PT), "ml_analog")
    assert "Never called green" in s["models"]["WWF-WFM-2"]["accuracy"]


# ---------------------------------------------------------------- before 9:15 (user, 2026-12-22)
def _early(src="early", status="green", chance=88, date="2026-07-01", **w2):
    s = _s()
    s["models"]["WWF-WFM-2"].update({"call_note": "Not called yet", "if_condition": "14%", "go_met": False, **w2})
    s["before_nine"] = (src, {"date": date, "model": {"status": status, "chance": chance, "variant": "early" if src == "early" else "blend"}})
    return s


def at(h, m=0):
    return datetime(2026, 7, 1, h, m, tzinfo=PT)


def test_the_early_call_leads_until_915_then_the_9am_model_does():
    s = _early()
    assert ENG.apply(s, at(6, 30), "ml_base") == "early"
    w = s["models"]["WWF-WFM-2"]
    assert s["headline"] == "Early call: likely on today · 88% chance" and s["status"] == "green"
    assert "9:15" in w["call_note"] and "if_condition" not in w and "watch_odds" not in w and "greens were right" in w["accuracy"]
    assert ENG.apply(_early(), at(9, 14), "ml_base") == "early"
    s = _early(status="red")
    assert ENG.apply(s, at(9, 15), "ml_base") == "ml_base" and s["status"] == "green"
    assert "Not called yet" not in s["models"]["WWF-WFM-2"]["call_note"]


def test_last_nights_forecast_covers_the_night_and_is_named_as_such():
    s = _early("last_night")
    assert ENG.apply(s, at(3), "ml_base") == "last_night" and s["headline"].startswith("Last night's call: likely on today")


def test_the_early_call_steps_in_if_the_9am_model_fails_but_not_after_1230():
    s = _early(); s["summer_ml"] = None
    assert ENG.apply(s, at(10), "ml_base") == "early"
    s = _early(); s["summer_ml"] = None
    assert ENG.apply(s, at(13), "ml_base") == "rules"


def test_the_early_call_never_overrides_live_wind_winter_or_another_day():
    assert ENG.apply(_early(go_met=True), at(8), "ml_base") == "rules"
    assert ENG.apply(_early(date="2026-07-02"), at(8), "ml_base") == "rules"
    assert ENG.apply(_early(mode="winter"), at(8), "ml_base") == "rules"
    s = _early(); s["before_nine"] = (None, {"model": None})
    assert ENG.apply(s, at(8), "ml_base") == "rules" and s["status"] == "orange"


def test_a_green_forecast_is_not_an_alert_that_it_is_blowing():
    """Until 2026-12-22 a green 9:15 call counted as wind: at about 10:15 it would have texted "get out there"."""
    import monitor
    fresh = {"stage1_fired": False, "stage2_fired": False, "stage2b_fired": False, "wfm2_green_runs": 4}
    s = {**_early(), "buoy": {"speed_kt": 9, "direction_deg": 310}}
    ENG.apply(s, at(6, 30), "ml_base")
    assert monitor.alerts_wfm2(s, dict(fresh), at(8, 30)) is None          # the early call sends nothing
    s = {**_early(), "buoy": {"speed_kt": 9, "direction_deg": 310}}
    ENG.apply(s, at(10, 15), "ml_base")
    key, text = monitor.alerts_wfm2(s, dict(fresh), at(10, 15))
    assert key == "stage1_fired" and "88% chance" in text and "get out there" not in text
    assert monitor.alerts_wfm2(s, dict(fresh, stage1_fired=True), at(10, 30)) is None
    s["models"]["WWF-WFM-2"]["go_met"] = True
    assert monitor.alerts_wfm2(s, dict(fresh, stage1_fired=True), at(11))[0] == "stage2_fired"


def test_the_early_call_says_whether_last_nights_forecast_still_holds():
    want = {("green", "green"): "still looking good", ("green", "orange"): "less certain than last night", ("green", "red"): "no longer likely",
            ("orange", "green"): "now likely on today", ("orange", "orange"): "still undecided", ("orange", "red"): "no longer likely",
            ("red", "green"): "now likely on today", ("red", "orange"): "looking better, still undecided", ("red", "red"): "still unlikely"}
    for (was, now), words in want.items():
        s = _early(status=now, chance=70)
        s["before_nine"][1]["last_night"] = {"status": was, "chance": 60}
        ENG.apply(s, at(6, 45), "ml_base")
        assert s["headline"] == f"Early call: {words} · 70% chance"
        assert "last night 60%, now 70%" in s["models"]["WWF-WFM-2"]["call_note"]
    s = _early()                                            # last night's run missing: the plain wording, no comparison
    s["before_nine"][1]["last_night"] = None
    ENG.apply(s, at(6, 45), "ml_base")
    assert s["headline"] == "Early call: likely on today · 88% chance"
    assert ENG.confirm({"status": "orange", "chance": 72}, {"status": "green", "chance": 70})[1].startswith("Updates last night's")
    assert ENG.confirm({"status": "orange", "chance": 60}, {"status": "green", "chance": 80})[1].startswith("Better than last night's")
    assert ENG.confirm({"status": "green", "chance": 80}, {"status": "orange", "chance": 60})[1].startswith("Weaker than last night's")
