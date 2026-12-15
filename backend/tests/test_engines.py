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
