"""Start times, second-look reds and winter south wind (waddell/timing.py). They sit beside the call and must never move it."""
from datetime import date, datetime

import pytest

import monitor
from test_hybrid import _w, at, feats, grid, nine9
from waddell import engines as ENG, hybrid as HY, models, timing as TM

pytestmark = pytest.mark.skipif(not TM.bundle(), reason="no bundle")
T = {"look_days": 96, "look_good": 16, "red_days": 440, "red_good": 22}


def test_the_words_fit_the_call():
    assert TM.words("green", 11, 13.5, None, T) == "Likely starts between 11am and 1:30pm."
    assert TM.words("green", 10, 12, None, T) == "Likely starts by 12pm."
    assert TM.words("orange", 14, 17, None, T).startswith("If it comes")
    w = TM.words("red", 14.5, 18, True, T); assert "1 in 6 days" in w and "between 2:30pm and 6pm" in w and "Look again around 2:30pm" in w
    assert TM.words("red", 14, 17, False, T) == "A firm no: only 6 of 344 past days like this turned good."
    assert TM.words("red", 14, 17, None, T) is None              # a forecast run is missing: say nothing


def test_every_trained_column_exists_live_and_a_missing_forecast_says_nothing():
    f = feats()
    for k, pre in (("evening", "ev_"), ("early", "a5_")):
        assert set(TM.bundle()[k]["columns"]) <= set(HY.run_row(pre, f)) | {"doy"}
        r = TM.start(k, f, "green", .9); assert 10 <= r["lo"] < r["hi"] <= 19
        assert TM.start(k, {"doy": 100.0}, "green", .9) is None and TM.start(k, f, None, .9) is None
    from waddell import summer_ml
    import joblib
    live = {c for v in joblib.load(summer_ml.MODEL_FILE)["variants"].values() for c in v["columns"]}
    assert set(TM.bundle()["nine"]["columns"]) <= live


def test_the_second_look_line_follows_the_averaged_chance_and_only_on_reds():
    f, look = feats(), TM.bundle()["early"]["look"]
    assert TM.start("early", f, "red", look + .01)["look"] is True and TM.start("early", f, "red", look - .001)["look"] is False
    assert TM.start("early", f, "red", None)["look"] is None and TM.start("early", f, "orange", .5)["look"] is None


def _summer(status, key="nine", hour=9, text="Likely starts by 12pm."):
    m = {"status": status, "chance": 50, "raw_chance": 50, "eddy": False}
    return {"mode": "summer", "default_model": "WWF-WFM-2", "status": "orange", "headline": "x", "summer_ml": {"models": {"base": m, "hybrid": m}},
            "timing": {"date": "2026-07-01", key: {"lo": 14.0, "hi": 17.0, "look": status == "red" or None, "text": text}},
            "models": {"WWF-WFM-2": {"mode": "summer", "status": "orange", "headline": "x"}}}


def test_timing_shows_beside_the_call_and_never_changes_it():
    n = datetime(2026, 7, 1, 10, 0, tzinfo=models.PT)
    for st in ("green", "orange", "red"):
        a, b = _summer(st), _summer(st); b["timing"] = None; ENG.apply(a, n, "ml_hybrid"); ENG.apply(b, n, "ml_hybrid")
        assert (a["status"], a["headline"]) == (b["status"], b["headline"]) and a["models"]["WWF-WFM-2"]["timing"] == "Likely starts by 12pm." and not b["models"]["WWF-WFM-2"]["timing"]
    s = _summer("red"); s["timing"]["date"] = "2026-06-30"; ENG.apply(s, n, "ml_hybrid"); assert s["models"]["WWF-WFM-2"]["timing"] is None       # yesterday's


def test_after_1230_the_afternoon_model_has_the_word():
    n = datetime(2026, 7, 1, 13, 0, tzinfo=models.PT)
    for st, shown in (("orange", True), ("red", False)):
        s = _summer("red"); s["later"] = {"status": st, "chance": 30, "variant": "full"}; assert ENG.apply(s, n, "ml_hybrid") == "later"
        assert bool(s["models"]["WWF-WFM-2"]["timing"]) is shown
    assert TM.still_ahead({"lo": 14.0, "hi": 17.0, "look": None}, 16.75) is None


W9 = lambda **k: HY.winter_block(grid(**k), "w9_")
SOUTH = {"status": "green", "chance": 88, "kind": "day", "dir_deg": 165, "mph": 24}


def test_the_south_model_knows_its_direction():
    d = date(2026, 12, 20); on = TM.south(d, None, W9(spd=24, deg=165, dp=-1.0)); nw = TM.south(d, None, W9(spd=24, deg=310)); calm = TM.south(d, None, W9(spd=4, deg=165))
    assert on["status"] == "green" and on["dir_deg"] == 165 and on["mph"] == 28 and nw["status"] == "red" and calm["status"] == "red"
    assert TM.south(d, None) is None and TM.south(d, {"doy": 1.0}) is None


def test_a_likely_south_day_is_experts_only_never_green_and_sends_no_alert():
    s = _w("red", 2, headline="Southerly: Waddell's off."); s["south_today"] = SOUTH
    assert ENG.apply(s, at(9)) == "winter" and s["status"] == "orange" and s["headline"] == "Experts only: south storm wind · 88% chance"
    m = s["models"]["WWF-WFM-2"]; assert "SSE" in m["timing"] and "10 ft or more" in m["timing"] and "self-rescuing" in m["if_condition"] and "does not say the day was rideable" in m["timing"] and not m["go_met"]
    assert monitor.alerts_wfm2(s, {"stage1_fired": False, "stage2_fired": False, "stage2b_fired": False}, at(9)) is None


def test_south_gives_way_to_a_northwest_green_live_wind_and_a_changed_afternoon():
    s = _w("green", 80); s["south_today"] = SOUTH; ENG.apply(s, at(9)); assert s["status"] == "green" and "South storm wind is also likely" in s["models"]["WWF-WFM-2"]["timing"]
    s = _w("orange", 30, "green", "Clearing wind is on"); s["south_today"] = SOUTH; ENG.apply(s, at(14)); assert s["status"] == "green"
    s = _w("red", 2); s["south_today"] = SOUTH; assert ENG.apply(s, at(15)) == "rules"
    s = _w("red", 2, headline="Southerly: Waddell's off."); s["south_today"] = SOUTH; assert ENG.apply(s, at(15)) == "winter" and s["status"] == "orange"
    s = _w("red", 2); s["south_today"] = {**SOUTH, "status": "orange", "chance": 25}; ENG.apply(s, at(9)); assert s["status"] == "red" and "possible (25%" in s["models"]["WWF-WFM-2"]["timing"]


def test_tomorrows_south_card():
    res = {"date": "2026-12-21", "features_present": 57, "features_total": 57, "hrrr_run": "x", "model": {"status": "red", "chance": 3, "missing": []}}
    s = {"mode": "winter", "default_model": "WWF-NDF-1", "winter_next": {"date": "2026-12-21", "status": "red", "chance": 4}, "south_next": {**SOUTH, "kind": "eve", "date": "2026-12-21"}}
    ENG.apply_ndf2(s, at(19), res); c = s["models"]["WWF-NDF-2"]; assert c["status"] == "orange" and c["headline"].startswith("Tomorrow: experts only") and "self-rescuing" in c["if_condition"]


def test_the_live_wiring_survives_an_empty_run():
    s = {"mode": "summer"}; monitor.attach_hybrid(s, {}, datetime(2026, 7, 1, 10, 0, tzinfo=models.PT)); assert s["timing"]["nine"] is None
    s = {"mode": "winter"}; monitor.attach_hybrid(s, {}, at(9)); assert not s.get("south_today")


def test_the_9am_run_reaches_the_winter_and_south_calls(monkeypatch):
    """Until 2026-12-23 11am the arrival check used the wrong key, so the 9am run was fetched and thrown away every time.
    Goes through fetch_run itself, so the row labels are the real ones."""
    import hrrr_history as HR
    from waddell import ndf2
    full = lambda fh: [{"kind": "eve", "valid_pt": ndf2.VTS[fh - 4], "point": p, **r} for (vt, p), r in grid(spd=22, deg=165).items() if vt == ndf2.VTS[fh - 4]]
    monkeypatch.setattr(HR, "decode", lambda b: b); monkeypatch.setattr(HR, "rows_for", lambda v, d, kind, t: full(v)); monkeypatch.setattr(HR, "fetch", lambda run, fh, **k: fh)
    st = {"last_night": {"date": "2026-12-20", "winter": HY.winter_block(grid(), "w0_")}}
    s = {"mode": "winter"}; monitor.attach_hybrid(s, st, at(10, 30))
    assert s["winter_today"]["kind"] == "day" and s["south_today"]["kind"] == "day" and st["winter9"]["date"] == "2026-12-20"
    monkeypatch.setattr(HR, "fetch", lambda run, fh, **k: fh if fh < 7 else None)          # 4pm not out yet: keep waiting
    st.pop("winter9"); s = {"mode": "winter"}; monitor.attach_hybrid(s, st, at(10, 30)); assert s["winter_today"]["kind"] == "evening" and "winter9" not in st
