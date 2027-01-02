"""The hybrid calls (waddell/hybrid.py): a second model may help, and may never quietly break a call."""
import math
from datetime import date, datetime

import numpy as np
import pytest

from waddell import engines as ENG, hybrid as HY, ndf2
from waddell.models import PT

pytestmark = pytest.mark.skipif(not HY.bundle(), reason="no bundle")
PTS = ["anonuevo_off", "b46012", "b46026", "b46042", "hmb", "modesto", "ridge", "sac", "salinas", "sfo", "sjc", "waddell", "waddell_off"]


def grid(spd=18.0, deg=315.0, dp=0.0):
    return {(vt, p): {"spd_kt": spd, "dir_deg": deg, "mslp_mb": 1015.0 + dp * i, "t_f": 60.0, "pbl_ft": 900, "solar_wm2": 700.0, "vis_mi": 10.0}
            for i, vt in enumerate(ndf2.VTS) for p in PTS}


def feats(d=date(2026, 7, 15), **k):
    return ndf2.features({("eve", vt, p): r for (vt, p), r in grid(**k).items()}, d)


def main(status, chance=50, **k): return {"status": status, "chance": chance, "raw_chance": chance, **k}


def nine9(f): return {"doy": f["doy"], **HY.run_row("", f)}


def _nine_bundle():
    import joblib
    from waddell import summer_ml
    return joblib.load(summer_ml.MODEL_FILE)


def test_storing_an_input_as_text_does_not_move_the_call():
    f = HY.winter_block(grid(spd=13.7, deg=303, dp=.3), "w0_"); d = date(2026, 12, 20)
    near = {k: v if v != v else float(np.nextafter(v, 1e9)) for k, v in f.items()}
    assert HY.winter(d, f) == HY.winter(d, near) == HY.winter(d, {k: None if v != v else round(v, 6) for k, v in f.items()})


def second(monkeypatch, p): monkeypatch.setattr(HY, "_avg", lambda members, row, more=(): p)


def test_a_second_opinion_only_greens_hard_days_and_takes_back_contradictions(monkeypatch):
    f = feats(); call = lambda m: HY.nine(m, nine9(f), f, f)["status"]
    second(monkeypatch, .97)
    assert call(main("orange")) == "green" and call(main("green", 90)) == "green"
    assert call(main("red", 5)) == "orange"
    assert call(main("orange", eddy=True)) == "orange"            # never green on an eddy morning
    second(monkeypatch, .01)
    assert call(main("orange")) == "orange"                       # it may not turn a hard day red
    assert call(main("green", 90)) == "orange" and call(main("red", 5)) == "red"


def test_missing_forecast_runs_leave_the_main_call_untouched():
    f = feats(); m = main("green", 91)
    for early, last in ((None, f), (f, None), ({"doy": 1.0}, f)):
        r = HY.nine(m, nine9(f), early, last); assert (r["status"], r["chance"], r["second"]) == ("green", 91, None)
    assert HY.nine(main("green", 91, stand_in="no_hrrr"), nine9(f), f, f)["second"] is None
    assert HY.refine("early", None, f) is None
    bad = {**f, "ex_pbl_off": math.nan}
    p = main("red", 9); assert HY.refine("evening", p, bad) is p


def test_the_shown_percentage_never_argues_with_the_call(monkeypatch):
    f = feats(); second(monkeypatch, .05)
    assert HY.refine("evening", main("green", 88), f)["chance"] == 88
    second(monkeypatch, .95)
    assert HY.refine("evening", main("red", 6), f)["chance"] == 6


def test_every_trained_column_is_one_the_live_code_makes():
    """A renamed input reads as missing and the model still answers. Compare the names, not the answers."""
    B, f = HY.bundle(), feats(); have = set(HY.run_row("ev_", f)) | {"doy"}
    for m in B["evening"]["chance"]: assert set(m["columns"]) <= have
    have5 = set(HY.run_row("a5_", f)) | {"doy"}
    assert set(B["early"]["main"]["columns"]) <= have5            # the call itself needs the 5am run only
    for m in B["early"]["chance"]: assert set(m["columns"]) <= have5 | have
    w = {"doy"} | set(HY.winter_block(grid(), "w0_")) | set(HY.winter_block(grid(), "w9_"))
    for m in B["winter_day"]["members"] + B["winter_eve"]["members"]: assert set(m["columns"]) <= w
    from waddell import summer_ml
    row = {**HY.run_row("a5_", f), **HY.run_row("ev_", f)}
    row.update(HY.trend(row)); known = set(row) | {c for v in _nine_bundle()["variants"].values() for c in v["columns"]} | {"doy"}
    for m in B["nine"]["second"] + B["nine"]["chance"]: assert set(m["columns"]) <= known


def test_winter_model_tells_clearing_wind_from_a_southerly():
    d = date(2026, 12, 20); W = lambda **k: HY.winter(d, HY.winter_block(grid(**k), "w0_"), HY.winter_block(grid(**k), "w9_"))
    on, south, calm = W(spd=19, deg=308, dp=.5), W(spd=20, deg=170), W(spd=3)
    assert south["status"] == "red" and calm["status"] == "red" and on["chance"] > max(south["chance"], calm["chance"]) + 20
    assert HY.winter(d, None) is None and HY.winter(d, HY.winter_block(grid(), "w0_"))["kind"] == "evening"


def _w(status, chance, rules="red", headline="Not enough wind", **k):
    return {"mode": "winter", "status": rules, "headline": headline, "default_model": "WWF-WFM-2", "winter_today": {"status": status, "chance": chance, "kind": "day"},
            "models": {"WWF-WFM-2": {"mode": "winter", "status": rules, "headline": headline, "go_met": rules == "green", **k}}}


def at(h, m=0): return datetime(2026, 12, 20, h, m, tzinfo=PT)


def test_the_winter_model_leads_until_3pm_and_live_wind_leads_from_1pm():
    s = _w("green", 82); assert ENG.apply(s, at(7), "ml_hybrid") == "winter" and s["status"] == "green"
    m = s["models"]["WWF-WFM-2"]; assert not m["go_met"] and m["untested"] and "Not enough wind" in m["call_note"]
    s = _w("orange", 40, "green", "Clearing wind is on"); ENG.apply(s, at(11)); assert s["status"] == "orange"
    s = _w("orange", 40, "green", "Clearing wind is on"); assert ENG.apply(s, at(13)) == "rules" and s["status"] == "green"
    s = _w("red", 4, "green", "Clearing wind is on"); ENG.apply(s, at(14)); assert s["status"] == "orange" and not s["models"]["WWF-WFM-2"]["go_met"]
    assert ENG.apply(_w("red", 4), at(15)) == "rules"
    s = _w("red", 4); s["winter_today"] = None; assert ENG.apply(s, at(10)) == "rules"


def test_a_winter_forecast_sends_no_load_the_car_alert():
    import monitor
    s = _w("green", 82); ENG.apply(s, at(9)); fresh = {"stage1_fired": False, "stage2_fired": False, "stage2b_fired": False}
    assert monitor.alerts_wfm2(s, fresh, at(9)) is None


def test_the_winter_evening_card_carries_no_summer_figures():
    res = {"date": "2026-12-21", "features_present": 57, "features_total": 57, "hrrr_run": "x", "model": {"status": "green", "chance": 88, "missing": []}}
    s = {"mode": "winter", "default_model": "WWF-NDF-1", "winter_next": {"date": "2026-12-21", "status": "red", "chance": 4}}
    assert ENG.apply_ndf2(s, at(19), res) == "ndf2" and s["default_model"] == "WWF-NDF-2"
    c = s["models"]["WWF-NDF-2"]; assert c["status"] == "red" and c["chance_pct"] == 4 and "6 season" not in str(c) and "six season" not in str(c)
    s = {"mode": "winter", "default_model": "WWF-NDF-1"}
    assert ENG.apply_ndf2(s, at(19), res) == "ndf1" and s["default_model"] == "WWF-NDF-1"


def test_the_workflow_does_not_switch_the_hybrid_off():
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "..", ".github", "workflows", "run_tracker.yml")
    assert "WADDELL_ENGINE || 'ml_hybrid'" in open(p).read()
    assert ENG.ACTIVE_ENGINE in ENG.ML_ENGINES


def test_the_winter_model_never_hides_the_experts_only_south_wind_call():
    head = "Experts only: SSW/SW frontal wind at Waddell"
    s = _w("red", 2, "orange", head)
    assert ENG.apply(s, at(10)) == "rules" and s["status"] == "orange" and s["models"]["WWF-WFM-2"]["headline"] == head


def test_the_week_model_joins_the_evening_average():
    """A sixth member in the evening average (2027-01-02); its absence changes nothing."""
    f, m = feats(), {"status": "orange", "chance": 50}
    a, hi, lo = HY.refine("evening", m, f), HY.refine("evening", m, f, None, .97), HY.refine("evening", m, f, None, .03)
    assert lo["chance"] <= a["chance"] <= hi["chance"] and lo["chance"] < hi["chance"]
    assert a["status"] == "orange" and "avg_week" not in a and "pair" not in a and hi["avg"] == a["avg"]
    B, z = HY.bundle()["evening"], lambda p: math.log(p / (1 - p))
    row = {"doy": float(f["doy"]), **HY.run_row("ev_", f)}
    five = [z(HY._avg([x], row)) for x in B["chance"]]
    assert abs(z(HY._avg(B["chance"], row, [.97])) - (sum(five) + z(.97)) / 6) < 1e-6
    assert "week" not in HY.refine("early", m, f, None, .97)


def test_the_week_chance_must_be_for_that_day_and_from_the_run_before_it(tmp_path):
    import json
    from datetime import date
    from waddell import week as W
    p = tmp_path / "week.json"
    day = lambda d, c: {"date": d, "chance_pct": round(c * 100), "chance_raw": c}
    p.write_text(json.dumps({"runs": [{"run": "2026-07-08 12Z", "days": [day("2026-07-09", .2), day("2026-07-10", .3)]}, {"run": "2026-07-09 12Z", "days": [day("2026-07-10", .8)]}]}))
    assert W.day_one(date(2026, 7, 10), str(p)) == .8
    assert W.day_one(date(2026, 7, 11), str(p)) is None          # no run from the day before
    assert W.day_one(date(2026, 12, 10), str(p)) is None and W.day_one(date(2026, 7, 10), str(tmp_path / "none.json")) is None


def test_six_models_make_tomorrows_call_in_season(monkeypatch):
    """Owner's approval 2027-01-02. The pair's call is kept beside it, and makes the call when the Week run is missing."""
    f, six = feats(), HY.bundle()["evening"]["six"]; pair = {"status": "red", "chance": 9, "variant": "blend"}
    for p, want in ((six["red"] - .01, "red"), (six["red"] + .01, "orange"), (six["green"] + .01, "green")):
        second(monkeypatch, p); r = HY.refine("evening", pair, f, None, .5)
        assert r["status"] == want and r["pair"] == [9, "red"] and r["variant"] == "six"
        assert HY.refine("evening", pair, f)["status"] == "red" and HY.refine("early", {**pair}, f, None, .5).get("pair") is None
    assert "96% of greens" in ndf2.record("six") and "misses 4%" in ndf2.record("six") and ndf2.record("blend") != ndf2.record("six")


def test_the_percentage_agrees_with_the_six_model_lines():
    """Right at each line the shown chance must be on the same side as the call, or the page would fall back to the pair's number."""
    e = HY.bundle()["evening"]
    assert np.interp(e["six"]["red"], *e["calib_week"]) <= .40 and np.interp(e["six"]["green"], *e["calib_week"]) >= .60


def test_the_tomorrow_card_quotes_the_figures_of_the_model_that_called():
    from waddell import models
    res = lambda v: {"date": "2026-07-15", "features_present": 57, "features_total": 57, "hrrr_run": "x", "model": {"status": "green", "chance": 88, "missing": [], "variant": v}}
    now = datetime(2026, 7, 14, 19, tzinfo=PT); a, b = models.ndf2_card(res("six"), now), models.ndf2_card(res("blend"), now)
    assert "95.9%" in a["calibration"] and "5% / 95%" in a["calibration"] and "6% / 94%" in b["calibration"]
