"""WWF-NDF-2, the trained evening model.

The tests that matter here are not about the numbers -- those live in the scoreboard -- but about
the two ways this model could go wrong quietly: serving a confident chance when the forecast run
never landed, and drifting apart from the table it was trained on.
"""
import datetime
import math

import numpy as np
import pytest

from waddell import ndf2

PTS = ["anonuevo_off", "b46012", "b46026", "b46042", "hmb", "modesto", "ridge", "sac",
       "salinas", "sfo", "sjc", "waddell", "waddell_off"]
DAY = datetime.date(2026, 7, 15)


def eve(points=PTS, vts=None, spd=18.0, dir_deg=315.0):
    return {("eve", vt, pt): {"spd_kt": spd, "dir_deg": dir_deg, "mslp_mb": 1015.0, "t_f": 60.0,
                              "pbl_ft": 900, "solar_wm2": 700.0, "vis_mi": 10.0}
            for vt in (ndf2.VTS if vts is None else vts) for pt in points}


def test_features_shape_and_doy():
    f = ndf2.features(eve(), DAY)
    assert len(f) == 57 and sum(k.startswith("ex_") for k in f) == 7
    assert f["doy"] == DAY.timetuple().tm_yday
    assert all(k.startswith(("e_", "ex_")) for k in f if k != "doy")


def test_only_evening_kind_is_read():
    """A same-day run must not reach the evening model even if it is in the dict."""
    h = eve()
    h.update({("run9", vt, pt): {"spd_kt": 40.0, "dir_deg": 315.0, "mslp_mb": 1000.0, "t_f": 99.0}
              for vt in ndf2.VTS for pt in PTS})
    assert ndf2.features(h, DAY) == ndf2.features(eve(), DAY)


def test_nw_component_sign():
    """A due-NW wind is fully NW; a due-south wind is strongly negative."""
    nw = ndf2.features(eve(dir_deg=315.0), DAY)["e_waddell_off_nw_mean"]
    south = ndf2.features(eve(dir_deg=180.0), DAY)["e_waddell_off_nw_mean"]
    assert nw == pytest.approx(18.0, abs=0.01)
    assert south < -10


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_dead_feed_refuses_to_answer():
    """THE regression test for 2026-12-22: with every forecast input missing the model returned a
    68% orange, because doy is always present and the guard counted against the full column list.
    A dead feed must produce no call at all, not a confident one from the day of the year."""
    r = ndf2.predict(ndf2.features({}, DAY))
    assert r["status"] is None and r["chance"] is None and r["raw_chance"] is None
    assert r["reason"] == "no day-before HRRR run"


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_guard_can_still_fail():
    """Companion to the above: the guard must not be vacuous. Real data gets a real call."""
    r = ndf2.predict(ndf2.features(eve(), DAY))
    assert r["status"] in ("red", "orange", "green")
    assert isinstance(r["chance"], int) and r["missing"] == []


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_missing_inputs_are_reported_not_hidden():
    """A partial grid still answers, but the caller must be able to see how much was absent.
    Whether a partial answer is TRUSTWORTHY is unmeasured (work-queue item 10b); this only pins
    that the count is surfaced rather than swallowed."""
    r = ndf2.predict(ndf2.features(eve(points=["waddell_off", "b46012"]), DAY))
    assert r["status"] is not None
    assert len(r["missing"]) > 20


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_bundle_has_no_eddy_rule():
    """Deliberate: the evening before cannot observe tomorrow's eddy. If someone adds an eddy line
    later it needs its own measurement, so this test should fail and be rewritten, not deleted."""
    b = ndf2._bundle()
    assert "no_eddy_rule" in b
    for v in b["variants"].values():
        assert "red_below_eddy" not in v


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_shipped_variant_uses_only_evening_safe_inputs():
    """The shipped variant may not carry a y_* (previous-evening observation) or prev_good column:
    those are real inputs but they need feeds the hrrr variant deliberately does without."""
    cols = ndf2._bundle()["variants"][ndf2._bundle()["default_variant"]]["columns"]
    assert not [c for c in cols if c.startswith("y_") or c == "prev_good"]
    assert len(cols) == 52


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_calibrated_chance_is_monotonic_and_bounded():
    b = ndf2._bundle()["variants"]["hrrr"]
    xs = np.linspace(0, 1, 21)
    ys = [ndf2.calibrated(x, b["calib"]) for x in xs]
    assert all(ys[i] <= ys[i + 1] + 1e-9 for i in range(len(ys) - 1))
    assert 0.0 <= min(ys) and max(ys) <= 1.0


def test_features_match_the_training_table_definition():
    """One definition, not two: the training table must import this module's builder. A copy in
    training/ is how a live model and its table drift apart with nothing failing."""
    src = open(__file__.replace("tests/test_ndf2.py", "../training/summer_model/eve_table.py")).read()
    assert "ND.features(" in src
    assert "def eve_features" not in src


# ---------------------------------------------------------------- the evening engine switch
from zoneinfo import ZoneInfo  # noqa: E402

from waddell import engines as ENG  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
EVENING = datetime.datetime(2026, 7, 14, 21, 30, tzinfo=PT)     # after sunset, in season
AFTERNOON = datetime.datetime(2026, 7, 14, 15, 0, tzinfo=PT)    # before sunset, in season
WINTER_EVE = datetime.datetime(2026, 12, 14, 18, 30, tzinfo=PT)


def res_for(day, points=PTS):
    f = ndf2.features(eve(points=points), day)
    return {"date": str(day), "v": 1, "hrrr_run": f"{day} 00Z",
            "features_present": sum(1 for v in f.values() if not (isinstance(v, float) and math.isnan(v))),
            "features_total": len(f), "model": ndf2.predict(f)}


def base_state(mode="season"):
    return {"mode": mode, "models": {"WWF-NDF-1": {"id": "WWF-NDF-1", "status": "orange"}},
            "default_model": "WWF-NDF-1"}


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_ndf2_leads_the_evening_in_season():
    s = base_state()
    assert ENG.apply_ndf2(s, EVENING, res_for(datetime.date(2026, 7, 15))) == "ndf2"
    assert s["default_model"] == "WWF-NDF-2"
    assert s["ndf_engine"] == "ndf2"


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_ndf1_is_never_removed():
    """Both evening models must keep serving and keep logging, so they can be compared on live
    evenings through the beta season. NDF-2 leading is not NDF-1 being deleted."""
    s = base_state()
    ENG.apply_ndf2(s, EVENING, res_for(datetime.date(2026, 7, 15)))
    assert "WWF-NDF-1" in s["models"] and "WWF-NDF-2" in s["models"]
    assert s["engines"]["ndf2"]["status"] in ("red", "orange", "green")


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_winter_evening_stays_with_ndf1():
    """NDF-2 is trained on Apr-Sep only. Letting it lead a December evening would put an
    out-of-season model in charge of a rider-facing call -- the same reason winter days stay on the
    station rules. Its card is still added so the comparison data accumulates."""
    s = base_state(mode="winter")
    assert ENG.apply_ndf2(s, WINTER_EVE, res_for(datetime.date(2026, 12, 15))) == "ndf1"
    assert s["default_model"] == "WWF-NDF-1"
    assert "WWF-NDF-2" in s["models"], "the card should still be served and logged in winter"


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_does_not_take_the_default_before_sunset():
    s = base_state()
    ENG.apply_ndf2(s, AFTERNOON, res_for(datetime.date(2026, 7, 15)))
    assert s["default_model"] == "WWF-NDF-1"


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_dead_feed_leaves_ndf1_in_charge_and_adds_no_card():
    """The whole point of the degradation path: no forecast run means no NDF-2 card at all, rather
    than a card built on the day of the year."""
    day = datetime.date(2026, 7, 15)
    dead = {"date": str(day), "v": 1, "hrrr_run": None, "features_present": 1,
            "features_total": 50, "model": ndf2.predict(ndf2.features({}, day))}
    s = base_state()
    assert ENG.apply_ndf2(s, EVENING, dead) == "ndf1"
    assert "WWF-NDF-2" not in s["models"]
    assert s["default_model"] == "WWF-NDF-1"


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_switch_can_be_put_back_to_ndf1():
    """WADDELL_NDF_ENGINE=ndf1 restores the old formula without a deploy."""
    s = base_state()
    assert ENG.apply_ndf2(s, EVENING, res_for(datetime.date(2026, 7, 15)), engine="ndf1") == "ndf1"
    assert s["default_model"] == "WWF-NDF-1"
    assert "WWF-NDF-2" in s["models"], "still logged even when not leading"


# ---------------------------------------------------------------- the page must not pin one model
import os  # noqa: E402

WEB = os.path.join(os.path.dirname(__file__), "..", "..", "web")


def test_page_does_not_hard_code_one_evening_model():
    """Regression for 2026-12-22. The page looked up models["WWF-NDF-1"] in four places, so after
    NDF-2 took the evening the Tomorrow card still showed NDF-1's number. Only blocks.js's eveModel
    helper may name the ids; every view asks it which model is leading."""
    import re
    # A mention inside classic.html's SAMPLE demo payload is data, not behaviour. What must not come
    # back is a LOOKUP or a COMPARISON against one id in view code.
    bad = re.compile(r'(\[\s*"WWF-NDF-[12]"\s*\]|[=!]==\s*"WWF-NDF-[12]"|"WWF-NDF-[12]"\s*[=!]==)')
    for name in ("index.html", "previous.html", "classic.html"):
        src = open(os.path.join(WEB, name)).read()
        hits = [m.group(0) for m in bad.finditer(src)]
        assert not hits, f"{name} pins an evening model id {hits}; use WB.eveModel / WB.isEve"
    blocks = open(os.path.join(WEB, "blocks.js")).read()
    assert blocks.count('"WWF-NDF-1"') <= 2, "only eveModel should name the ids"
    assert "function eveModel" in blocks and "function isEve" in blocks


def test_page_explains_a_missing_hourly_chart_per_model():
    """The 'rests on persistence and the season base rate alone' line is true of NDF-1 and false of
    NDF-2, which reads no NWS feed and has no persistence term. Caught by rendering the page."""
    src = open(os.path.join(WEB, "index.html")).read()
    assert "eveNeedsHourly" in src
    assert "does not depend on it" in src
    assert "needs_hourly_forecast" in src, "the page must ask the card, not check its id"


# ---------------------------------------------------------------- landing of the evening run
def _day_of_runs(monkeypatch, land):
    """Step a tracker day through run(), with `land(now) -> valid times available`."""
    clock = {}
    monkeypatch.setattr(ndf2, "fetch_run", lambda d, issued: eve(vts=land(clock["now"])))
    state, out = {}, []
    for h in range(0, 24):
        clock["now"] = datetime.datetime(2026, 7, 14, h, 30, tzinfo=PT)
        out.append((h, ndf2.run(clock["now"], state=state)))
    return dict(out)


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_an_empty_morning_does_not_block_the_evening_call(monkeypatch):
    """2026-12-22: the morning's empty answer was cached until midnight, so NDF-2 never called."""
    out = _day_of_runs(monkeypatch, lambda now: ndf2.VTS if now.hour >= 18 else ())
    assert out[10]["model"] is None and out[10]["waiting"]
    for h in range(18, 24):
        assert out[h]["complete"] and out[h]["model"]["status"] in ("red", "orange", "green"), h


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_a_half_landed_run_waits_and_is_not_cached(monkeypatch):
    out = _day_of_runs(monkeypatch, lambda now: ndf2.VTS if now.hour >= 19 else ndf2.VTS[:2])
    assert out[18]["model"] is None and "2 of 4" in out[18]["waiting"]
    assert out[19]["complete"] and out[19]["model"]["missing"] == []


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_engine_log_keeps_ndf2_and_winter_card_is_flagged():
    s = base_state(mode="winter")
    ENG.apply_ndf2(s, WINTER_EVE, res_for(datetime.date(2026, 12, 15)))
    assert "April to September" in s["models"]["WWF-NDF-2"]["untested"]
    ENG.apply(s, WINTER_EVE)
    assert "ndf2" in s["engines"]


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_the_blend_is_the_average_and_steps_aside_without_visibility():
    b = ndf2._bundle()["variants"]
    f = ndf2.features(eve(), DAY)
    one = [ndf2.predict(f, m)["raw_chance"] for m in b["blend"]["members"]]
    assert ndf2.predict(f)["variant"] == "blend"
    assert ndf2.predict(f)["raw_chance"] == pytest.approx(sum(one) / 2, abs=0.11)
    for k in ("ex_vi_off", "ex_vi_coast"):
        f[k] = float("nan")
    r = ndf2.predict(f)
    assert r["variant"] == "hrrr" and r["raw_chance"] == one[0] and r["missing"] == []


@pytest.mark.skipif(ndf2._bundle() is None, reason="no bundle")
def test_the_early_call_uses_the_5am_run_for_today(monkeypatch):
    seen = {}
    monkeypatch.setattr(ndf2, "fetch_run", lambda d, issued: (seen.update(d=d, issued=issued), eve())[1])
    state = {}
    assert ndf2.run_early(datetime.datetime(2026, 7, 14, 4, 0, tzinfo=PT), state=state)["model"] is None
    r = ndf2.run_early(datetime.datetime(2026, 7, 14, 6, 30, tzinfo=PT), state=state)
    assert seen["d"] == datetime.date(2026, 7, 14) and seen["issued"].hour == 12
    assert r["model"]["variant"] == "early+" and state["early"]["complete"]
    # before it lands, last night's run for the same day answers
    src, r = ndf2.before_nine(datetime.datetime(2026, 7, 14, 1, 0, tzinfo=PT), state={})
    assert src == "last_night" and r["date"] == "2026-07-14" and seen["issued"].hour == 0
    assert ndf2.before_nine(datetime.datetime(2026, 7, 14, 6, 30, tzinfo=PT), state={})[0] == "early"
