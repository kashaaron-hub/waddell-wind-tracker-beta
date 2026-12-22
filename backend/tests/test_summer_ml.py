from datetime import date, datetime, timezone

from waddell import summer_ml as SM


def test_series_get_semantics():
    t = lambda h, m=0: datetime(2025, 7, 1, h, m, tzinfo=timezone.utc)
    s = SM.Series([(t(15, 0), 10.0, 300), (t(15, 50), None, 310), (t(16, 30), 12.0, 320)])
    assert s.get(t(16, 0), 1, 60)[0] == 10.0          # skips the row with no speed
    assert s.get(t(16, 0), 1, 30)[0] is None          # too old
    assert s.get(t(17, 0), 1, 60)[1][2] == 320


def test_features_empty_inputs_are_nan_and_model_still_answers():
    f = SM.features({}, date(2025, 7, 1))
    assert f["doy"] == 182 and f["grad"] != f["grad"]   # NaN
    p = SM.predict(f)
    assert set(p) == {"base", "band", "plain"}
    for v in p.values():
        assert v["status"] in ("red", "orange", "green") and 0 <= v["chance"] <= 100 and v["missing"]


def test_features_station_values():
    t9 = datetime(2025, 7, 1, 16, 0, tzinfo=timezone.utc)      # 9am PDT
    inp = {"asos": {"KSFO": [(t9, 15.0, 300.0, 1015.0, 60.0)], "KSAC": [(t9, 5.0, 200.0, 1012.0, 80.0)]},
           "buoys": {"46012": [(t9, 20.0, 315.0)]}}
    f = SM.features(inp, date(2025, 7, 1))
    assert round(f["grad"], 2) == 3.0 and f["sac_sfo_dt"] == 20.0 and round(f["46012_nw"], 1) == 20.0


def test_window_calls_answer_for_every_call():
    for call, wins in (("morning", 3), ("midday", 3), ("afternoon", 2), ("evening", 1)):
        r = SM._predict_call(call, {"doy": 182}, {"now_h": 15.0})
        assert len(r["windows"]) == wins
        for v in r["windows"].values():
            assert v["status"] in ("red", "orange", "green") and len(v["zone_pair"]) in (1, 2) and sum(v["probs"].values()) in range(98, 103)


def test_run_calls_waits_for_call_time():
    from datetime import datetime
    st = {}
    r = SM.run_calls(datetime(2026, 7, 1, 9, 5, tzinfo=SM.PT), st, {"features": {"doy": 182}})
    assert r["calls"] == {}
    r = SM.run_calls(datetime(2026, 7, 1, 9, 20, tzinfo=SM.PT), st, {"features": {"doy": 182}})
    assert list(r["calls"]) == ["morning"] and st["summer_calls"]["calls"]["morning"]["as_of"] == "9:00"


def test_eddy_days_never_green_and_lower_red_line():
    assert SM._status(0.95, 0.16, 0.79, True, 0.012) == "orange"
    assert SM._status(0.05, 0.16, 0.79, True, 0.012) == "orange"     # would be red on a normal day
    assert SM._status(0.005, 0.16, 0.79, True, 0.012) == "red"
    assert SM._status(0.95, 0.16, 0.79, False, 0.012) == "green"
    assert SM.is_eddy({"KHAF_south": 1.0}) and SM.is_eddy({"46042_nw": -3.0}) and not SM.is_eddy({"KHAF_south": 0.0, "46042_nw": 5.0})


def test_displayed_chance_is_calibrated():
    import numpy as np
    assert SM.calibrated(0.16, None) == 0.16
    assert abs(SM.calibrated(0.5, [[0.0, 1.0], [0.1, 0.9]]) - 0.5) < 1e-9
    p = SM.predict({"doy": 182})
    for v in p.values():
        assert 0 <= v["chance"] <= 100 and "raw_chance" in v


def test_analog_engine_runs_without_season_log():
    from datetime import date
    r = SM.predict_analog({"doy": 190}, date(2027, 7, 10), None)
    assert r["status"] in ("red", "orange", "green") and r["profile_used"] is False and len(r["year_weights"]) == 6


def _hrrr(kinds):
    pts = ("anonuevo_off b46012 b46026 b46042 hmb modesto ridge sac salinas sfo sjc waddell waddell_off").split()
    row = {"spd_kt": 14.0, "dir_deg": 315.0, "mslp_mb": 1015.0, "t_f": 60.0, "pbl_ft": 900, "solar_wm2": 700.0, "vis_mi": 10.0}
    out = {(k, vt, p): row for k in kinds if k != "anl9" for vt in ("13:00", "14:00", "15:00", "16:00") for p in pts}
    if "anl9" in kinds:
        out.update({("anl9", "09:00", p): row for p in pts})
    return out


def test_an_hrrr_outage_switches_to_the_right_stand_in():
    """Fed blanks for HRRR the full model gets 70% of its greens right; the stand-ins get 93-94%."""
    from datetime import date
    for kinds, want in ((("anl9", "run9", "eve"), None), (("eve",), "no_morning_run"), ((), "no_hrrr")):
        f = SM.features({"hrrr": _hrrr(kinds)}, date(2026, 7, 1))
        assert SM.hrrr_fallback(f) == want
        assert SM.predict(f)["base"]["stand_in"] == want
        assert any(w["input"] == "hrrr" for w in SM.input_warnings(f)) == bool(want)


def test_losing_only_the_extra_fields_falls_back_to_the_previous_model():
    from datetime import date
    h = _hrrr(("anl9", "run9", "eve"))
    f = SM.features({"hrrr": {k: {a: b for a, b in v.items() if a != "solar_wm2"} for k, v in h.items()}}, date(2026, 7, 1))
    p = SM.predict(f)
    assert SM.hrrr_fallback(f) == "no_extras" and p["base"]["raw_chance"] == p["plain"]["raw_chance"]


def test_stand_ins_do_not_ask_for_the_input_they_replace():
    fb = SM._model()["fallbacks"]
    assert not [c for c in fb["no_hrrr"]["columns"] if c.startswith(("h_", "me_", "mx_"))]
    assert [c for c in fb["no_morning_run"]["columns"] if c.startswith(("h_", "me_", "mx_"))] == ["h_eve_nw_mean"]
