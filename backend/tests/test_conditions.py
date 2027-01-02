"""The right-now fields at the top of the page, and the wind the weather service blanks."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from waddell import conditions as CO, nowcast as NC, sources as S

NOW = datetime(2026, 12, 29, 19, 0, tzinfo=timezone.utc)
PT = ZoneInfo("America/Los_Angeles")
at = lambda m: (NOW - timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")


def feat(ts, raw, spd=None):
    return {"properties": {"timestamp": ts, "rawMessage": raw, "windSpeed": {"value": spd, "unitCode": "wmoUnit:km_h-1"}, "windDirection": {"value": None}}}


def test_wind_is_read_from_the_raw_report_when_the_field_is_blank():
    assert S.raw_wind("KHAF 291815Z AUTO 19019G28KT UP 13/12 A2976 RMK AO2") == (19.0, 190, 28.0)
    assert S.raw_wind("KHAF 290955Z AUTO VRB05G12KT UP") == (5.0, None, 12.0)
    assert S.raw_wind("KHAF 290835Z AUTO 00000KT 11/11") == (0.0, 0, None)
    assert S.raw_wind("KSFO 291756Z 10SM RMK PK WND 13030KT") is None and S.raw_wind(None) is None
    p = {"features": [feat("2026-12-29T18:15:00+00:00", "KHAF 291815Z AUTO 19019G28KT UP 13/12"), feat("2026-12-29T16:55:00+00:00", "KHAF 291655Z AUTO 19010KT", 18.52)]}
    assert [r["speed_kt"] for r in S.parse_nws_series(p)] == [19.0, 10.0]
    assert S.parse_nws_obs(p)["speed_kt"] == 19.0 and S.parse_nws_obs(p)["direction_deg"] == 190


def test_a_published_wind_is_never_replaced():
    row = lambda t, v: {"observed_at": t, "speed_kt": v, "direction_deg": 300, "temp_f": 55}
    got = S.merge_series([row(at(60), 12), row(at(40), None)], [row(at(60), 99), row(at(40), 15), row(at(5), 18)])
    assert [r["speed_kt"] for r in got] == [18, 15, 12]


def metar(raw, wx="", clouds=(), age=10, vis="10+"):
    return S.parse_metars([{"icaoId": "KHAF", "obsTime": (NOW - timedelta(minutes=age)).timestamp(), "rawOb": raw, "wxString": wx, "visib": vis, "temp": 11,
                            "clouds": [{"cover": c, "base": b} for c, b in clouds]}])


@pytest.mark.parametrize("wx,clouds,sat,kind", [
    ("-RA", [("OVC", 3000)], 1.0, "rain"), ("UP", [], 1.0, "rain"), ("-RA", [("OVC", 3000)], 0.1, "sunny"),
    ("", [("OVC", 600)], 1.0, "foggy"), ("", [("OVC", 4500)], 1.0, "cloudy"), ("", [("OVC", 600)], 0.0, "sunny"), ("", [], 0.5, "partly"),
    ("", [("OVC", 600)], None, "foggy"), ("", [("BKN", 5000)], None, "cloudy")])
def test_sky(wx, clouds, sat, kind):
    fog = None if sat is None else {"coast": sat, "time": at(15)}
    assert CO.sky(metar("KHAF 291855Z AUTO 20015KT", wx, clouds), fog, NOW)["kind"] == kind


def test_sky_says_nothing_rather_than_guess():
    assert CO.sky({}, None, NOW) is None
    assert CO.sky(metar("KHAF 291855Z AUTO 20015KT", "-RA", age=200), None, NOW) is None
    assert CO.sky(metar("KHAF 291855Z AUTO 20015KT"), None, NOW) is None        # a report with no cloud group is not a clear sky


@pytest.mark.parametrize("oa2,age_h,want", [(57.0, 22, "Buoy off Año Nuevo"), (57.0, 40, "Monterey"), (12.0, 1, "Monterey"), (None, 0, "Monterey")])
def test_water_uses_the_near_buoy_only_when_it_is_believable(monkeypatch, oa2, age_h, want):
    monkeypatch.setattr(S, "water_monterey", lambda: {"temp_f": 62.0, "station": "Monterey", "observed_at": at(10)})
    monkeypatch.setattr(S, "water_oa2", lambda now: oa2 and {"temp_f": oa2, "station": "Buoy off Año Nuevo", "observed_at": at(age_h * 60)})
    assert CO.water(NOW)["station"] == want


def inputs(now_pt, b42, b26, haf):
    t0 = now_pt.astimezone(timezone.utc) - timedelta(minutes=30)
    ser = lambda v: [{"observed_at": (t0 - timedelta(minutes=20 * i)).strftime("%Y-%m-%dT%H:%M:%SZ"), "speed_kt": v[0], "direction_deg": v[1], "temp_f": 55} for i in range(20)]
    return {"buoys": {"46042": ser(b42), "46026": ser(b26)}, "asos": {s: ser(haf if s == "KHAF" else (8, haf[1])) for s in NC.ASOS}}


def test_winter_uses_the_winter_model_and_reads_strong_south_wind():
    t = datetime(2026, 12, 29, 11, tzinfo=PT); sunset = t.replace(hour=17)
    r = NC.nowcast(inputs(t, (24, 190), (26, 200), (20, 190)), t, sunset)
    calm = NC.nowcast(inputs(t, (4, 100), (5, 90), (2, 60)), t, sunset)
    assert r["trained_for"] == "winter" and r["est_mph"] > 16.7 > 8 > calm["est_mph"] and calm["status"] == "red"
    assert r["kite_text"] is None and "experts only" in r["headline"] or r["status"] != "green"
    assert NC.nowcast(inputs(t, (24, 190), (26, 200), (20, 190)), t.replace(hour=7), sunset) is None
    june = datetime(2026, 6, 20, 15, tzinfo=PT)
    assert NC.nowcast(inputs(june, (18, 305), (20, 315), (14, 310)), june, june.replace(hour=20))["trained_for"] == "season"


def test_a_missing_half_moon_bay_gives_the_reason():
    t = datetime(2026, 12, 29, 11, tzinfo=PT); x = inputs(t, (24, 190), (26, 200), (20, 190)); x["asos"]["KHAF"] = []
    assert NC.nowcast(x, t, t.replace(hour=17))["blocked"] == "Half Moon Bay is not reporting"


def test_the_winter_figures_are_held_out():
    m = NC.winter_model()
    assert "held out" in m["test_kind"] and "nested" in m["test_kind"] and m["test"]["half_hours"] > 15000 and m["test"]["mph_med_err"] < 3


def test_attach_adds_direction_temperature_and_one_fog_frame_per_half_hour(monkeypatch):
    monkeypatch.setattr(CO, "water", lambda now: None)
    s = {"now": {"est_mph": 20.0}, "sky": {"kind": "rain", "temp_f": None}, "nearby": {"069PG": {"speed_kt": 9.4, "direction_deg": 193, "temp_f": 56.3, "observed_at": at(20)}},
         "fog_now": {"coast": 1.0, "offshore": 1.0, "mbay": 1.0, "grid": "1.0;0.5"}}
    state = {}
    for m in (31, 16, 1):
        CO.attach(s, state, (NOW - timedelta(minutes=m)).astimezone(PT))
    assert s["now"]["direction_deg"] == 193 and s["now"]["direction_from"] == "Año Nuevo" and s["sky"]["temp_f"] == 56.3
    assert [f["t"] for f in s["fog_frames"]] == ["10:29", "10:59"]
    s["nearby"] = {"069PG": None}; CO.attach(s, state, NOW.astimezone(PT))
    assert s["now"]["direction_deg"] is None and s["now"]["direction_from"] is None


# --- wind at any hour (owner, 2027-01-01) ---
@pytest.mark.parametrize("month,hour,on", [(1, 3, True), (1, 7, True), (1, 8, False), (1, 12, False), (1, 22, True), (7, 9, True), (7, 10, False), (7, 15, False), (7, 23, True)])
def test_day_and_night_estimates_never_overlap_and_never_leave_a_gap(month, hour, on):
    t = datetime(2026, month, 15, hour, 0, tzinfo=PT); sunset = t.replace(hour=17 if month == 1 else 20, minute=15); x = inputs(t, (12, 300), (12, 300), (10, 300))
    night, day = NC.off_hours(x, t, sunset), NC.nowcast(x, t, sunset)
    assert (night is not None) == on and (day is not None) == (not on)
    if on:
        assert night["est_mph"] >= 0 and not {"status", "kite_text", "rideable_pct", "headline"} & set(night)      # a speed, never a call


def test_the_night_estimate_follows_the_wind_and_says_what_is_missing():
    t = datetime(2026, 1, 15, 2, tzinfo=PT); sunset = t.replace(hour=17); go = lambda *w: NC.off_hours(inputs(t, *w), t, sunset)
    assert go((30, 190), (32, 190), (25, 190))["est_mph"] > 16 > 5 > go((3, 90), (3, 90), (0, 0))["est_mph"]
    x = inputs(t, (20, 190), (20, 190), (20, 190)); x["asos"]["KHAF"] = []
    assert NC.off_hours(x, t, sunset) == {"est_mph": None, "blocked": "Half Moon Bay is not reporting"}


def test_the_night_figures_are_held_out():
    for m in (1, 7):
        M = NC.night_model(datetime(2026, m, 1, tzinfo=PT))
        assert "held out" in M["test_kind"] and M["test"]["half_hours"] > 20000 and M["test"]["within5"] >= 85


def test_a_calm_report_is_not_a_north_wind():
    hmb = {"speed_kt": 0.0, "direction_deg": 0, "observed_at": at(10)}
    assert CO.direction({"speed_kt": 1.2, "direction_deg": 140}, hmb, NOW) == (140, "Año Nuevo")
    assert CO.direction({}, hmb, NOW) == (None, None)
    assert CO.direction({"speed_kt": 1.2, "direction_deg": 140}, {**hmb, "speed_kt": 9, "direction_deg": 310}, NOW) == (310, "Half Moon Bay")


def test_a_light_night_wind_at_ano_nuevo_gives_way_to_half_moon_bay(monkeypatch):
    monkeypatch.setattr(CO, "water", lambda now: None)
    an = {"069PG": {"speed_kt": 3.5, "direction_deg": 13, "observed_at": at(20)}}; hmb = {"speed_kt": 13, "direction_deg": 330, "observed_at": at(20)}
    s = {"now_night": {"est_mph": 8.6}, "nearby": an, "hmb": hmb}; CO.attach(s, {}, NOW.astimezone(PT))
    assert (s["now_night"]["direction_deg"], s["now_night"]["direction_from"]) == (330, "Half Moon Bay")


def test_no_call_or_alert_reads_the_night_estimate():
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    for f in ("waddell/engines.py", "waddell/models.py", "waddell/later.py", "waddell/hybrid.py", "waddell/summaries.py", "waddell/summer_ml.py"):
        assert "now_night" not in open(os.path.join(root, f)).read(), f
