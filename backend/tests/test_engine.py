from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from waddell import sources as S
from waddell.engine import build_status
from waddell.forecast import parse_forecast
from monitor import alerts_due

PT = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc


def at(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=PT).astimezone(UTC)


NDBC = """#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS PTDY  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi  hPa    ft
2026 06 20 20 50 300  8.0 10.0   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
2026 06 20 20 40 300  7.8  9.5   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
2026 06 20 20 30  MM   MM   MM   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
2026 06 20 20 20 295  7.0  9.0   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
2026 06 20 20 10 295  6.5  8.0   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
2026 06 20 20 00 290  6.0  8.0   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
2026 06 20 19 50 290  5.5  7.0   1.8    11   7.5 300 1015.2  14.1  13.9   9.0   MM   MM    MM
"""


def nws_payload(pa=None, t=None, dew=None):
    return {"features": [
        {"properties": {"timestamp": "2026-06-20T20:56:00+00:00", "seaLevelPressure": {"value": None},
                        "temperature": {"value": None}}},
        {"properties": {"timestamp": "2026-06-20T19:56:00+00:00", "seaLevelPressure": {"value": pa},
                        "temperature": {"value": t}, "dewpoint": {"value": dew}}},
    ]}


def syn_payload(eddy_dir=300, eddy_kt=9.0, ridge_f=72.0, coast_f=58.0, coast_dew=52.0):
    names = {"t": "air_temp_value_1", "s": "wind_speed_value_1", "d": "wind_direction_value_1",
             "dew": "dew_point_temperature_value_1"}

    def st(stid, **kw):
        return {"STID": stid, "OBSERVATIONS": {names[k]: {"value": v, "date_time": "2026-06-20T20:50:00Z"}
                                               for k, v in kw.items() if v is not None}}
    return {"STATION": [st("458PG", t=coast_f, dew=coast_dew), st("BNDC1", t=ridge_f),
                        st("SCXC1", s=eddy_kt, d=eddy_dir), st("KWVI", s=4.0, d=300)]}


def raw(sfo=1016.5, sac=1013.0, sac_c=30.0, eddy_dir=300, **syn_kw):
    pa = lambda mb: mb * 100
    return {
        "nws": {"KSFO": S.parse_nws_obs(nws_payload(pa(sfo))),
                "KSAC": S.parse_nws_obs(nws_payload(pa(sac), t=sac_c)),
                "KHAF": S.parse_nws_obs(nws_payload(t=15.0, dew=12.0)),
                "KACV": S.parse_nws_obs(nws_payload(pa(1018.0))),
                "KMRY": S.parse_nws_obs(nws_payload(pa(1016.0)))},
        "buoy": S.parse_ndbc(NDBC),
        "synoptic": S.parse_synoptic(syn_payload(eddy_dir=eddy_dir, **syn_kw)),
        "ridge_fallback": None,
    }


def failing(s):
    return {c["id"] for c in s["checks"] if not c["passes"]}


# ------------------------------------------------------------------ parsers
def test_parsers():
    rows = S.parse_ndbc(NDBC)
    assert len(rows) == 6 and rows[0]["speed_kt"] == 15.6 and rows[0]["gust_kt"] == 19.4
    o = S.parse_nws_obs(nws_payload(101600, t=20.0, dew=10.0))
    assert o["pressure_mb"] == 1016.0 and o["temp_f"] == 68.0 and o["dewpoint_f"] == 50.0
    assert S.parse_synoptic(syn_payload())["458PG"]["dewpoint_f"] == 52.0


# ------------------------------------------------------------------ summer (SAC 30°C = 86°F)
def test_summer_go():
    s = build_status(at(2026, 6, 20, 13), raw())
    assert s["season"] == "summer" and s["phase"] == "go"
    assert s["rules_status"] == "green", failing(s)
    assert s["buoy"]["trend_kt"] == 4.9


def test_summer_inland_heat_blocks_go():
    s = build_status(at(2026, 6, 20, 13), raw(sac_c=22.0))           # 71.6°F < 78
    assert not s["go_met"] and "inland_heat" in failing(s)


def test_standby_orange_when_gradient_only_preloaded():
    s = build_status(at(2026, 6, 20, 9), raw(sfo=1015.0))            # 2.0 mb: preload yes, go no
    assert s["standby_met"] and not s["go_met"] and s["rules_status"] == "orange"


def test_fog_lock_and_mixed_layer():
    s = build_status(at(2026, 6, 20, 9), raw(sfo=1015.0, ridge_f=60.0, coast_f=58.0, coast_dew=57.0))
    assert "fog" in failing(s) and s["rules_status"] == "red" and s["rules_headline"] == "No fog lock failed"
    s = build_status(at(2026, 6, 20, 9), raw(sfo=1015.0, ridge_f=55.0, coast_f=58.0))
    assert "inversion" in failing(s)


def test_eddy_original_thresholds():
    assert build_status(at(2026, 6, 20, 13), raw(eddy_dir=180))["rules_headline"] == "Eddy active"
    s = build_status(at(2026, 6, 20, 13), raw(eddy_dir=180, eddy_kt=5.0))   # 5 kt < 8 mph
    assert not s["eddy"]["detected"]


def test_missing_optional_data_passes_required_fails():
    r = raw()
    r["synoptic"] = {}
    s = build_status(at(2026, 6, 20, 13), r)
    assert s["rules_status"] == "green" and "Synoptic" not in s["missing_sources"]   # switched off, not "missing"
    r["buoy"] = []
    assert build_status(at(2026, 6, 20, 13), r)["rules_status"] == "red"


# ------------------------------------------------------------------ winter / spring
def _fresh_buoy(r, when):
    """raw()'s NDBC block is dated 2026-06-20; a December "now" makes it six months stale, which
    build_status now (correctly) treats as a missing buoy. Re-stamp it to the test's own clock."""
    for i, row in enumerate(r["buoy"]):
        row["observed_at"] = (when - timedelta(minutes=10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return r


def test_winter_rules():
    s = build_status(at(2026, 12, 10, 13), _fresh_buoy(raw(), at(2026, 12, 10, 13)))
    assert s["season"] == "winter" and s["buoy"]["dir_range"] == [280, 345]
    assert s["standby_met"] is None and s["gradient"]["threshold_mb"] == 3.0
    assert any(c["id"] == "gusts" for c in s["checks"]) and s["rules_status"] == "green"


def test_spring_starts_feb_22():
    assert build_status(at(2026, 2, 22, 13), raw())["season"] == "spring"
    assert build_status(at(2026, 2, 21, 13), raw())["season"] == "winter"


# ------------------------------------------------------------------ alerts (DST-correct hours)
def fresh():
    return {"date": "x", "stage1_fired": False, "stage2_fired": False, "stage2b_fired": False}


def test_alert_stages(monkeypatch):
    import monitor
    monkeypatch.setattr(monitor, "ALERT_MODEL", "WWF-WFM-1")
    r = raw(sfo=1015.0)
    t = at(2026, 6, 20, 8, 15)
    assert alerts_due(build_status(t, r), fresh(), t.astimezone(PT))[0] == "stage1_fired"
    st = {**fresh(), "stage1_fired": True}
    t = at(2026, 6, 20, 11, 10)
    assert alerts_due(build_status(t, r), st, t.astimezone(PT)) is None
    t = at(2026, 6, 20, 11, 35)
    assert alerts_due(build_status(t, r), st, t.astimezone(PT))[0] == "stage2b_fired"
    t = at(2026, 6, 20, 14)
    assert alerts_due(build_status(t, raw()), st, t.astimezone(PT))[0] == "stage2_fired"


# ------------------------------------------------------------------ forecast
def om_payload():
    times = [f"2026-06-20T{h:02d}:00" for h in range(24)]
    wind = [6 + max(0, 12 - abs(h - 15) * 2.5) for h in range(24)]
    return [
        {"hourly": {"time": times, "wind_speed_10m": wind, "wind_direction_10m": [300] * 24,
                    "wind_gusts_10m": [w + 4 for w in wind], "pressure_msl": [None] * 24}},
        {"hourly": {"time": times, "pressure_msl": [1016.0 + h * 0.1 for h in range(24)]}},
        {"hourly": {"time": times, "pressure_msl": [1013.5] * 24}},
    ]


def test_forecast_window():
    fc = parse_forecast(om_payload(), "ncep_hrrr_conus", "2026-06-20")
    assert fc["window"] == {"start_hour": 14, "end_hour": 17} and fc["peak_wind_kt"] == 18.0
    assert fc["peak_gradient_mb"] == 4.4


# ------------------------------------------------------------------ free fallbacks (no Synoptic)
def test_eddy_from_nws_kwvi_when_no_synoptic():
    from waddell.forecast import parse_nws_hourly
    r = raw()
    r["synoptic"] = {}
    r["nws"]["KWVI"] = S.parse_nws_obs({"features": [{"properties": {
        "timestamp": "2026-06-20T20:56:00+00:00",
        "windSpeed": {"unitCode": "wmoUnit:km_h-1", "value": 20.0}, "windDirection": {"value": 180}}}]})
    s = build_status(at(2026, 6, 20, 13), r)
    assert s["eddy"]["source"] == "KWVI" and s["eddy"]["detected"] and s["rules_status"] == "red"

    periods = [{"startTime": f"2026-06-20T{h:02d}:00:00-07:00", "windSpeed": f"{w} mph", "windDirection": d}
               for h, w, d in [(10, 8, "W"), (13, "15 to 20", "NW"), (14, 20, "WNW"), (15, 22, "SSW")]]
    fc = parse_nws_hourly({"properties": {"periods": periods}}, "2026-06-20")
    assert [h["rideable"] for h in fc["hours"]] == [False, True, True, False]
    assert fc["window"] == {"start_hour": 13, "end_hour": 15} and fc["peak_wind_kt"] == 19.1


# ------------------------------------------------------------------ Oakland balloon
SOUNDING = {"profiles": [{"station": "KOAK", "valid": "2026-06-20T12:00:00Z", "profile": [
    {"pres": 1015, "hght": 3, "tmpc": 14.0}, {"pres": 1000, "hght": 120, "tmpc": 13.0},
    {"pres": 975, "hght": 330, "tmpc": 12.0}, {"pres": 950, "hght": 550, "tmpc": 20.0},
    {"pres": 925, "hght": 780, "tmpc": 22.0}, {"pres": 900, "hght": 1000, "tmpc": 21.0},
    {"pres": 850, "hght": 1460, "tmpc": 18.0}, {"pres": 800, "hght": 1950, "tmpc": None}]}]}


def test_sounding_parse_and_inversion():
    snd = S.parse_sounding(SOUNDING, 2000)
    assert snd["marine_layer_ft"] == 1083                 # base at 330 m
    assert snd["inversion_strength_f"] == 18.0            # 12 → 22 °C
    assert snd["ridge_temp_f"] == 68.9                    # 609.6 m: 20 + 2*(59.6/230) °C ≈ 20.5 °C
    r = raw(sfo=1015.0)
    r["synoptic"], r["sounding"] = {}, snd                # no BNDC1 → balloon stands in
    s = build_status(at(2026, 6, 20, 9), r)
    assert s["inversion"]["mountain_station"].startswith("OAK balloon")
    assert s["inversion"]["delta_f"] > 0 and s["rules_status"] == "orange"
    assert s["inversion"]["marine_layer_ft"] == 1083


# ------------------------------------------------------------------ named models
def khaf(kt, deg):
    return S.parse_nws_obs({"features": [{"properties": {"timestamp": "2026-06-20T16:00:00+00:00",
        "windSpeed": {"unitCode": "wmoUnit:km_h-1", "value": kt * 1.852}, "windDirection": {"value": deg}}}]})


def test_wfm2_flow_and_eddy():
    r = raw()                                    # buoy 15.6 kt @ 300
    r["nws"]["KHAF"] = khaf(9, 310)
    r["buoy_46042"] = S.parse_ndbc(NDBC)
    m = build_status(at(2026, 6, 20, 9), r)
    assert m["day_phase"] == "morning" and m["default_model"] == "WWF-WFM-2"
    w2 = m["models"]["WWF-WFM-2"]
    assert w2["status"] in ("orange", "green") and w2["bluff_estimate"]["mph"] > 0
    d = build_status(at(2026, 6, 20, 14), r)
    assert d["day_phase"] == "today" and d["models"]["WWF-WFM-2"]["headline"].startswith(("Light", "Normal", "Nuking", "Building", "Red"))
    r["nws"]["KHAF"] = khaf(8, 190)              # southerly at Half Moon Bay alone = eddy risk, yellow (14% still good)
    e = build_status(at(2026, 6, 20, 14), r)["models"]["WWF-WFM-2"]
    assert e["status"] == "orange" and e["headline"].startswith("Eddy risk") and "either way" in e["if_condition"]
    m9 = build_status(at(2026, 6, 20, 9), r)["models"]["WWF-WFM-2"]
    assert m9["status"] == "orange" and m9["chance_pct"] == 14
    r["buoy_46042"] = [{"observed_at": r["buoy"][0]["observed_at"], "speed_kt": 10.0, "direction_deg": 180, "gust_kt": 12.0}]
    e = build_status(at(2026, 6, 20, 14), r)["models"]["WWF-WFM-2"]      # Monterey Bay buoy southerly = red (1% good)
    assert e["status"] == "red" and e["headline"] == "Eddy: southerly at Monterey Bay"


def test_ndf_evening_forecast():
    from waddell.forecast import parse_nws_hourly
    periods = [{"startTime": f"2026-06-21T{h:02d}:00:00-07:00", "windSpeed": f"{w} mph", "windDirection": "NW"}
               for h, w in [(10, 8), (12, 12), (14, 16), (16, 17), (18, 10)]]
    r = raw(); r["forecast"] = parse_nws_hourly({"properties": {"periods": periods}}, "2026-06-21")
    s = build_status(at(2026, 6, 20, 21), r, prior_good=True)
    assert s["day_phase"] == "tomorrow" and s["default_model"] == "WWF-NDF-1" and s["show_tomorrow"]
    n = s["models"]["WWF-NDF-1"]
    assert n["forecast_date"] == "2026-06-21" and n["chance_pct"] >= 65 and n["check_back"] == "9:00 AM"
    bad = build_status(at(2026, 6, 20, 21), r, prior_good=False)["models"]["WWF-NDF-1"]
    assert bad["chance_pct"] < n["chance_pct"]


def test_sunset_window():
    from waddell.models import sunset_pt
    from datetime import date
    assert sunset_pt(date(2026, 6, 21)).strftime("%H:%M") in ("20:31", "20:32", "20:33", "20:34", "20:35")
    assert sunset_pt(date(2026, 12, 21)).hour == 16


def test_calibrated_chances():
    r = raw(); r["nws"]["KHAF"] = khaf(9, 310); r["buoy_46042"] = S.parse_ndbc(NDBC)
    s = build_status(at(2026, 6, 20, 9), r)
    m2 = s["models"]["WWF-WFM-2"]; m1 = s["models"]["WWF-WFM-1"]
    assert 0 < m2["chance_pct"] <= 95 and "2026 mornings" in m2["chance_basis"]
    assert m1["chance_pct"] in (43, 75, 95)
    assert "chance_pct" not in build_status(at(2026, 6, 20, 14), r)["models"]["WWF-WFM-2"]   # live phase: no prediction %


def test_notes_and_review():
    from waddell import summaries as N
    r = raw(); r["nws"]["KHAF"] = khaf(9, 310); r["buoy_46042"] = S.parse_ndbc(NDBC)
    r["tides"] = S.parse_tides({"predictions": [{"t": "2026-06-20 15:40", "v": "4.8", "type": "H"}]})
    s = build_status(at(2026, 6, 20, 9), r)
    n = N.template_notes(s, "morning")
    assert "% chance" in n["summary"] and len(n["how"]) >= 3 and n["author"] == "template"
    live = N.template_notes(build_status(at(2026, 6, 20, 14), r), "today")
    assert "surf" in live["conditions"] and "tide" in live["conditions"]
    rv = N.review_text({"ndf_chance": 70, "ndf_date": "2026-06-20", "morning_status": "orange", "morning_headline": "Load the car"},
                       False, [{"t": f"{h}:00", "est": 10, "buoy": 5, "bdir": 300, "eddy": True, "grad": 1.5, "s": "red"} for h in range(10, 20)])
    assert "wrong" in rv["text"] and "eddy" in rv["why"]


def test_fog_changes_chance():
    r = raw(); r["nws"]["KHAF"] = khaf(4, 310); r["buoy_46042"] = []
    for row in r["buoy"]:
        row["speed_kt"] = 9.0                       # set up NW, but not blowing yet → "load the car"
    r["fog_now"] = {"coast": 0.1, "offshore": 1.0, "mbay": 0.5}
    clear = build_status(at(2026, 6, 20, 9), r)["models"]["WWF-WFM-2"]
    r["fog_now"] = {"coast": 0.95, "offshore": 1.0, "mbay": 0.9}
    foggy = build_status(at(2026, 6, 20, 9), r)["models"]["WWF-WFM-2"]
    assert clear["chance_pct"] > foggy["chance_pct"] and "satellite fog" in clear["chance_basis"]
    assert any(c["id"] == "fog" and c["ok"] is False for c in foggy["checks"])


def test_parse_erddap():
    from waddell.sources import parse_erddap
    txt = ("station,time,wd,wspd,gst,wvht,dpd,mwd\n,UTC,degrees_true,m s-1,m s-1,m,s,degrees_true\n"
           "46012,2024-06-01T16:00:00Z,310,7.5,9.0,1.8,9.0,300\n46012,2024-06-01T17:00:00Z,NaN,NaN,NaN,NaN,NaN,NaN\n")
    rows = parse_erddap(txt)
    assert len(rows) == 1 and rows[0]["direction_deg"] == 310 and rows[0]["speed_kt"] == 14.6


def _winter_raw(spd, d, gust=None, hmb=(5, 300), b42=(6, 300), dp=None):
    return {"nws": {"KHAF": {"speed_kt": hmb[0], "direction_deg": hmb[1]}, "KSFO": {"pressure_mb": 1018, "pressure_change_3h": dp}},
            "buoy": [{"speed_kt": spd, "direction_deg": d, "gust_kt": gust, "observed_at": "2026-12-01T20:00:00Z"}],
            "buoy_46042": [{"speed_kt": b42[0], "direction_deg": b42[1]}]}


def test_winter_wfm2_states():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from waddell.models import wfm2
    noon = datetime(2026, 12, 1, 12, tzinfo=ZoneInfo("America/Los_Angeles"))
    assert wfm2(_winter_raw(19, 305, 24), {}, noon, winter=True)["status"] == "green"
    assert wfm2(_winter_raw(19, 305, 32), {}, noon, winter=True)["status"] == "orange"          # too gusty
    too_n = wfm2(_winter_raw(20, 350, 26), {}, noon, winter=True)
    assert too_n["status"] == "red" and "Gazos" in too_n["headline"]
    assert wfm2(_winter_raw(14, 300, 18), {}, noon, winter=True)["status"] == "orange"          # building
    assert wfm2(_winter_raw(15, 170, 20), {}, noon, winter=True)["status"] == "red"             # front not through
    assert wfm2(_winter_raw(6, 290, 8, dp=2.0), {}, noon, winter=True)["status"] == "orange"    # pressure rebound
    assert wfm2(_winter_raw(6, 290, 8), {}, noon, winter=True)["if_condition"] is None
    ne = wfm2(_winter_raw(13, 40, 16, dp=2.0), {}, noon, winter=True)                         # rising pressure, NE wind
    assert ne["status"] == "red" and "wrong direction" in ne["headline"]


def test_pressure_change_3h():
    from waddell.sources import parse_nws_obs
    feats = [{"properties": {"timestamp": f"2026-12-01T{h:02d}:00:00+00:00", "seaLevelPressure": {"value": v * 100}}}
             for h, v in ((20, 1016.0), (19, 1015.2), (18, 1014.6), (17, 1014.0), (16, 1013.5))]
    assert parse_nws_obs({"features": feats})["pressure_change_3h"] == 2.0


def test_winter_south_redirect_and_dual_modes():
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from waddell.models import wfm2
    from waddell import engine as E
    noon = datetime(2026, 12, 1, 12, tzinfo=ZoneInfo("America/Los_Angeles"))
    r = wfm2(_winter_raw(18, 190, 24), {}, noon, winter=True)
    assert r["status"] == "red" and "Monterey Bay" in r["headline"]
    sw = wfm2(_winter_raw(20, 220, 28), {}, noon, winter=True)                    # SSW/SW frontal: experts-only yellow
    assert sw["status"] == "orange" and "Experts only" in sw["headline"] and "Monterey Bay" in sw["if_condition"]
    assert wfm2(_winter_raw(13, 220, 18), {}, noon, winter=True)["status"] == "red"   # SW but too light
    s = E.build_status(datetime(2026, 12, 1, 20, tzinfo=timezone.utc), _winter_raw(19, 305, 24))
    assert s["mode"] == "winter" and s["models"]["WWF-WFM-2"]["mode"] == "winter"
    assert s["models_alt"]["WWF-WFM-2"].get("mode") != "winter"
    s2 = E.build_status(datetime(2026, 7, 1, 17, tzinfo=timezone.utc), _winter_raw(19, 305, 24))
    assert s2["mode"] == "season" and s2["models_alt"]["WWF-WFM-2"]["mode"] == "winter"


def test_swell_and_tide():
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from waddell.sources import parse_ndbc_waves, swell_report, tide_now
    txt = ("#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES\n"
           "2026 12 01 20 00  MM   MM   MM   3.0  14.0   9.0 300 1018\n"
           "2026 12 01 17 00  MM   MM   MM   2.0  13.0   9.0 300 1017\n")
    w = parse_ndbc_waves(txt)
    assert w[0]["wave_ft"] == 9.8 and w[0]["period_s"] == 14.0
    r = swell_report({"46214": w}, datetime(2026, 12, 1, 20, 30, tzinfo=timezone.utc))
    assert r[0]["trend_3h_ft"] == 3.2 and 2.5 < r[0]["lead_h"] < 4.5
    PT = ZoneInfo("America/Los_Angeles")
    tides = [{"time": "2026-12-01 08:00", "height_ft": 0.5, "type": "low"}, {"time": "2026-12-01 14:00", "height_ft": 5.5, "type": "high"}]
    t = tide_now(tides, datetime(2026, 12, 1, 12, tzinfo=PT))
    assert t["rising"] and t["level"] == "high" and t["favorable"]
    assert tide_now(tides, datetime(2026, 12, 1, 8, 30, tzinfo=PT))["level"] == "low"


def test_zones_and_kites():
    from waddell import zones as Z
    assert Z.zone(15)["zone"] == "none"
    l = Z.zone(18); assert l["zone"] == "light" and l["kite"]["size_m"] == 12
    assert Z.zone(18, lull_mph=10)["lully"]
    assert Z.zone(21)["zone"] == "normal" and Z.zone(21)["kite"]["size_m"] == 10
    assert Z.zone(23, gust_mph=31)["zone"] == "nuking"            # gusts push into nuking
    assert Z.zone(27)["zone"] == "nuking" and Z.zone(33)["kite"]["size_m"] == 5


def test_calls_and_outlook():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from waddell import zones as Z
    pt = ZoneInfo("America/Los_Angeles")
    c, n = Z.current_call(datetime(2026, 6, 20, 11, tzinfo=pt))
    assert c["id"] == "morning" and n["id"] == "midday" and n["time"] == "12:30 PM"
    c, n = Z.current_call(datetime(2026, 6, 20, 17, 30, tzinfo=pt))
    assert c["id"] == "evening" and n is None
    o = Z.window_outlook("midday", "normal", 12.5)
    assert [w["window"] for w in o] == ["midday", "afternoon", "evening"] and o[0]["likely"] == "normal"
    calm = Z.window_outlook("morning", "none", 10, good_chance=0.9)
    assert calm[1]["rideable_pct"] > 70
    fw = Z.forecast_windows([{"hour": h, "wind_kt": k, "direction_deg": 315} for h, k in [(12, 10), (13, 12), (15, 18), (16, 20), (18, 12)]])
    assert {w["window"]: w["zone"] for w in fw} == {"midday": "light", "afternoon": "nuking", "evening": "light"}


def test_nowcast_windy_vs_calm():
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo
    from waddell import nowcast as NC
    pt = ZoneInfo("America/Los_Angeles")
    now_pt = datetime(2026, 6, 20, 15, tzinfo=pt)
    t0 = now_pt.astimezone(timezone.utc) - timedelta(minutes=30)
    def ser(spd, d, n, step, gust=None):
        return [{"observed_at": (t0 - timedelta(minutes=step * i)).strftime("%Y-%m-%dT%H:%M:%SZ"), "speed_kt": spd,
                 "direction_deg": d, "gust_kt": gust, "temp_f": 60} for i in range(n)]
    def inp(b42, b26, haf):
        return {"buoys": {"46042": ser(*b42, 60, 10, gust=b42[0] + 4), "46026": ser(*b26, 60, 10, gust=b26[0] + 4)},
                "asos": {s: ser(*(haf if s == "KHAF" else (10, 300)), 30, 20) for s in NC.ASOS}}
    sunset = now_pt.replace(hour=20, minute=30)
    w = NC.nowcast(inp((18, 305), (20, 315), (14, 310)), now_pt, sunset)
    assert w["status"] == "green" and w["kite_text"]
    c = NC.nowcast(inp((4, 250), (6, 280), (3, 200)), now_pt, sunset)
    assert c["status"] == "red" and c["kite_text"] is None
    assert NC.nowcast(inp((18, 305), (20, 315), (14, 310)), now_pt.replace(hour=9), sunset) is None   # before 10am
    assert NC.nowcast({"buoys": {}, "asos": {}}, now_pt, sunset)["status"] == "unknown"


def test_simulated_season_alerts_fire():
    import monitor
    msgs = monitor.simulated_season_alerts()
    assert len(msgs) == 2 and "load the car" in msgs[0] and "get out there" in msgs[1]


def test_surf_warning_levels():
    from waddell.engine import surf_warning
    est = lambda lo, hi: {"low_ft": lo, "high_ft": hi}
    assert surf_warning(est(3, 5), "green", False) is None
    c = surf_warning(est(5, 8), "red", False)
    assert c["level"] == "caution" and "experts only" in c["text"] and "wind looks good" not in c["text"]
    d = surf_warning(est(11, 16), "green", True)
    assert d["level"] == "danger" and "11–16 ft" in d["text"] and "storm front" in d["text"] and "wind looks good" in d["text"]
    assert surf_warning(None, "green", True) is None


def test_night_green_is_called_but_not_alerted():
    """2026-12-11: the call has no clock (early wind is a real signal); only alerts wait for 6am,
    and only 10:00-19:00 green counts toward "today was a good day"."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from waddell import models as M
    raw = {"nws": {"KHAF": {"speed_kt": 10, "direction_deg": 320}, "KSFO": {}},
           "buoy": [{"speed_kt": 21.4, "direction_deg": 320, "gust_kt": 25.0}],
           "buoy_46042": [{"speed_kt": 15, "direction_deg": 320}]}
    pt = ZoneInfo("America/Los_Angeles")
    for hour in (0, 3, 6, 11):
        assert M.wfm2(raw, {}, datetime(2026, 12, 11, hour, 30, tzinfo=pt), winter=True)["status"] == "green"
    assert M.ALERT_QUIET_UNTIL == 6


def test_winter_green_needs_a_second_station():
    """Dec 1 2026: buoy 330 deg (in sector) but Half Moon Bay 340 and Monterey 350 -- false green."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from waddell import models as M
    pt = ZoneInfo("America/Los_Angeles")
    t = datetime(2026, 12, 1, 12, 0, tzinfo=pt)

    def raw(buoy, haf, mry):
        return {"nws": {"KHAF": {"speed_kt": 12, "direction_deg": haf}, "KSFO": {}},
                "buoy": [{"speed_kt": 21, "direction_deg": buoy, "gust_kt": 26}],
                "buoy_46042": [{"speed_kt": 14, "direction_deg": mry}]}

    assert M.wfm2(raw(330, 340, 350), {}, t, winter=True)["status"] == "orange"   # only the buoy agrees
    assert M.wfm2(raw(310, 305, 300), {}, t, winter=True)["status"] == "green"    # all three agree
    assert M.wfm2(raw(310, 300, 350), {}, t, winter=True)["status"] == "green"    # two of three is enough
    # never a red, and unchanged when only the buoy is reporting
    only = {"nws": {"KHAF": {}, "KSFO": {}}, "buoy": [{"speed_kt": 21, "direction_deg": 310, "gust_kt": 26}],
            "buoy_46042": []}
    assert M.wfm2(only, {}, t, winter=True)["status"] == "green"


def test_stale_buoy_is_treated_as_missing():
    """NDBC keeps serving a dead station's last row. 46012 froze at 13.6 kt / 330 deg on
    2026-12-15 and every winter call for the next four days used it. A reading older than
    config.STALE_BUOY_H must read as missing, not as current."""
    when = at(2026, 12, 10, 13)
    fresh = build_status(when, _fresh_buoy(raw(), when))
    assert fresh["buoy"]["speed_kt"] is not None
    assert fresh["buoy"]["stale"] is False and fresh["rules_status"] == "green"

    r = raw()
    old = when - timedelta(hours=26)
    for i, row in enumerate(r["buoy"]):
        row["observed_at"] = (old - timedelta(minutes=10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
    s = build_status(when, r)
    assert s["buoy"]["stale"] is True
    assert s["buoy"]["speed_kt"] is None and s["buoy"]["direction_deg"] is None
    assert s["buoy"]["met"] is False
    assert s["buoy"]["age_h"] > 24
    # a dead buoy must never leave a green standing
    assert s["rules_status"] != "green"


def test_a_frozen_buoy_never_reaches_the_call():
    """The 12-19 fix covered the buoy card and WFM-1 only. WFM-2, the call riders see, kept reading 46012's
    2026-12-15 row for a week. Found when the user sent the real December wind."""
    when = at(2026, 12, 22, 13)
    stamp = lambda h: (when - timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = lambda h, spd, d: [{"observed_at": stamp(h), "speed_kt": spd, "direction_deg": d, "gust_kt": spd + 2}]
    r = {**raw(), "buoy": row(170, 25.0, 310), "buoy_46042": row(1, 17.5, 340), "buoy_46026": row(1, 6.0, 320)}
    s = build_status(when, r)
    m = s["models"]["WWF-WFM-2"]
    assert m["status"] != "green" and "46026 6.0 kt" in m["checks"][0]["detail"]       # the next live buoy answers
    r["buoy_46026"] = row(170, 25.0, 310)
    s = build_status(when, r)
    assert s["models"]["WWF-WFM-2"]["headline"] == "No buoy reading: can't call it"
    r["buoy_46042"] = row(170, 25.0, 170)
    assert next(x for x in build_status(when, r)["eddy"]["stations"] if x["id"] == "46042")["speed_kt"] is None
    # summer rules read the same list
    s = build_status(at(2026, 7, 22, 9, 0), {**raw(), "buoy": [{"observed_at": "2026-07-15T16:00:00Z", "speed_kt": 25.0, "direction_deg": 310, "gust_kt": 27}]})
    assert next(c for c in s["models"]["WWF-WFM-2"]["checks"] if c["id"] == "buoy_nw")["ok"] is None
