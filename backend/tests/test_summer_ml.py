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
    assert set(p) == {"base", "band"}
    for v in p.values():
        assert v["status"] in ("red", "orange", "green") and 0 <= v["chance"] <= 100 and v["missing"]


def test_features_station_values():
    t9 = datetime(2025, 7, 1, 16, 0, tzinfo=timezone.utc)      # 9am PDT
    inp = {"asos": {"KSFO": [(t9, 15.0, 300.0, 1015.0, 60.0)], "KSAC": [(t9, 5.0, 200.0, 1012.0, 80.0)]},
           "buoys": {"46012": [(t9, 20.0, 315.0)]}}
    f = SM.features(inp, date(2025, 7, 1))
    assert round(f["grad"], 2) == 3.0 and f["sac_sfo_dt"] == 20.0 and round(f["46012_nw"], 1) == 20.0
