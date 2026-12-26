"""The PG&E stations beside Waddell are logged only. These pin the parser and the never-raise rule."""
from waddell import sources as S


def _obs(ts, spd=None, d=None, gust=None, unit="wmoUnit:km_h-1"):
    q = lambda v: {"value": v, "unitCode": unit}
    return {"properties": {"timestamp": ts, "windSpeed": q(spd), "windDirection": {"value": d}, "windGust": q(gust)}}


def test_newest_complete_reading_wins_and_units_convert():
    p = {"features": [_obs("2026-12-25T19:10:00+00:00"),                      # newest record has no wind yet
                      _obs("2026-12-25T19:00:00+00:00", 18.52, 210.9, 37.04),
                      _obs("2026-12-25T18:50:00+00:00", 1.0, 10, 2.0)]}
    r = S.parse_nearby_wind(p)
    assert r["speed_kt"] == 10.0 and r["gust_kt"] == 20.0 and r["direction_deg"] == 211
    assert r["observed_at"].startswith("2026-12-25T19:00")


def test_metres_per_second_is_handled():
    r = S.parse_nearby_wind({"features": [_obs("2026-12-25T19:00:00+00:00", 5.14444, 300, None, "wmoUnit:m_s-1")]})
    assert r["speed_kt"] == 10.0 and r["gust_kt"] is None


def test_no_wind_at_all_is_none():
    assert S.parse_nearby_wind({"features": [_obs("2026-12-25T19:00:00+00:00")]}) is None
    assert S.parse_nearby_wind({}) is None


def test_a_dead_station_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(S.requests, "get", boom)
    assert S.nearby_wind(["069PG", "229PG"]) == {"069PG": None, "229PG": None}
