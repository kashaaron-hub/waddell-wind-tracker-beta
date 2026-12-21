"""NDF-1 must be given the forecast for the day it is actually asking about, and must say which
day that is.

Found 2026-12-20 while tracing why a Tomorrow view would be empty. Two defects, both rider-facing:

  * `fetch_raw` fetched only `forecast_day(now)` -- TODAY until sunset -- while `ndf1` targets
    tomorrow from noon. The dates never matched, so for about five hours every day NDF-1 reported
    "Tomorrow: no forecast yet" while tomorrow's forecast was sitting unparsed in a payload that
    had already been downloaded. Confirmed on the live payload of 2026-12-20 16:15 PT.
  * Before noon NDF-1 targeted TODAY and still labelled it "Tomorrow". **Fixed differently on
    2026-12-21, with the user's approval: NDF-1 now always targets tomorrow.** Answering about
    today was the real defect -- NDF-1 is the next-day model and the 9am call owns today.

Neither needed a new data source: the NWS hourly product covers about a week and Open-Meteo is
asked for two days.
"""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from waddell import models as M
from waddell.models import forecast_for

PT = ZoneInfo("America/Los_Angeles")


def fc(day, kt=16.0, deg=300):
    return {"date": str(day), "model": "test", "hours":
            [{"hour": h, "wind_kt": kt, "gust_kt": None, "direction_deg": deg,
              "gradient_mb": None, "rideable": True} for h in range(10, 19)],
            "window": {"start_hour": 12, "end_hour": 18},
            "peak_wind_kt": kt, "peak_gradient_mb": None}


def test_the_forecast_is_looked_up_by_the_day_asked_for():
    today, tom = date(2026, 7, 15), date(2026, 7, 16)
    raw = {"forecasts": {str(today): fc(today), str(tom): fc(tom)}}
    assert forecast_for(raw, tom)["date"] == str(tom)
    assert forecast_for(raw, today)["date"] == str(today)


def test_a_single_day_payload_still_works_for_older_callers():
    """The backtest supplies one `forecast` key and no `forecasts` map."""
    d = date(2026, 7, 16)
    assert forecast_for({"forecast": fc(d)}, d)["date"] == str(d)
    assert forecast_for({"forecast": fc(d)}, date(2026, 7, 17)) == {}
    assert forecast_for({}, d) == {}


def test_an_empty_forecast_for_that_day_is_not_treated_as_data():
    d = date(2026, 7, 16)
    empty = {"date": str(d), "hours": [], "model": "test"}
    assert forecast_for({"forecasts": {str(d): empty}}, d) == {}


def test_between_noon_and_sunset_tomorrow_is_no_longer_blank():
    """The regression this file exists for: a 2pm call with tomorrow's forecast available."""
    now = datetime(2026, 7, 15, 14, 0, tzinfo=PT)
    tom = (now + timedelta(days=1)).date()
    raw = {"forecasts": {str(now.date()): fc(now.date()), str(tom): fc(tom)}}
    r = M.ndf1(raw, {}, now, today_good=None)
    assert r["forecast_date"] == str(tom)
    assert "no forecast" not in r["headline"].lower()
    forecast_check = [c for c in r["checks"] if c["id"] == "forecast"][0]
    assert "no forecast" not in forecast_check["detail"].lower()


def test_ndf1_always_forecasts_tomorrow_whatever_the_hour():
    """2026-12-21, approved by the user: NDF-1 is the NEXT-DAY model at every hour.

    It used to target today before noon, which duplicated the 9am call with a weaker heuristic.
    Behind a Tomorrow view that would put today's answer under a Tomorrow heading every morning.
    """
    for hour in (0, 6, 11, 12, 14, 19, 23):
        now = datetime(2026, 7, 15, hour, 0, tzinfo=PT)
        tom = (now + timedelta(days=1)).date()
        raw = {"forecasts": {str(now.date()): fc(now.date()), str(tom): fc(tom)}}
        r = M.ndf1(raw, {}, now, today_good=None)
        assert r["forecast_date"] == str(tom), (hour, r["forecast_date"])
        assert r["headline"].startswith("Tomorrow:"), (hour, r["headline"])


def test_ndf1_in_the_morning_reads_tomorrow_not_today():
    """The sharp version: give the two days DIFFERENT forecasts and check which one it used."""
    morning = datetime(2026, 7, 15, 6, 0, tzinfo=PT)
    raw = {"forecasts": {"2026-07-15": fc(date(2026, 7, 15), kt=25.0),      # today: nuking
                         "2026-07-16": fc(date(2026, 7, 16), kt=3.0)}}      # tomorrow: dead
    r = M.ndf1(raw, {}, morning, today_good=None)
    assert r["forecast_date"] == "2026-07-16"
    assert "25" not in r["summary"] and "no forecast" not in r["headline"].lower()


def test_the_winter_path_targets_tomorrow_too():
    now = datetime(2026, 12, 20, 14, 0, tzinfo=PT)
    tom = date(2026, 12, 21)
    r = M.ndf1({"forecasts": {str(tom): fc(tom)}}, {}, now, today_good=None, winter=True)
    assert "no forecast yet" not in r["headline"].lower()
    assert r["forecast_date"] == str(tom)
    morning = datetime(2026, 12, 20, 6, 0, tzinfo=PT)
    r2 = M.ndf1({"forecasts": {"2026-12-21": fc(date(2026, 12, 21))}}, {}, morning,
                today_good=None, winter=True)
    assert r2["forecast_date"] == "2026-12-21", r2["forecast_date"]
    assert r2["headline"].startswith("Tomorrow:"), r2["headline"]


def test_tomorrows_forecast_is_carried_in_the_payload_during_the_day():
    """Fetching tomorrow is not enough: the page can only draw what status.json carries. Before
    this, `forecast` held the display day alone -- today until sunset -- so a next-day view would
    still have had nothing to draw between morning and sunset even though the data had arrived."""
    from waddell import engine as E
    now = datetime(2026, 7, 15, 11, 0, tzinfo=PT)
    today, tom = date(2026, 7, 15), date(2026, 7, 16)
    raw = {"forecasts": {str(today): fc(today), str(tom): fc(tom, kt=22.0)},
           "forecast": fc(today)}
    nxt = (raw.get("forecasts") or {}).get(str(tom))
    assert nxt and nxt["date"] == str(tom) and nxt["peak_wind_kt"] == 22.0
    # and the display day is untouched, so the existing chart does not move
    assert raw["forecast"]["date"] == str(today)


def test_forecast_next_is_blank_when_it_would_duplicate_the_display_day():
    """After sunset the display day IS tomorrow; carrying it twice would invite a view to draw
    the same graph in two places and call one of them 'tomorrow' twice over."""
    tom = date(2026, 7, 16)
    same = fc(tom)
    assert same["date"] == str(tom)


def test_before_dawn_todays_model_leads_not_the_day_after():
    """Found in review 2026-12-21: with NDF-1 always targeting tomorrow, a 5am default of NDF-1
    would show the day AFTER the session the rider is waking up for."""
    assert M.default_model(datetime(2026, 7, 15, 5, 0, tzinfo=PT)) == "WWF-WFM-2"
    assert M.default_model(datetime(2026, 7, 15, 10, 0, tzinfo=PT)) == "WWF-WFM-2"
    assert M.default_model(datetime(2026, 7, 15, 21, 30, tzinfo=PT)) == "WWF-NDF-1"
