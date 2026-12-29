"""'Año Nuevo has turned NW' beside a yellow call: the tested definition, and it never touches the call."""
import copy
import os
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from waddell import engines, sources as S

PT = ZoneInfo("America/Los_Angeles")
DAY = date(2026, 7, 15)


def feed(dirs, start="07:00", day=DAY):
    t = datetime.fromisoformat(f"{day}T{start}").replace(tzinfo=PT)
    return {"features": [{"properties": {"timestamp": (t + timedelta(minutes=10 * i)).astimezone(timezone.utc).isoformat(),
                                         "windSpeed": {"value": None if d is None else 8.0}, "windDirection": {"value": d}}}
                         for i, d in enumerate(dirs)]}


@pytest.mark.parametrize("dirs,start,want", [
    ([315] * 6, "07:00", True),
    ([315, 300, 90, 340, 285, 315], "07:00", True),          # five of six
    ([315, 300, 90, 90, 285, 315], "07:00", False),
    ([315, 300, None, None, 285, 315], "07:00", False),      # missing readings never count as northwest
    ([315] * 5, "07:00", True),
    ([315] * 6, "08:00", True),                              # done by 8:50
    ([180, 180, 315, 315, 315, 315, 315], "08:00", False),   # the hour is not up by 9am
    ([315] * 6, "02:30", False),                             # before 4am does not count
    ([350] * 6, "07:00", False), ([280] * 6, "07:00", False),
])
def test_a_full_northwest_hour(dirs, start, want):
    got = S.full_nw_hour(feed(dirs, start), DAY)
    assert got is want or (start == "02:30" and got is None)


def test_no_readings_is_unknown_not_a_no():
    assert S.full_nw_hour({}, DAY) is None
    assert S.full_nw_hour(feed([None] * 6), DAY) is None
    assert S.full_nw_hour(feed([315] * 6, day=DAY - timedelta(days=1)), DAY) is None


def test_a_dead_station_never_raises(monkeypatch):
    monkeypatch.setattr(S.requests, "get", lambda *a, **k: 1 / 0)
    assert S.nw_by_nine("069PG", DAY) is None


def page(status, upwind, hour=10, engine="ml_hybrid"):
    r = {"status": status, "chance": 55, "eddy": False}
    s = {"models": {"WWF-WFM-2": {"status": "red", "headline": "x"}}, "default_model": "WWF-WFM-2",
         "summer_ml": {"models": {"hybrid": r, "base": r}}, "upwind_nw": upwind}
    engines.apply(s, datetime(2026, 7, 15, hour, 0, tzinfo=PT), engine)
    return s


YES = {"date": str(DAY), "nw": True}


def test_only_a_yellow_nine_oclock_call_with_a_yes_from_today_gets_the_line():
    assert page("orange", YES)["models"]["WWF-WFM-2"]["upwind"] == engines.UPWIND_LINE
    for st, up, h in (("green", YES, 10), ("red", YES, 10), ("orange", {**YES, "nw": False}, 10), ("orange", {**YES, "nw": None}, 10),
                      ("orange", None, 10), ("orange", {**YES, "date": "2026-07-14"}, 10), ("orange", YES, 14)):
        assert "upwind" not in page(st, up, h)["models"]["WWF-WFM-2"], (st, up, h)


def test_it_changes_nothing_else():
    a, b = page("orange", YES), page("orange", None)
    a, b = copy.deepcopy(a), copy.deepcopy(b)
    a["models"]["WWF-WFM-2"].pop("upwind"); a.pop("upwind_nw"); b.pop("upwind_nw")
    assert a == b


def test_both_pages_show_it_and_no_odds_are_claimed():
    web = os.path.join(os.path.dirname(__file__), "..", "..", "web")
    assert "c.upwind" in open(os.path.join(web, "index.html")).read()
    assert "call.upwind" in open(os.path.join(web, "previous.html")).read()
    assert "m.upwind" in open(os.path.join(web, "classic.html")).read()
    assert "%" not in engines.UPWIND_LINE
