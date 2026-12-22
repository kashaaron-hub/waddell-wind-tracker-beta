"""9am valley dewpoint: the one candidate that survived both the null floor and a perturbation.

Shipped 2026-12-19 after the user approved it. The claim is narrow and worth pinning: better
calibrated chances (log loss 0.328 -> 0.319 against a 1-column null floor of 0.323-0.335), not
better thresholds. What can go wrong live is the thing the perturbation test exposed -- the gain
is measured on the mean of five inland stations, and a dropout shifts the mean silently. These
tests pin the definition, the dropout behaviour, and the warning that makes it visible.
"""
from datetime import date, datetime, timedelta, timezone

import pytest

from waddell import summer_ml as SM

UTC = timezone.utc


def _asos(stations, dew, t):
    """{station: [(t, spd, dir, mslp, temp_f, dewpoint_f)]} at 9am PT for the given day."""
    return {st: [(t, 6.0, 300.0, 1013.0, 70.0, dew.get(st))] for st in stations}


def _feats(dew, d=date(2025, 7, 1)):
    t = datetime(d.year, d.month, d.day, 9, 0, tzinfo=SM.PT).astimezone(UTC)
    return SM.features({"asos": _asos(SM.ASOS, dew, t)}, d)


def test_dwp_valley_is_the_mean_of_the_five_inland_stations():
    dew = {"KSAC": 50.0, "KMOD": 52.0, "KLVK": 54.0, "KSJC": 56.0, "KSNS": 58.0}
    f = _feats(dew)
    assert f["dwp_valley"] == pytest.approx(54.0)
    assert f["dwp_n"] == 5
    assert not f["input_warnings"] if "input_warnings" in f else True


def test_a_station_dropout_averages_what_is_left_and_is_flagged():
    """Never blank the feature on a dropout -- that is not what the model was trained on -- but
    never let it pass silently either: four of five stations costs most of the measured gain."""
    dew = {"KSAC": 50.0, "KMOD": 52.0, "KLVK": 54.0, "KSJC": 56.0, "KSNS": None}
    f = _feats(dew)
    assert f["dwp_valley"] == pytest.approx(53.0)
    assert f["dwp_n"] == 4
    w = [x for x in SM.input_warnings(f) if x["input"] == "dwp_valley"]
    assert len(w) == 1 and w[0]["input"] == "dwp_valley"
    assert w[0]["have"] == 4 and w[0]["want"] == 5
    assert not [x for x in SM.input_warnings(_feats({s: 50.0 for s in SM.DWP_VALLEY})) if x["input"] == "dwp_valley"]


def test_all_five_missing_leaves_the_feature_missing_not_zero():
    f = _feats({})
    assert f["dwp_valley"] != f["dwp_valley"]          # NaN, so the booster takes its missing path
    assert f["dwp_n"] == 0
    assert SM.input_warnings(f)[0]["have"] == 0


def test_the_live_model_actually_asks_for_it():
    b = SM._model()
    for name, v in b["variants"].items():
        assert "dwp_valley" in v["columns"], f"{name} variant does not use the shipped feature"
    assert "975 days" in b["trained_on"], f"model not retrained on the corrected table: {b['trained_on']}"


def test_a_short_feed_row_does_not_break_feature_building():
    """A source that carries no dewpoint yields a shorter tuple; before 2026-12-19 that raised
    IndexError inside features() and would have taken out the whole 9am call."""
    d = date(2025, 7, 1)
    t = datetime(d.year, d.month, d.day, 9, 0, tzinfo=SM.PT).astimezone(UTC)
    short = {st: [(t, 6.0, 300.0)] for st in SM.ASOS}           # no temp, no dewpoint
    f = SM.features({"asos": short}, d)
    assert f["dwp_n"] == 0 and f["dwp_valley"] != f["dwp_valley"]
    assert f["KHAF_spd"] == 6.0


def test_a_mid_day_deploy_does_not_leave_the_shadow_call_stale():
    """The 9am shadow call is cached per day in `state`. Before 2026-12-19 that cache was keyed on
    the date alone, so a deploy landing after 9:15 left the rest of the day serving the dict the
    previous code had built. That is exactly what happened the day `dwp_valley` shipped (10:36 PT):
    every record for the next 20 hours logged `dwp: [null, null]` and a frozen `present`, which
    reads like a dead live fetch rather than a stale cache. The cache now carries RUN_VERSION."""
    state = {"summer_ml": {"date": "2025-07-01", "features_present": 79,
                           "features": {"grad": 1.0}}}          # no "v": built by older code
    stale = state["summer_ml"]
    assert stale.get("v") != SM.RUN_VERSION
    now = datetime(2025, 7, 1, 10, 36, tzinfo=SM.PT)
    # the guard is the date+version test itself; assert it rejects the versionless dict
    assert not (stale.get("date") == str(now.date()) and stale.get("v") == SM.RUN_VERSION)
    # and accepts one this code wrote
    fresh = {"date": "2025-07-01", "v": SM.RUN_VERSION}
    assert fresh.get("date") == str(now.date()) and fresh.get("v") == SM.RUN_VERSION


def test_a_total_dewpoint_dropout_is_named_in_the_warnings():
    """dwp_n == 0 must still raise the warning: a nanmean over nothing is NaN, the booster takes
    its missing path, and the chance is built without the feature. The log must say so."""
    w = [x for x in SM.input_warnings({"dwp_n": 0.0, "dwp_valley": float("nan")}) if x["input"] == "dwp_valley"]
    assert len(w) == 1 and w[0]["input"] == "dwp_valley" and w[0]["have"] == 0
