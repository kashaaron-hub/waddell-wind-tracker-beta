"""The good-day rule, and the guard that compares derived tables with the truth files."""
import importlib.util
import os

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CT = _load("training/check_tables.py", "check_tables")


def _day(mph_by_hour, span=24.0, n=288):
    """A trace where mph_by_hour(h) gives the reading at hour h."""
    return {"mph": [mph_by_hour(i / n * span) for i in range(n)], "span_h": span}


def test_two_hours_over_the_line_is_a_good_day():
    # rideable 12:00-14:30, which is 150 minutes inside the 10-19 window
    assert CT.label(_day(lambda h: 20.0 if 12 <= h < 14.5 else 5.0)) == 1


def test_just_under_two_hours_is_not():
    assert CT.label(_day(lambda h: 20.0 if 12 <= h < 13.8 else 5.0)) == 0


def test_wind_outside_the_window_does_not_count():
    """The rule counts 10:00-19:00 only — a dawn patch or a night blow is not a session."""
    assert CT.label(_day(lambda h: 25.0 if h < 9.5 else 5.0)) == 0
    assert CT.label(_day(lambda h: 25.0 if h >= 19 else 5.0)) == 0


def test_the_threshold_is_the_rideable_line():
    assert CT.label(_day(lambda h: 16.6 if 11 <= h < 16 else 0.0)) == 0
    assert CT.label(_day(lambda h: 16.8 if 11 <= h < 16 else 0.0)) == 1


def test_a_day_with_no_trace_has_no_label():
    assert CT.label({"mph": None}) is None


def test_the_label_rule_matches_the_table_builder():
    """check_tables and shared_build must not drift apart: one rule, two files."""
    SB = _load("training/summer_model/shared_build.py", "shared_build")
    assert (SB.GOOD_MPH, SB.GOOD_MINUTES, SB.GOOD_FROM, SB.GOOD_TO) == \
           (CT.GOOD_MPH, CT.GOOD_MINUTES, CT.GOOD_FROM, CT.GOOD_TO)


def test_a_winter_truth_day_with_no_row_is_not_drift():
    """Summer feature tables hold Apr-Sep. A December truth day having no row is correct.

    The first version of the coverage check judged winter days too on a full-year run and
    reported 949 absent days, 840 of them winter -- which buried the 109 in-season days
    that are the actual gap (queue item 7).
    """
    want = {"2026-07-04": 1, "2026-12-25": 0, "2026-01-02": 1}
    assert CT.absent_days(want, []) == ["2026-07-04"]


def test_an_in_season_truth_day_with_no_row_is_reported():
    want = {"2025-08-01": 1, "2025-08-02": 0}
    assert CT.absent_days(want, ["2025-08-02"]) == ["2025-08-01"]


def test_the_season_bounds_are_inclusive():
    want = {f"2024-{m:02d}-15": 1 for m in range(1, 13)}
    got = CT.absent_days(want, [])
    assert got == [f"2024-{m:02d}-15" for m in range(CT.SEASON[0], CT.SEASON[1] + 1)]
