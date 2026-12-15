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
