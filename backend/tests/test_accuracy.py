"""The track-record line on the model card."""
from datetime import datetime
from zoneinfo import ZoneInfo

from waddell import accuracy

PT = ZoneInfo("America/Los_Angeles")
MAY = datetime(2026, 5, 1, 9, 30, tzinfo=PT)      # day 121: spring clearing
AUG = datetime(2026, 8, 15, 9, 30, tzinfo=PT)     # day 227: summer thermal


def test_figures_file_loads():
    assert accuracy.FIGURES, "accuracy.json missing or unreadable"
    assert "trained_model" in accuracy.FIGURES


def test_day_type_split_matches_the_scoreboard_boundary():
    assert accuracy.day_type(MAY) == "spring clearing"
    assert accuracy.day_type(AUG) == "summer thermal"
    assert accuracy.day_type(AUG, eddy=True) == "eddy days"


def test_summer_figure_is_not_the_flattering_overall_one():
    """August must not inherit the spring number. Figures are read from accuracy.json, not
    hard-coded here: they move whenever the table is relabelled (2026-12-15: 97/83 -> 96/90)."""
    import json, os
    tm = json.load(open(os.path.join(os.path.dirname(accuracy.__file__), "accuracy.json")))["trained_model"]
    sp, su = tm["spring clearing"]["greens_right"], tm["summer thermal"]["greens_right"]
    spring, summer = accuracy.line("trained_model", MAY), accuracy.line("trained_model", AUG)
    assert sp > su
    assert f"{sp:.0f}%" in spring and f"{su:.0f}%" in summer
    assert spring != summer


def test_eddy_mornings_say_never_green_rather_than_zero_percent():
    """One green eddy day in six seasons is noise; a 0% figure would mislead."""
    line = accuracy.line("trained_model", AUG, eddy=True)
    assert "Never called green" in line
    assert "0% of greens" not in line


def test_missing_engine_is_silent_not_an_error():
    assert accuracy.line("wfm1_no_corrected_truth_figures_yet", AUG) is None


def test_station_rules_show_their_own_recorded_numbers():
    line = accuracy.line("station_rules", AUG)
    assert "56% of good days" in line          # the fallback's real weakness, not hidden
