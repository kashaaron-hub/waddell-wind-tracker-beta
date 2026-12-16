"""The track-record line on the model card."""
import os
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


# ---------------------------------------------------------------- generated per-check figures
def test_no_single_season_figures_are_typed_into_the_page():
    """The per-check numbers must come from check_figures.json, not from a constant.

    Every one of these was typed from the 2026 tuning season and was still on the page a season
    later, after the truth fixes had overtaken it (queue item 8).
    """
    import re
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad = []
    for name in ("waddell/models.py", "waddell/summaries.py"):
        for i, line in enumerate(open(os.path.join(base, name)), 1):
            if line.lstrip().startswith("#"):
                continue                               # a comment may cite what it replaced
            if re.search(r'"[^"]*\b(?:in |of )?2026\b[^"]*%', line) or \
               re.search(r'%[^"]*\b2026\b[^"]*"', line):
                bad.append(f"{name}:{i} {line.strip()[:90]}")
    assert not bad, "single-season figures typed into a rider-facing string:\n" + "\n".join(bad)


def test_figures_survive_a_missing_file():
    from waddell import figures as FG
    saved = FG.CHECKS
    try:
        FG.CHECKS = {}
        assert FG.buoy_rule() is None and FG.hmb_lead_sentence() is None
        assert FG.month_sentence(6) is None and FG.persistence_sentence() is None
        assert FG.persistence() == (None, None) and FG.month_good_rate(6) is None
        assert FG.gradient_sentence() == "" and FG.inversion_sentence() == ""
        assert FG.buoy_rule_sentence() == ""
    finally:
        FG.CHECKS = saved


def test_generated_check_figures_cover_six_seasons():
    from waddell import figures as FG
    assert FG.CHECKS.get("seasons") == [2021, 2022, 2023, 2024, 2025, 2026]
    assert FG.CHECKS["season"]["month"]["7"]["days"] > 100
    assert 0 < FG.persistence()[1] < FG.persistence()[0] < 1
