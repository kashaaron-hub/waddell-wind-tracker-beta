"""The Tomorrow tab: structure, and the invariants that keep it honest.

Built 2026-12-21 on the user's direction, after he chose the split view: "today's view updates in
real time; tomorrow's view is the next day, not yet ready to be viewed in real time but still
shows what it knows." The split is by EPISTEMIC STATE, not time horizon -- which is what makes a
Tomorrow view worth having, since NDF-1 alone commits on about a dozen days a season.

2026-12-29: index.html became the redesigned page, which draws one view and fills it per tab. The
layout it replaced lives on as previous.html, so the two-panel structure tests look there and the
honesty rules are checked on both. What the new page does with real payloads: test_new_page.py.
"""
import glob
import os
import re

import pytest

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "web")


def page(name="previous.html"):
    return open(os.path.join(WEB, name)).read()


both = pytest.mark.parametrize("name", ["index.html", "previous.html"])


def test_the_previous_view_has_both_tabs_and_both_panels():
    p = page()
    for el in ('id="tabToday"', 'id="tabTomorrow"', 'id="panelToday"', 'id="panelTomorrow"'):
        assert el in p, el
    assert p.count('role="tabpanel"') == 2
    assert 'role="tablist"' in p


def test_tomorrow_draws_the_hourly_forecast():
    p = page()
    assert 'data-block="forecastNext"' in p, "the Tomorrow tab must mount the hourly chart"
    assert 'data-block="forecast"' in p, "Today keeps its own chart"


def test_both_charts_come_from_one_renderer():
    """Today and Tomorrow differ in the forecast handed to them and the title above it. A second
    copy of the chart code is exactly the drift blocks.js exists to prevent."""
    blocks = open(os.path.join(WEB, "blocks.js")).read()
    assert blocks.count("function drawChart") == 1
    for f in glob.glob(os.path.join(WEB, "*.html")):
        assert "function drawChart" not in open(f).read(), f"{f} re-implements the chart"


@both
def test_the_default_tab_follows_the_day_and_not_a_fixed_clock(name):
    """Sunset moves ~7:30pm midsummer to ~6:30pm in September, so the handover must ride on
    day_phase (sunset -> 7am), never a hardcoded hour."""
    p = page(name)
    assert 'day_phase === "tomorrow"' in p
    # ...and only until midnight: before dawn the upcoming session is today (review, 2026-12-21)
    assert "new Date(s.generated_at) >= new Date(s.sunset)" in p
    assert not re.search(r'getHours\(\)\s*[<>=]=?\s*\d+', p), "default tab keyed off a clock hour"


@both
def test_an_explicit_tap_survives_a_refresh(name):
    """The page polls; if a re-render reset the tab, it would yank the rider back mid-read."""
    p = page(name)
    assert "TAB || (" in p, "the chosen tab must take precedence over the day's default"
    assert re.search(r'TAB\s*=\s*"tomorrow"', p) and re.search(r'TAB\s*=\s*"today"', p)


def test_tomorrow_never_claims_to_be_live():
    """NDF-1 is a next-day heuristic whose own calibration string says the forecast weighting is
    not backtested. The panel may not borrow today's live blocks to look more certain."""
    p = page()
    i = p.index('id="panelTomorrow"')
    panel = p[i:p.index("</main>", i)]
    for live in ('data-block="nowcast"', 'data-block="estimate"', 'data-block="surftide"'):
        assert live not in panel, f"{live} is a live reading and belongs on Today"


def test_the_missing_forecast_case_is_handled_rather_than_blank():
    """Before each model run lands there is no hourly forecast for tomorrow. The tab must say so,
    not render an empty card -- this is the state the 12-20 defect left on screen for five hours
    a day."""
    p = page()
    assert "has not arrived yet" in p
