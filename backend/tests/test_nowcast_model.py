"""The 'Now at the Bluff' nowcast must carry honest figures and declare its near-line blind spot.

The model shipped until 2026-12-18 said it was trained on "truth corrected 2026-12-06". Scored
against the truth corrected on 2026-12-15, its stored red line missed 31% of rideable half-hours
instead of the 3% it claimed -- the cutoffs belonged to labels that were wrong by up to a factor
of two. These tests pin what that cost: the artifact has to say which truth it was built on, its
figures have to be held out, and it has to carry the near-line band table, because the panel is
only safe to show once a "too close to tell" band is drawn from it.

Rebuilt by training/nowcast/build_nowcast.py.
"""
import os

import pytest

joblib = pytest.importorskip("joblib")

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "waddell", "nowcast_model.joblib")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="no nowcast model")


def _m():
    return joblib.load(MODEL)


def test_trained_on_the_current_truth():
    m = _m()
    assert "2026-12-15" in m["trained"], \
        f"nowcast was built on older truth: {m['trained']!r}"


def test_figures_are_held_out_and_not_in_sample():
    m = _m()
    assert "held out" in m.get("test_kind", ""), "nowcast figures are not marked held out"
    assert "nested" in m["test_kind"], "nowcast cutoffs are not nested inside the training seasons"
    t = m["test"]
    assert t["half_hours"] > 20000
    assert t["red_miss"] <= 3.5, f"red line misses {t['red_miss']}% of rideable half-hours"
    assert t["green_right"] >= 90
    assert t["decided"] < 99, "scored in sample?"


def test_cutoffs_are_ordered():
    m = _m()
    assert 0 <= m["red_below"] < m["green_from"] <= 1.01


def test_the_near_line_band_is_recorded_and_shows_the_blind_spot():
    """Within a couple of mph of the rideable line the nowcast is near a coin flip; the panel
    must not be unhidden without a band, so the numbers that size it have to ship with it."""
    band = {r["band_mph"]: r for r in _m()["band"]}
    assert {1, 2, 3} <= set(band), "no near-line band table"
    assert band[2]["in_band_right"] < band[2]["outside_right"] - 10, \
        "band table no longer shows a near-line blind spot -- re-check before trusting it"
    assert band[2]["in_band_auc"] < 0.8
