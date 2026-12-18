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


# --- what riders see (approved 2026-12-18) ------------------------------------------------
# The panel was unhidden with a "too close to tell" band. These pin the two things that could
# quietly go wrong: a reading inside the band being called anyway, and the band's explanation
# drifting away from the figures that sized it.

def _inputs(b42, b26, haf, now_pt):
    from datetime import timedelta, timezone
    t0 = now_pt.astimezone(timezone.utc) - timedelta(minutes=30)

    def ser(spd, d, n, step, gust=None):
        return [{"observed_at": (t0 - timedelta(minutes=step * i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "speed_kt": spd, "direction_deg": d, "gust_kt": gust, "temp_f": 60}
                for i in range(n)]
    from waddell import nowcast as NC
    return {"buoys": {"46042": ser(*b42, 60, 10, gust=b42[0] + 4),
                      "46026": ser(*b26, 60, 10, gust=b26[0] + 4)},
            "asos": {s: ser(*(haf if s == "KHAF" else (10, 300)), 30, 20) for s in NC.ASOS}}


def test_a_reading_inside_the_band_is_not_called_either_way():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from waddell import nowcast as NC
    pt = ZoneInfo("America/Los_Angeles")
    now_pt = datetime(2026, 6, 20, 15, tzinfo=pt)
    sunset = now_pt.replace(hour=20, minute=30)
    seen = []
    for spd in range(6, 26):                       # sweep the plausible range for an edge reading
        r = NC.nowcast(_inputs((spd, 305), (spd + 2, 315), (spd - 4, 310), now_pt), now_pt, sunset)
        seen.append(r)
        if r.get("too_close"):
            assert r["status"] == "orange", "a reading inside the band was still called"
            assert abs(r["est_mph"] - NC.RIDE_MPH) <= NC.BAND_MPH
            assert "too close to tell" in r["headline"].lower()
            assert r["kite_text"] is None or r["kite_text"] == ""
            assert r["band_note"] and "%" in r["band_note"]
    assert any(r.get("too_close") for r in seen), "no reading in the sweep landed in the band"
    assert all(r.get("est_mph") is not None for r in seen), "the panel lost its mph estimate"


def test_the_band_note_quotes_the_artifact_not_a_typed_figure():
    from waddell import nowcast as NC
    inside, outside, share = NC._band_figures()
    assert inside is not None, "band table missing the shipped band width"
    note = NC._band_note()
    assert f"{inside:.0f}%" in note and f"{outside:.0f}%" in note
    assert inside < outside - 10
