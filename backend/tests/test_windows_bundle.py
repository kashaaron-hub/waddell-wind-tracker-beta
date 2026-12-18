"""The window bundle must be answerable by the live tracker, and must carry honest figures.

The bundle shipped before 2026-12-16 was built by a script that could not be run from the repo,
on the truth corrected on 2026-12-15, and its stored figures came from days it had trained on.
These tests pin the two properties that failure cost us: every column the bundle asks for has to
be a column the live path can actually produce, and every window has to say where its numbers
came from.
"""
import os
from datetime import date, datetime, timezone

import pytest

joblib = pytest.importorskip("joblib")

from waddell import nowcast as NC  # noqa: E402
from waddell import summer_ml as SM  # noqa: E402

BUNDLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "waddell", "summer_windows.joblib")
pytestmark = pytest.mark.skipif(not os.path.exists(BUNDLE), reason="no window bundle")


def _bundle():
    return joblib.load(BUNDLE)


def live_feature_names():
    """Every feature name the live path can hand _predict_call, from the code itself."""
    day = set(SM.features({}, date(2025, 7, 1), 12)) | set(SM.features({}, date(2025, 7, 1)))
    t = datetime(2025, 7, 1, 12, 30, tzinfo=timezone.utc)
    f, _ = NC.features({"buoys": {b: [] for b in NC.BUOYS},
                        "asos": {s: [] for s in NC.ASOS}}, t)
    now = {f"now_{k}" for k in f}
    for n in ("46042", "46026", "KHAF"):
        now |= {f"now_{n}_spd", f"now_{n}_nw", f"now_{n}_x", f"now_{n}_gsp", f"now_{n}_t",
                f"now_{n}_nw_m60", f"now_{n}_nwmax", f"now_{n}_nwmean"}
    for s in NC.ASOS:
        now |= {f"now_{s}_spd", f"now_{s}_nw", f"now_{s}_x", f"now_{s}_t"}
    for b in NC.BUOYS:
        now |= {f"now_{b}_spd", f"now_{b}_nw", f"now_{b}_x", f"now_{b}_gsp"}
    return day | now


def test_every_bundle_column_is_a_live_feature():
    have = live_feature_names()
    missing = {call: sorted(set(c["columns"]) - have) for call, c in _bundle()["calls"].items()}
    assert not any(missing.values()), f"bundle asks for features the tracker cannot produce: {missing}"


def test_windows_carry_held_out_figures():
    for call, c in _bundle()["calls"].items():
        for w, m in c["windows"].items():
            assert "held out" in m.get("test_kind", ""), f"{call}/{w} has no held-out figures"
            t = m["test"]
            assert t["days"] > 300 and 0 < t["red_miss"] < 20 and 80 < t["green_right"] <= 100
            # the tell for a model scored on its own training days
            assert t["decided"] < 99, f"{call}/{w} decided {t['decided']}% -- scored in sample?"


def test_cutoffs_are_ordered_and_eddy_line_is_not_looser():
    for call, c in _bundle()["calls"].items():
        for w, m in c["windows"].items():
            assert 0 <= m["red_below"] < m["green_from"] <= 1.01, f"{call}/{w} cutoffs crossed"
            assert m["red_below_eddy"] <= m["red_below"] + 1e-9, \
                f"{call}/{w} eddy red line is looser than the main one"


# --- strength readout (queue item 3), added 2026-12-18 -------------------------------------
# Built by training/windows/build_strength.py. Same discipline as the rideable call: the stored
# figures must be held out, and a readout that cannot beat its own climatology must not ship.

def _strength_blocks():
    for call, c in _bundle()["calls"].items():
        for w, m in c["windows"].items():
            if "strength" in m:
                yield call, w, m["strength"]


def test_strength_blocks_carry_held_out_figures():
    blocks = list(_strength_blocks())
    if not blocks:
        pytest.skip("bundle has no strength blocks")
    for call, w, s in blocks:
        assert "held out" in s.get("test_kind", ""), f"{call}/{w} strength has no held-out figures"
        assert "nested" in s["test_kind"], f"{call}/{w} nuking calibrator is not nested"
        t = s["test"]
        assert t["days"] > 300


def test_strength_beats_climatology_and_calibration_beats_the_base_rate():
    blocks = list(_strength_blocks())
    if not blocks:
        pytest.skip("bundle has no strength blocks")
    for call, w, s in blocks:
        t = s["test"]
        assert t["mph_med_err"] < t["clim_med_err"], \
            f"{call}/{w} strength is no better than the month median"
        assert t["ece_cal"] < t["ece_base"], \
            f"{call}/{w} nuking chance is no better calibrated than the month base rate"
        assert t["ece_cal"] <= t["ece_raw"], f"{call}/{w} isotonic made calibration worse"


def test_strength_is_not_presented_as_a_warning():
    """The user's words: a planning readout, never 'too strong to ride'."""
    for call, w, s in _strength_blocks():
        assert "warning" in s.get("display", ""), f"{call}/{w} strength has no display note"
        assert s["display"].startswith("planning readout")


def test_the_live_path_returns_the_strength_readout_and_the_call_ignores_it():
    """Approved for display 2026-12-18. The readout rides alongside the call; it must not change it."""
    from waddell import summer_ml as SM
    if not any(True for _ in _strength_blocks()):
        pytest.skip("bundle has no strength blocks")
    feats = SM.features({}, date(2025, 7, 1))
    r = SM._predict_call("morning", feats, None)
    assert r and r["windows"]
    for w, v in r["windows"].items():
        assert v["avg_mph"] is not None and 0 < v["avg_mph"] < 60, f"{w} has no strength estimate"
        assert 0 <= v["nuke_pct"] <= 100
    # the call is a function of the zone model alone: stripping the readout changes nothing
    bundle = SM._windows_model()
    saved = {w: m.pop("strength") for w, m in bundle["calls"]["morning"]["windows"].items()}
    try:
        bare = SM._predict_call("morning", feats, None)
    finally:
        for w, m in bundle["calls"]["morning"]["windows"].items():
            m["strength"] = saved[w]
    for w, v in bare["windows"].items():
        assert v["status"] == r["windows"][w]["status"]
        assert v["rideable_pct"] == r["windows"][w]["rideable_pct"]
        assert "avg_mph" not in v


def test_strength_readout_picks_the_latest_call():
    from waddell import summer_ml as SM
    calls = {"calls": {
        "morning": {"as_of": "9:00", "windows": {"midday": {"avg_mph": 15.0, "nuke_pct": 3}}},
        "midday": {"as_of": "12:30", "windows": {"afternoon": {"avg_mph": 22.0, "nuke_pct": 31}}}}}
    out = SM.strength_readout(calls)
    assert out["call"] == "midday" and out["as_of"] == "12:30"
    assert out["windows"] == {"afternoon": {"avg_mph": 22.0, "nuke_pct": 31}}
    assert SM.strength_readout({"calls": {}}) is None
    # a call whose windows carry no strength is skipped, not reported empty
    assert SM.strength_readout({"calls": {"morning": {"windows": {"midday": {"status": "red"}}}}}) is None
