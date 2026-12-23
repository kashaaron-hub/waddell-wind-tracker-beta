"""The beach gridpoint can fail alone, and nothing used to notice.

me_*/mx_* come from one HRRR fetch over 13 points. When only `waddell` drops out, the other 12
still report and mx_*coast still average in Half Moon Bay, so the feature row looks complete.
Measured 2026-12-23: left alone the full model's greens-right falls 94.7% -> 84.5% and it calls
79 bad days green instead of 23. These tests pin the detection and the stand-in.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from waddell import ndf2, summer_ml  # noqa: E402

NAN = float("nan")


def _intact():
    f = {"h_fc_nw_mean": 8.0, "h_eve_nw_mean": 7.0, "me_waddell_off_nw_mean": 6.0,
         "me_waddell_nw_mean": 5.0}
    f.update({"mx_" + k: 1.0 for k in ndf2.EXTRA})
    return f


def test_intact_row_needs_no_stand_in():
    assert summer_ml.hrrr_fallback(_intact()) is None


def test_beach_point_alone_is_detected():
    f = _intact()
    for c in ndf2.BEACH_COLS:
        if c.startswith("me_"):
            f[c] = NAN
    # the giveaway: mx_*coast still have values, because Half Moon Bay carries them
    assert summer_ml.hrrr_fallback(f) == "no_beach_point"


def test_beach_detection_does_not_shadow_a_whole_run_outage():
    f = _intact()
    f["h_fc_nw_mean"] = NAN
    f["me_waddell_off_nw_mean"] = NAN
    f["me_waddell_nw_mean"] = NAN
    assert summer_ml.hrrr_fallback(f) == "no_morning_run"
    f["h_eve_nw_mean"] = NAN
    assert summer_ml.hrrr_fallback(f) == "no_hrrr"


def test_missing_extras_still_route_to_no_extras():
    f = _intact()
    f["mx_pbl_off"] = NAN
    assert summer_ml.hrrr_fallback(f) == "no_extras"


def test_bundle_carries_the_stand_in_and_keeps_the_other_points():
    M = summer_ml._model()
    if not M:
        pytest.skip("bundle not available")
    fb = M["fallbacks"]["no_beach_point"]
    cols = set(fb["columns"])
    assert not (cols & set(ndf2.BEACH_COLS)), "the stand-in still reads the dead point"
    # it must keep the rest of the morning run, not fall back to no_morning_run's 69 inputs
    assert len([c for c in cols if c.startswith(("me_", "mx_"))]) >= 40
    assert len(cols) > len(M["fallbacks"]["no_morning_run"]["columns"])


def test_stand_in_actually_produces_a_call_with_the_point_blank():
    M = summer_ml._model()
    if not M:
        pytest.skip("bundle not available")
    f = {c: 1.0 for c in M["variants"]["base"]["columns"]}
    f.update(_intact())
    for c in ndf2.BEACH_COLS:
        f[c] = NAN
    out = summer_ml.predict(f)
    assert out and out["base"]["stand_in"] == "no_beach_point"
    assert out["base"]["status"] in ("red", "orange", "green")
    assert not np.isnan(out["base"]["raw_chance"])
