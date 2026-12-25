"""The `decided` gate, widened 2026-12-22 and kept under review.

A column of pure random numbers moves `decided` by up to 1.7 points, so a gate at zero rejected
candidates on noise -- Froude by -1.7, the fog-field PCA by -1.0. The gate now allows a drop up to
DECIDED_MARGIN and flags any candidate that passes only because of it.
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "training"))
from scoreboard import DECIDED_MARGIN, verdict  # noqa: E402


def frame(decided_old=0.78, decided_new=0.78, miss=0.05, green=0.95, right=0.88,
          miss_new=None, green_new=None):
    """Minimal overall+year table, with everything except `decided` comfortably passing."""
    rows = []
    # verdict() pivots the day-type groups too, so at least one must be present
    for group in ["overall", "spring clearing", "summer thermal",
                  "year 2021", "year 2022", "year 2023"]:
        for model in ("old", "new"):
            rows.append({"group": group, "model": model, "days": 100,
                         "red_miss": (miss_new if model == "new" and miss_new is not None else miss),
                         "green_right": (green_new if model == "new" and green_new is not None else green),
                         "decided": decided_new if model == "new" else decided_old,
                         "right": right})
    return pd.DataFrame(rows)


def test_margin_is_wider_than_the_noise_it_was_set_for():
    """1.7 points is the measured one-column null spread; the gate must sit outside it."""
    assert DECIDED_MARGIN >= 0.017


def test_small_drop_no_longer_fails():
    """A 1.0-point drop is what killed the fog PCA. Inside the noise, so it must not reject."""
    passed, why = verdict(frame(0.78, 0.77), miss=0.06, green=0.94)
    assert passed
    assert why["on_decided_margin"] is True, "a pass that depends on the widening must be flagged"


def test_froude_sized_drop_no_longer_fails():
    passed, why = verdict(frame(0.78, 0.763), miss=0.06, green=0.94)
    assert passed and why["on_decided_margin"] is True


def test_large_drop_still_fails():
    """The gate is widened, not removed: a candidate that really wrecks decisiveness still dies."""
    passed, _ = verdict(frame(0.78, 0.70), miss=0.06, green=0.94)
    assert not passed


def test_improvement_is_not_flagged_as_margin_pass():
    passed, why = verdict(frame(0.78, 0.80), miss=0.06, green=0.94)
    assert passed and why["on_decided_margin"] is False


def test_widening_does_not_rescue_a_candidate_failing_elsewhere():
    """Red misses and greens right are untouched by this change: a candidate that gives up a
    small amount of decidedness AND gets worse on a real criterion still fails."""
    assert not verdict(frame(0.78, 0.77, miss_new=0.09), miss=0.06, green=0.94)[0]
    assert not verdict(frame(0.78, 0.77, green_new=0.80), miss=0.06, green=0.94)[0]


# ---------------------------------------------------------------- red miss: flagged, never widened
# Queued 2026-12-23 after the winter extras candidate failed on ONE good day out of 54, inside a
# +/-3.7-point noise floor. The user's call was to leave the gate alone -- red miss is the accuracy
# guarantee -- so this flag changes no verdict. It only stops that class of rejection being silent.
from scoreboard import RED_MISS_NOISE  # noqa: E402


def test_red_margin_rejection_still_fails():
    """A hair over the bar must still FAIL. The flag is a note, not a gate."""
    # bar = max(--miss, old red miss) = 0.06, so 0.065 is 0.5 points past it
    passed, why = verdict(frame(miss=0.05, miss_new=0.065), miss=0.06, green=0.94)
    assert not passed
    assert why["on_red_margin"] is True
    assert why["red_miss_over_bar"] == pytest.approx(0.005)


def test_red_margin_not_flagged_when_well_past_the_noise():
    passed, why = verdict(frame(miss=0.05, miss_new=0.09), miss=0.06, green=0.94)
    assert not passed and why["on_red_margin"] is False


def test_red_margin_not_flagged_when_red_miss_passes():
    passed, why = verdict(frame(miss=0.05, miss_new=0.05), miss=0.06, green=0.94)
    assert passed and why["on_red_margin"] is False
    assert why["red_miss_over_bar"] <= 0


def test_red_margin_not_flagged_when_something_else_also_fails():
    """The flag says 'this rejection is one unresolvable day'. If greens or decidedness are also
    gone, the candidate fails for reasons the sample CAN resolve, and the note would mislead."""
    _, why = verdict(frame(miss=0.05, miss_new=0.065, green_new=0.80), miss=0.06, green=0.94)
    assert why["on_red_margin"] is False
    _, why = verdict(frame(0.78, 0.70, miss=0.05, miss_new=0.065), miss=0.06, green=0.94)
    assert why["on_red_margin"] is False


def test_red_noise_override_for_the_winter_arm():
    """Winter's floor is +/-3.7 points, not 0.7: 54 good days in five winters cannot resolve it."""
    _, why = verdict(frame(miss=0.05, miss_new=0.08), miss=0.06, green=0.94)
    assert why["on_red_margin"] is False
    _, why = verdict(frame(miss=0.05, miss_new=0.08), miss=0.06, green=0.94, red_noise=0.037)
    assert why["on_red_margin"] is True


def test_red_noise_default_matches_the_measured_summer_spread():
    assert RED_MISS_NOISE == pytest.approx(0.007)


def test_a_pass_whose_red_miss_rose_is_flagged():
    """2026-12-25, SFO-WMC: red miss 5.0 -> 6.0% and the scoreboard still printed PASS.

    The bar is max(target, baseline), which is right when the baseline is already over target and
    wrong when it is not. The verdict stands (the bar is the user's); the rise must not be silent.
    """
    passed, why = verdict(frame(0.78, 0.79, miss=0.05, miss_new=0.0599), miss=0.06, green=0.94)
    assert passed, "it really does clear the bar, which is the whole problem"
    assert why["red_miss_rose"] == pytest.approx(0.0099, abs=1e-4)


def test_no_flag_when_red_miss_holds_or_improves():
    for new in (0.05, 0.04):
        passed, why = verdict(frame(0.78, 0.79, miss=0.05, miss_new=new), miss=0.06, green=0.94)
        assert passed
        assert why["red_miss_rose"] == 0.0
